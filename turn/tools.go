package turn

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
)

// ErrToolTimeout is the cause a tool's context carries when its timeout ends it.
var ErrToolTimeout = errors.New("turn: tool timed out")

// fillerGuard is how close a tool's own Delayed line may be before a wait
// filler due now is skipped.
const fillerGuard = 500 * time.Millisecond

const (
	tickTimeout = iota
	tickDelayed
	tickFiller
)

type tick struct{ kind, i, j int }

type outcome struct {
	i       int
	content string
	err     error
}

// runTools sends every call of a round at once and waits for all of them.
// Each runs on its own context, cut only by its own timeout, so a cancelled
// turn still gets (and reports) every result. While they run the turn speaks
// the tools' Delayed and Failed lines and the wait fillers.
func (r *run) runTools(calls []llm.ToolCall) []llm.Message {
	n := len(calls)
	results := make(chan outcome, n)
	nDelayed := 0
	for _, c := range calls {
		nDelayed += len(r.in.ToolLines[c.Function.Name].Delayed)
	}
	ticks := make(chan tick, n+nDelayed+2)
	var timers []Timer
	defer func() {
		for _, t := range timers {
			t.Stop()
		}
	}()

	sent := make([]time.Time, n)
	answered := make([]bool, n)
	delayedDone := make([][]bool, n)
	cancels := make([]context.CancelCauseFunc, n)
	msgs := make([]llm.Message, n)
	remaining := n

	for i, c := range calls {
		lines := r.in.ToolLines[c.Function.Name]
		timeout := lines.Timeout
		if timeout <= 0 {
			timeout = r.in.ToolTimeout
		}
		if timeout <= 0 {
			timeout = DefaultToolTimeout
		}
		tctx, cancel := context.WithCancelCause(context.WithoutCancel(r.ctx))
		cancels[i] = cancel
		delayedDone[i] = make([]bool, len(lines.Delayed))
		sent[i] = r.clock.Now()
		if r.d.OnToolCall != nil {
			r.d.OnToolCall(c)
		}
		go func(i int, c llm.ToolCall) {
			content, err := r.d.Tools.Call(tctx, c)
			results <- outcome{i: i, content: content, err: err}
		}(i, c)
		timers = append(timers, r.clock.AfterFunc(timeout, func() { ticks <- tick{kind: tickTimeout, i: i} }))
		for j, dl := range lines.Delayed {
			timers = append(timers, r.clock.AfterFunc(dl.After, func() { ticks <- tick{kind: tickDelayed, i: i, j: j} }))
		}
	}
	defer func() {
		for _, c := range cancels {
			c(context.Canceled)
		}
	}()

	// Wait fillers follow the first tool in the round that has them.
	var plan fillers.Settings
	planTool := ""
	hasPlan := false
	for _, c := range calls {
		if s, ok := r.d.WaitFillers.Settings(c.Function.Name); ok {
			plan, planTool, hasPlan = s, c.Function.Name, true
			break
		}
	}
	fillerCount := 0
	fillerStopped := !hasPlan
	var fillerTimer Timer
	armFiller := func(d time.Duration) {
		if fillerTimer != nil {
			fillerTimer.Stop()
		}
		fillerTimer = r.clock.AfterFunc(d, func() { ticks <- tick{kind: tickFiller} })
	}
	if hasPlan {
		r.d.WaitFillers.NewWait(planTool)
		armFiller(plan.First)
	}
	defer func() {
		if fillerTimer != nil {
			fillerTimer.Stop()
		}
	}()

	saidFailed := map[string]bool{}
	finish := func(i int, content string, err error, timedOut bool) {
		answered[i] = true
		remaining--
		c := calls[i]
		lines := r.in.ToolLines[c.Function.Name]
		if timedOut {
			content = fmt.Sprintf(`{"error":"tool %s timed out"}`, c.Function.Name)
		} else if err != nil {
			content = fmt.Sprintf(`{"error":"tool %s failed"}`, c.Function.Name)
		}
		if (err != nil || timedOut) && lines.Failed != "" && !saidFailed[lines.Failed] {
			saidFailed[lines.Failed] = true
			r.say(lines.Failed, KindToolLine, -1, -1, c.Function.Name)
		}
		tr := ToolResult{CallID: c.ID, Name: c.Function.Name, Content: content, Err: err, TimedOut: timedOut, Took: r.clock.Now().Sub(sent[i])}
		r.res.ToolResults = append(r.res.ToolResults, tr)
		if r.d.OnToolResult != nil {
			r.d.OnToolResult(tr)
		}
		msgs[i] = llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Function.Name, Content: content}
	}
	delayedSoon := func(now time.Time) bool {
		for i, c := range calls {
			if answered[i] {
				continue
			}
			for j, dl := range r.in.ToolLines[c.Function.Name].Delayed {
				if !delayedDone[i][j] && sent[i].Add(dl.After).Sub(now) <= fillerGuard {
					return true
				}
			}
		}
		return false
	}

	saidDelayed := map[string]bool{}
	for remaining > 0 {
		select {
		case o := <-results:
			if !answered[o.i] {
				finish(o.i, o.content, o.err, false)
			}
		case t := <-ticks:
			switch t.kind {
			case tickTimeout:
				if !answered[t.i] {
					cancels[t.i](ErrToolTimeout)
					finish(t.i, "", ErrToolTimeout, true)
				}
			case tickDelayed:
				delayedDone[t.i][t.j] = true
				text := r.in.ToolLines[calls[t.i].Function.Name].Delayed[t.j].Text
				if !answered[t.i] && !saidDelayed[text] {
					saidDelayed[text] = true
					r.say(text, KindToolLine, -1, -1, calls[t.i].Function.Name)
				}
			case tickFiller:
				if fillerStopped || fillerCount >= plan.Max {
					continue
				}
				if r.d.CallerSpeaking != nil && r.d.CallerSpeaking() {
					fillerStopped = true
					continue
				}
				now := r.clock.Now()
				if wait := r.sp.busyFor(now); wait > 0 {
					armFiller(wait) // never over other agent audio
					continue
				}
				if delayedSoon(now) {
					armFiller(plan.Every) // the tool's own line wins
					continue
				}
				text, ok := r.d.WaitFillers.Next(planTool)
				if !ok {
					fillerStopped = true
					continue
				}
				r.say(text, KindWaitFiller, -1, -1, planTool)
				fillerCount++
				if fillerCount < plan.Max {
					armFiller(plan.Every)
				}
			}
		}
	}
	return msgs
}
