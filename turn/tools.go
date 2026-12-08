package turn

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/tools"
)

// ErrToolTimeout is the cause a tool's context carries when its timeout ends it.
var ErrToolTimeout = errors.New("turn: tool timed out")

// fillerGuard is the gap kept between the end of a wait filler and a tool's
// own Delayed line: a filler that would still be playing (or end less than
// this before) when a Delayed line falls due is skipped.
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
// turn still gets (and reports) every result. When Deps.Tools is a
// tools.BatchCaller the round goes in one CallBatch request carrying convo,
// the conversation so far; each call still keeps its own timeout, and a call
// the batch reports early through tools.Batch.OnResult counts as answered
// then, not when the whole batch returns. While they run the turn speaks the
// tools' Delayed, Complete and Failed lines and the wait fillers.
func (r *run) runTools(calls []llm.ToolCall, convo []llm.Message) []llm.Message {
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

	batch, isBatch := r.d.Tools.(tools.BatchCaller)
	var batchCancel context.CancelCauseFunc
	var batchCtx context.Context
	if isBatch {
		batchCtx, batchCancel = context.WithCancelCause(context.WithoutCancel(r.ctx))
	}
	waitStart := r.clock.Now()
	progress := newToolProgress(r, calls)
	defer progress.stop()
	for i, c := range calls {
		lines := r.in.ToolLines[c.Function.Name]
		timeout := lines.Timeout
		if timeout <= 0 {
			timeout = r.in.ToolTimeout
		}
		if timeout <= 0 {
			timeout = DefaultToolTimeout
		}
		delayedDone[i] = make([]bool, len(lines.Delayed))
		sent[i] = r.clock.Now()
		if r.d.OnToolCall != nil {
			r.d.OnToolCall(c)
		}
		if isBatch {
			cancels[i] = func(error) {} // the batch is cut once every call is settled
		} else {
			tctx, cancel := context.WithCancelCause(context.WithoutCancel(r.ctx))
			cancels[i] = cancel
			go func(i int, c llm.ToolCall) {
				content, err := r.d.Tools.Call(tctx, c)
				results <- outcome{i: i, content: content, err: err}
			}(i, c)
		}
		timers = append(timers, r.clock.AfterFunc(timeout, func() { ticks <- tick{kind: tickTimeout, i: i} }))
		for j, dl := range lines.Delayed {
			timers = append(timers, r.clock.AfterFunc(dl.After, func() { ticks <- tick{kind: tickDelayed, i: i, j: j} }))
		}
	}
	if isBatch {
		// Each call is answered once: by OnResult as it arrives, or by what
		// CallBatch returns. results holds n, so neither path ever blocks.
		var mu sync.Mutex
		early := make([]bool, n)
		over := false
		onResult := func(i int, res tools.Result) {
			mu.Lock()
			if over || i < 0 || i >= n || early[i] {
				mu.Unlock()
				return
			}
			early[i] = true
			mu.Unlock()
			results <- outcome{i: i, content: res.Content, err: res.Err}
		}
		b := tools.Batch{Calls: append([]llm.ToolCall(nil), calls...), Messages: append([]llm.Message(nil), convo...),
			OnResult: onResult}
		go func() {
			rs, err := batch.CallBatch(batchCtx, b)
			mu.Lock()
			over = true
			gave := append([]bool(nil), early...)
			mu.Unlock()
			for i := range calls {
				if gave[i] {
					continue
				}
				o := outcome{i: i}
				switch {
				case i < len(rs):
					o.content, o.err = rs[i].Content, rs[i].Err
				case err != nil:
					o.err = err
				default:
					o.err = tools.ErrNoResult
				}
				results <- o
			}
		}()
	}
	defer func() {
		for _, c := range cancels {
			c(context.Canceled)
		}
		if batchCancel != nil {
			batchCancel(context.Canceled)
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
	saidComplete := map[string]bool{}
	finish := func(i int, content string, err error, timedOut bool) {
		answered[i] = true
		remaining--
		if remaining == 0 || err != nil || timedOut {
			progress.stop()
		}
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
		if err == nil && !timedOut && lines.Complete != "" && !saidComplete[lines.Complete] {
			saidComplete[lines.Complete] = true
			r.say(lines.Complete, KindToolLine, -1, -1, c.Function.Name)
		}
		tr := ToolResult{CallID: c.ID, Name: c.Function.Name, Content: content, Err: err, TimedOut: timedOut, Took: r.clock.Now().Sub(sent[i])}
		r.res.ToolResults = append(r.res.ToolResults, tr)
		if r.d.OnToolResult != nil {
			r.d.OnToolResult(tr)
		}
		msgs[i] = llm.Message{Role: "tool", ToolCallID: c.ID, Name: c.Function.Name, Content: content}
	}
	// delayedWithin reports whether a tool's own Delayed line falls due
	// before a filler starting now and lasting d (plus fillerGuard) is over.
	delayedWithin := func(now time.Time, d time.Duration) bool {
		for i, c := range calls {
			if answered[i] {
				continue
			}
			for j, dl := range r.in.ToolLines[c.Function.Name].Delayed {
				if !delayedDone[i][j] && sent[i].Add(dl.After).Sub(now) <= d+fillerGuard {
					return true
				}
			}
		}
		return false
	}
	callerSpoke := func() bool {
		if r.d.CallerSpeaking != nil && r.d.CallerSpeaking() {
			return true
		}
		return r.d.LastCallerSpeech != nil && r.d.LastCallerSpeech().After(waitStart)
	}

	saidDelayed := map[string]bool{}
	for remaining > 0 {
		select {
		case <-progress.signal():
			progress.fire()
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
					if isBatch && remaining == 0 {
						batchCancel(ErrToolTimeout)
					}
				}
			case tickDelayed:
				delayedDone[t.i][t.j] = true
				text := r.in.ToolLines[calls[t.i].Function.Name].Delayed[t.j].Text
				if !answered[t.i] && !saidDelayed[text] {
					saidDelayed[text] = true
					r.say(text, KindToolLine, -1, -1, calls[t.i].Function.Name)
				}
			case tickFiller:
				if fillerStopped {
					continue
				}
				if callerSpoke() {
					fillerStopped = true
					continue
				}
				now := r.clock.Now()
				if wait := r.busyFor(now); wait > 0 {
					armFiller(wait) // never over other agent audio
					continue
				}
				keepAlive := fillerCount >= plan.Max
				if keepAlive {
					if plan.KeepAlive <= 0 {
						continue
					}
					if quiet := r.sp.quietFor(now); quiet < plan.KeepAlive {
						armFiller(plan.KeepAlive - quiet)
						continue
					}
				}
				text, ok := r.d.WaitFillers.Peek(planTool)
				if !ok && keepAlive {
					r.d.WaitFillers.NewWait(planTool) // past Max a lone phrase may come again
					text, ok = r.d.WaitFillers.Peek(planTool)
				}
				if !ok {
					fillerStopped = true
					continue
				}
				if delayedWithin(now, r.lineDuration(text)) {
					armFiller(plan.Every) // the tool's own line wins
					continue
				}
				r.d.WaitFillers.Next(planTool)
				r.say(text, KindWaitFiller, -1, -1, planTool)
				fillerCount++
				switch {
				case fillerCount < plan.Max:
					armFiller(plan.Every)
				case plan.KeepAlive > 0:
					armFiller(plan.KeepAlive)
				}
			}
		}
	}
	return msgs
}

// busyFor is how long until all agent audio, the turn's and any other, is
// expected to finish.
func (r *run) busyFor(now time.Time) time.Duration {
	wait := r.sp.busyFor(now)
	if r.d.OtherAudio != nil {
		wait = max(wait, r.d.OtherAudio())
	}
	return wait
}

// lineDuration is how long a fixed line plays: the known length of each
// sentence when Deps.LineDuration has it, else an estimate.
func (r *run) lineDuration(text string) time.Duration {
	var total time.Duration
	for _, s := range SplitSentences(text) {
		if r.d.LineDuration != nil {
			if d, ok := r.d.LineDuration(s, r.sp.lang); ok {
				total += d
				continue
			}
		}
		total += EstimateSpeech(s)
	}
	return total
}
