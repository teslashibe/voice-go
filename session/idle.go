package session

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/turn"
)

// IdleInput is what Idle.Generate gets to write an idle line.
type IdleInput struct {
	// Messages is the conversation so far as the model would see it: the
	// system prompt (when set), then the history, trimmed to what the
	// caller heard. Idle lines are not in it. It is a copy Generate may keep.
	Messages []llm.Message
	// Count is how many idle lines have been said in this silence, before
	// this one: 0 for the first. It starts again whenever the caller speaks
	// or the agent says anything but an idle line, whatever Idle.KeepCount
	// says (KeepCount only changes what Max caps).
	Count int
	// Spoken are those idle lines, oldest first, generated or fixed.
	Spoken []string
	// Silence is how long nobody has spoken, idle lines aside: the time
	// since the caller or the agent last said anything else.
	Silence time.Duration
}

// IdleFromModel returns an Idle.Generate that asks m for the line: the
// conversation in IdleInput.Messages, then instruction as a user message
// ("The caller has gone quiet. In one short sentence, check they're still
// there."). No tools are offered. The answer's text is trimmed of spaces
// and surrounding quotes; an empty answer makes the session fall back as
// Idle.Generate says. Temperature and MaxTokens are left to the model, so
// ask for a short line in instruction.
func IdleFromModel(m llm.Model, instruction string) func(ctx context.Context, in IdleInput) (string, error) {
	return func(ctx context.Context, in IdleInput) (string, error) {
		msgs := append(append([]llm.Message(nil), in.Messages...), llm.Message{Role: "user", Content: instruction})
		ch, err := m.Stream(ctx, llm.Request{Messages: msgs})
		if err != nil {
			return "", err
		}
		var b strings.Builder
		for {
			select {
			case ev, ok := <-ch:
				if !ok {
					return strings.TrimSpace(strings.Trim(strings.TrimSpace(b.String()), `"“”`)), nil
				}
				if ev.Err != nil {
					go func() {
						for range ch {
						}
					}()
					return "", ev.Err
				}
				b.WriteString(ev.Text)
			case <-ctx.Done():
				go func() {
					for range ch {
					}
				}()
				return "", ctx.Err()
			}
		}
	}
}

// errIdleTimeout is the cause on Idle.Generate's ctx when GenerateTimeout ends it.
var errIdleTimeout = errors.New("session: idle line took too long to write")

// idleGen is an Idle.Generate call in progress.
type idleGen struct {
	ctx    context.Context
	cancel context.CancelCauseFunc
	timer  turn.Timer
}

func (g *idleGen) stop(cause error) {
	if g.timer != nil {
		g.timer.Stop()
	}
	g.cancel(cause)
}

// idleGenDone is Idle.Generate's answer.
type idleGenDone struct {
	g    *idleGen
	text string
	err  error
}

// idleGenTimedOut: Idle.Generate didn't answer within GenerateTimeout.
type idleGenTimedOut struct{ g *idleGen }

// startIdle says the next idle line, or starts writing it.
func (c *call) startIdle() {
	c.idleCount++
	gen := c.cfg.Idle.Generate
	if gen == nil {
		c.sayIdle(c.fixedIdle(), false)
		return
	}
	in := IdleInput{Messages: c.conversation(), Count: len(c.idleSaid),
		Spoken: append([]string(nil), c.idleSaid...), Silence: c.clock.Now().Sub(c.silenceBase)}
	g := &idleGen{}
	g.ctx, g.cancel = context.WithCancelCause(c.ctx)
	g.timer = c.clock.AfterFunc(c.cfg.Idle.GenerateTimeout, func() { c.send(idleGenTimedOut{g: g}) })
	c.idleGen = g
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		text, err := gen(g.ctx, in)
		c.send(idleGenDone{g: g, text: text, err: err})
	}()
}

// fixedIdle is the next of Idle.Lines, or "" when there are none.
func (c *call) fixedIdle() string {
	lines := c.cfg.Idle.Lines
	if len(lines) == 0 {
		return ""
	}
	return lines[(c.idleCount-1)%len(lines)]
}

// sayIdle plays an idle line. A generated line goes to the voice, not the
// line cache.
func (c *call) sayIdle(text string, generated bool) {
	if text == "" {
		return
	}
	c.idleSaid = append(c.idleSaid, text)
	if generated {
		c.job = c.speak(c.cfg.Voice, text, turn.SplitSentences(text), EntryIdle, true, 0)
		return
	}
	c.job = c.startLine(text, EntryIdle, true)
}

// onIdleGen takes Idle.Generate's answer (ok when it gave no error), or its
// timeout, and says the line or the fixed one in its place, unless the
// agent is no longer quiet.
func (c *call) onIdleGen(g *idleGen, text string, ok bool, cause error) {
	if c.idleGen != g {
		return // dropped meanwhile
	}
	c.idleGen = nil
	g.stop(cause)
	if c.ending != "" || c.held || c.utt != nil || c.job != nil || len(c.says) > 0 || c.outstanding() > 0 ||
		c.sttPending > 0 || c.next != nil || len(c.queued) > 0 {
		return
	}
	text = strings.TrimSpace(text)
	if ok && text != "" {
		c.sayIdle(text, true)
		return
	}
	c.sayIdle(c.fixedIdle(), false)
}

// dropIdleGen stops an Idle.Generate call in progress; its answer is
// ignored.
func (c *call) dropIdleGen() {
	if g := c.idleGen; g != nil {
		c.idleGen = nil
		g.stop(context.Canceled)
	}
}

// conversation is the system prompt and the history as the caller heard
// it, including finished turns not yet committed.
func (c *call) conversation() []llm.Message {
	var out []llm.Message
	if c.cfg.SystemPrompt != "" {
		out = append(out, llm.Message{Role: "system", Content: c.cfg.SystemPrompt})
	}
	out = append(out, c.history...)
	heard := func(m string) bool { return c.heard[m] }
	for _, r := range c.pendingHist {
		out = append(out, r.HeardMessages(heard)...)
	}
	return out
}
