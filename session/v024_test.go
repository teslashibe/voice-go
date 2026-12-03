package session_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/tools"
)

// idleGenerator is an Idle.Generate that records what it was given.
type idleGenerator struct {
	mu   sync.Mutex
	ins  []session.IdleInput
	errs []error // ctx.Err() when each call returned
	gen  func(ctx context.Context, in session.IdleInput) (string, error)
}

func (g *idleGenerator) Generate(ctx context.Context, in session.IdleInput) (string, error) {
	g.mu.Lock()
	g.ins = append(g.ins, in)
	g.mu.Unlock()
	text, err := g.gen(ctx, in)
	g.mu.Lock()
	g.errs = append(g.errs, ctx.Err())
	g.mu.Unlock()
	return text, err
}

func (g *idleGenerator) inputs() []session.IdleInput {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]session.IdleInput(nil), g.ins...)
}

func (g *idleGenerator) ctxErrs() []error {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]error(nil), g.errs...)
}

func (r *rig) replyHeard() []session.ReplyHeard {
	var out []session.ReplyHeard
	for _, e := range r.list() {
		if h, ok := e.(session.ReplyHeard); ok {
			out = append(out, h)
		}
	}
	return out
}

func TestIdleGenerateSpeaksWrittenLines(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		g := &idleGenerator{gen: func(_ context.Context, in session.IdleInput) (string, error) {
			return []string{" Still with me? ", "Take your time."}[in.Count], nil
		}}
		r.cfg.Idle = session.Idle{After: 7 * time.Second, Max: 2, Lines: []string{"Are you still there?"}, Generate: g.Generate}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		r.hush(20 * time.Second)

		idle := r.entries(session.EntryIdle)
		if len(idle) != 2 || idle[0].Text != "Still with me?" || idle[1].Text != "Take your time." || !idle[0].Heard {
			t.Fatalf("idle lines %+v", idle)
		}
		if d := idle[1].At - idle[0].At; !near(d, 7400*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("second idle line %v after the first, want 7.4 s", d)
		}
		ins := g.inputs()
		if len(ins) != 2 {
			t.Fatalf("%d generate calls", len(ins))
		}
		m := ins[0].Messages
		if len(m) != 3 || m[0].Role != "system" || m[1].Content != "I need to change my appointment" ||
			m[2].Role != "assistant" || m[2].Content != "Sure." {
			t.Fatalf("first input's messages %+v", m)
		}
		if ins[0].Count != 0 || len(ins[0].Spoken) != 0 || !near(ins[0].Silence, 7*time.Second, 40*time.Millisecond) {
			t.Fatalf("first input %+v", ins[0])
		}
		if ins[1].Count != 1 || len(ins[1].Spoken) != 1 || ins[1].Spoken[0] != "Still with me?" ||
			!near(ins[1].Silence, 14400*time.Millisecond, 60*time.Millisecond) || len(ins[1].Messages) != 3 {
			t.Fatalf("second input %+v", ins[1])
		}
		if r.sess.Config().Lines.Has("Still with me?", "en") {
			t.Fatal("a generated line was kept in the line cache")
		}

		// Like fixed idle lines, generated ones stay out of the history, and
		// the count starts again in the next silence.
		r.say(lvlTuesday, time.Second)
		r.hush(time.Second)
		r.waitFor("second turn", func() bool { return len(r.model.requests()) == 2 })
		for _, msg := range r.model.requests()[1].Messages {
			if strings.Contains(msg.Content, "with me") || strings.Contains(msg.Content, "your time") {
				t.Fatalf("an idle line joined the history: %+v", r.model.requests()[1].Messages)
			}
		}
		r.hush(8 * time.Second)
		if ins := g.inputs(); len(ins) != 3 || ins[2].Count != 0 || len(ins[2].Messages) != 5 {
			t.Fatalf("input after the caller spoke %+v", ins)
		}
		r.line.Close()
		r.end()
	})
}

func TestIdleGenerateFallsBackToFixedLines(t *testing.T) {
	cases := []struct {
		name  string
		lines []string
		gen   func(ctx context.Context, in session.IdleInput) (string, error)
		at    time.Duration // when the fixed line starts
	}{
		{"error", []string{"Are you still there?"},
			func(context.Context, session.IdleInput) (string, error) { return "", errors.New("model down") }, 7 * time.Second},
		{"empty", []string{"Are you still there?"},
			func(context.Context, session.IdleInput) (string, error) { return "  \n", nil }, 7 * time.Second},
		{"timeout", []string{"Are you still there?"},
			func(ctx context.Context, _ session.IdleInput) (string, error) {
				<-ctx.Done()
				return "Too late.", nil
			}, 9 * time.Second},
		{"no lines", nil,
			func(context.Context, session.IdleInput) (string, error) { return "", errors.New("model down") }, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
				g := &idleGenerator{gen: tc.gen}
				r.cfg.Idle = session.Idle{After: 7 * time.Second, Max: 2, Lines: tc.lines, Generate: g.Generate,
					GenerateTimeout: 2 * time.Second}
				r.run()
				r.hush(10 * time.Second)
				idle := r.entries(session.EntryIdle)
				if tc.lines == nil {
					if len(idle) != 0 {
						t.Fatalf("idle lines %+v", idle)
					}
					// The failed attempt counts toward Max, and the next one
					// falls due After later.
					r.hush(10 * time.Second)
					if n := len(g.inputs()); n != 2 {
						t.Fatalf("%d generate calls, want 2", n)
					}
					if in := g.inputs()[1]; in.Count != 0 || !near(in.Silence, 14*time.Second, 40*time.Millisecond) {
						t.Fatalf("second input %+v", in)
					}
				} else {
					if len(idle) != 1 || idle[0].Text != "Are you still there?" || !near(idle[0].At, tc.at, 40*time.Millisecond) {
						t.Fatalf("idle lines %+v, want the fixed line at %v", idle, tc.at)
					}
					if tc.name == "timeout" {
						if errs := g.ctxErrs(); len(errs) != 1 || errs[0] == nil {
							t.Fatalf("the generator's ctx was not ended at the timeout: %v", errs)
						}
					}
				}
				r.line.Close()
				r.end()
			})
		})
	}
}

func TestIdleGenerateIsDroppedWhenTheCallerSpeaks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		started := make(chan struct{})
		g := &idleGenerator{gen: func(ctx context.Context, _ session.IdleInput) (string, error) {
			close(started)
			<-ctx.Done()
			return "Late line.", nil // ignores the cancel; must not be said
		}}
		r.cfg.Idle = session.Idle{After: 7 * time.Second, Max: 3, Lines: []string{"Are you still there?"}, Generate: g.Generate}
		r.run()
		r.hush(7100 * time.Millisecond)
		<-started
		r.say(lvlChange, time.Second)
		r.hush(2 * time.Second)
		r.waitFor("turn", func() bool { return len(r.model.requests()) == 1 })
		if errs := g.ctxErrs(); len(errs) != 1 || !errors.Is(errs[0], context.Canceled) {
			t.Fatalf("the generator's ctx: %v", errs)
		}
		if idle := r.entries(session.EntryIdle); len(idle) != 0 {
			t.Fatalf("idle lines %+v", idle)
		}
		if b := r.bargeIns(); len(b) != 0 {
			t.Fatalf("speech during generation was taken as a barge-in: %+v", b)
		}
		ct := r.callerTurns()
		if len(ct) != 1 || ct[0].Ignored {
			t.Fatalf("caller turns %+v", ct)
		}
		if rep := r.entries(session.EntryReply); len(rep) != 1 || rep[0].Text != "Sure." {
			t.Fatalf("replies %+v", rep)
		}
		r.line.Close()
		r.end()
	})
}

func TestCallerCanCutIntoAGeneratedIdleLine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		g := &idleGenerator{gen: func(context.Context, session.IdleInput) (string, error) {
			return "Are you still there? I can wait on the line.", nil
		}}
		r.cfg.Idle = session.Idle{After: 7 * time.Second, Max: 1, Generate: g.Generate}
		r.run()
		r.hush(7 * time.Second)
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		if b := r.bargeIns(); len(b) != 1 {
			t.Fatalf("barge-ins %+v", b)
		}
		idle := r.entries(session.EntryIdle)
		if len(idle) != 2 || !idle[0].Heard || idle[1].Heard {
			t.Fatalf("idle lines %+v", idle)
		}
		r.waitFor("turn", func() bool { return len(r.model.requests()) == 1 })
		r.line.Close()
		r.end()
	})
}

func TestIdleGenerateFollowsKeepCount(t *testing.T) {
	for _, keep := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
			g := &idleGenerator{gen: func(context.Context, session.IdleInput) (string, error) { return "Still with me?", nil }}
			r.cfg.Idle = session.Idle{After: 5 * time.Second, Max: 1, KeepCount: keep, Generate: g.Generate}
			r.run()
			r.hush(6 * time.Second)
			r.say(lvlChange, time.Second)
			r.hush(8 * time.Second)
			want := 2
			if keep {
				want = 1
			}
			if n := len(r.entries(session.EntryIdle)); n != want {
				t.Fatalf("keep %v: %d idle lines, want %d", keep, n, want)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestIdleFromModelAsksTheSessionModel(t *testing.T) {
	const instruction = "The caller has gone quiet. In one short sentence, check they're still there."
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(_ int, req llm.Request) []llm.Event {
			if last := req.Messages[len(req.Messages)-1]; last.Content == instruction {
				return []llm.Event{{Text: ` "Are you still `}, {Text: `there?" `}}
			}
			return text("Sure.")
		})
		r.cfg.Idle = session.Idle{After: 7 * time.Second, Max: 1, Generate: session.IdleFromModel(r.model, instruction)}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		r.hush(8 * time.Second)
		idle := r.entries(session.EntryIdle)
		if len(idle) != 1 || idle[0].Text != "Are you still there?" {
			t.Fatalf("idle lines %+v", idle)
		}
		reqs := r.model.requests()
		if len(reqs) != 2 {
			t.Fatalf("%d model calls", len(reqs))
		}
		m := reqs[1].Messages
		if len(m) != 4 || m[0].Role != "system" || m[2].Content != "Sure." || m[3].Role != "user" || m[3].Content != instruction ||
			len(reqs[1].Tools) != 0 {
			t.Fatalf("idle request %+v", reqs[1])
		}
		r.line.Close()
		r.end()
	})

	failing := &fakeModel{reply: func(int, llm.Request) []llm.Event { return []llm.Event{{Err: errors.New("boom")}} }}
	if _, err := session.IdleFromModel(failing, instruction)(context.Background(), session.IdleInput{}); err == nil {
		t.Fatal("a failed stream gave no error")
	}
}

func TestToolLearnsTheLineIsGone(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, toolReply)
		called := make(chan (<-chan struct{}), 1)
		release := make(chan struct{})
		var mu sync.Mutex
		woke, ctxErr := false, error(nil)
		r.cfg.ToolSpecs = lookupSpec
		r.cfg.Tools = tools.Func(func(ctx context.Context, _ llm.ToolCall) (string, error) {
			gone := session.LineGone(ctx)
			called <- gone
			<-gone
			mu.Lock()
			woke, ctxErr = true, ctx.Err()
			mu.Unlock()
			<-release
			return `{"booked":true}`, nil
		})
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		gone := <-called
		if gone == nil {
			t.Fatal("the tool's ctx carries no LineGone")
		}
		select {
		case <-gone:
			t.Fatal("LineGone closed with the line still up")
		default:
		}
		if session.LineGone(context.Background()) != nil {
			t.Fatal("LineGone of a ctx no call handed out is not nil")
		}
		r.line.Close()
		synctest.Wait()
		mu.Lock()
		if !woke || ctxErr != nil {
			t.Fatalf("after the hang-up the tool woke %v with ctx error %v", woke, ctxErr)
		}
		mu.Unlock()
		if len(r.done) != 0 {
			t.Fatal("Run returned before the tool answered")
		}
		for _, e := range r.list() {
			if _, ok := e.(session.CallEnded); ok {
				t.Fatal("CallEnded came before the tool returned")
			}
		}
		close(release)
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
		evs := r.list()
		res := -1
		for i, e := range evs {
			if tr, ok := e.(session.ToolResult); ok && tr.Result.Content == `{"booked":true}` {
				res = i
			}
		}
		if res < 0 || res > len(evs)-2 {
			t.Fatalf("the tool's result is missing or after CallEnded: %d of %d", res, len(evs))
		}
	})
}

func TestReplyHeardWhenEverySentenceIsHeard(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
			switch i {
			case 0:
				return text("Hello there.")
			case 1:
				return text("One. Two.")
			case 2:
				return text(longReply)
			}
			return text("Okay.")
		})
		r.cfg.FirstMessageFromModel = true
		r.run()
		r.hush(time.Second)
		r.say(lvlChange, time.Second)
		r.hush(2 * time.Second)
		h := r.replyHeard()
		if len(h) != 2 || !h[0].First || h[0].Text != "Hello there." || h[1].First || h[1].Text != "One. Two." || h[1].Sentences != 2 {
			t.Fatalf("replies heard %+v", h)
		}
		// It comes right after the last sentence's BotEntry.
		evs := r.list()
		for i, e := range evs {
			if hr, ok := e.(session.ReplyHeard); ok && hr.Text == "One. Two." {
				if b, ok := evs[i-1].(session.BotEntry); !ok || b.Text != "Two." || !b.Heard || hr.At < b.At+b.Duration {
					t.Fatalf("event before ReplyHeard %+v; ReplyHeard %+v", evs[i-1], hr)
				}
			}
		}

		// A reply the caller cuts into gets none.
		r.say(lvlTuesday, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) >= 9 })
		r.say(lvlAddress, time.Second)
		r.hush(3 * time.Second)
		if len(r.bargeIns()) != 1 {
			t.Fatalf("barge-ins %+v", r.bargeIns())
		}
		for _, hr := range r.replyHeard() {
			if strings.HasPrefix(hr.Text, "One. Two. Three.") {
				t.Fatalf("a cut reply was reported heard: %+v", hr)
			}
		}
		r.line.Close()
		r.end()
	})
}
