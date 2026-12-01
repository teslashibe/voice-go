package session_test

import (
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

const (
	lvlStop   int16 = 24000
	lvlEcho   int16 = 28000
	lvlThanks int16 = 31000
	// lvlNoise is loud enough for the fake detector and too quiet for the
	// fake transcriber: a cough that transcribes to nothing.
	lvlNoise int16 = 999
)

func init() {
	phrases[lvlStop] = "stop"
	phrases[lvlEcho] = "your appointment is on Tuesday"
	phrases[lvlThanks] = "Thank you."
}

// tick moves the clock without feeding audio, for when the line no longer
// takes any (after Release).
func (r *rig) tick(d time.Duration) {
	for ; d > 0; d -= 20 * time.Millisecond {
		r.clock.Advance(20 * time.Millisecond)
		synctest.Wait()
	}
}

func (r *rig) bargeIns() []session.BargedIn {
	var out []session.BargedIn
	for _, e := range r.list() {
		if b, ok := e.(session.BargedIn); ok {
			out = append(out, b)
		}
	}
	return out
}

const longReply = "One. Two. Three. Four. Five. Six."

func TestInterruptPhraseCutsInBelowMinWords(t *testing.T) {
	for _, withPhrase := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
			r.cfg.BargeIn.MinWords = 3
			if withPhrase {
				r.cfg.BargeIn.InterruptPhrases = []string{"Stop!"}
			}
			r.run()
			r.say(lvlChange, time.Second)
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
			r.say(lvlStop, 600*time.Millisecond)
			r.hush(100 * time.Millisecond)
			if got := len(r.line.Clears()) == 1; got != withPhrase {
				t.Fatalf("phrase %v: cleared %v", withPhrase, got)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestBackoffDelaysAgentAudioAfterBargeIn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text(longReply)
			}
			return text("Okay, Tuesday it is.")
		})
		r.cfg.BargeIn.Backoff = 1200 * time.Millisecond
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(3 * time.Second)
		clears := r.line.Clears()
		if len(clears) != 1 {
			t.Fatalf("%d clears", len(clears))
		}
		clear := clears[0].Sub(r.start)
		var answer *session.BotEntry
		for _, b := range r.entries(session.EntryReply) {
			if b.Text == "Okay, Tuesday it is." {
				answer = &b
			}
		}
		if answer == nil || !near(answer.At, clear+1200*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("answer %+v; clear at %v", answer, clear)
		}
		for _, s := range r.line.Segments() {
			if s.Samples > 0 && !s.Cleared && !s.Start.Before(clears[0]) && s.Start.Before(clears[0].Add(1200*time.Millisecond)) {
				t.Fatalf("agent audio at %v, inside the backoff after the clear at %v", s.Start.Sub(r.start), clear)
			}
		}
		r.line.Close()
		r.end()
	})
}

func TestModelWritesTheFirstMessage(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("Hi, thanks for calling. How can I help?")
			}
			return text("Sure.")
		})
		r.cfg.FirstMessageFromModel = true
		r.cfg.FirstMessagePrompt = "Greet the caller."
		r.cfg.FirstMessage = "Unused fixed greeting."
		r.cfg.Tools, r.cfg.ToolSpecs = tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }), lookupSpec
		r.run()
		r.hush(2 * time.Second)
		first := r.entries(session.EntryFirst)
		if len(first) != 2 || first[0].Text != "Hi, thanks for calling." || !first[1].Heard {
			t.Fatalf("first entries %+v", first)
		}
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		r.waitFor("caller's turn", func() bool { return len(r.model.requests()) == 2 })
		reqs := r.model.requests()
		if m := reqs[0].Messages; len(m) != 2 || m[1].Role != "user" || m[1].Content != "Greet the caller." || reqs[0].Tools != nil {
			t.Fatalf("greeting request %+v", reqs[0])
		}
		var got []string
		for _, m := range reqs[1].Messages[1:] {
			got = append(got, m.Role+":"+m.Content)
		}
		if strings.Join(got, "|") != "assistant:Hi, thanks for calling. How can I help?|user:I need to change my appointment" {
			t.Fatalf("history %q", got)
		}
		if len(r.callerTurns()) != 1 {
			t.Fatalf("caller turns %+v", r.callerTurns())
		}
		r.line.Close()
		r.end()
	})
}

func TestIdleKeepCountCapsIdleLinesOverTheCall(t *testing.T) {
	for _, keep := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
			r.cfg.Idle = session.Idle{After: 5 * time.Second, Max: 1, Lines: []string{"Are you still there?"}, KeepCount: keep}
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

func TestVoiceAloneInterruptsWhenMinWordsIsZero(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
		r.cfg.BargeIn.MinWords = 0
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
		before := r.stt.calls.Load()
		r.say(lvlNoise, 500*time.Millisecond)
		if len(r.line.Clears()) != 1 {
			t.Fatal("voice alone did not interrupt")
		}
		if r.stt.calls.Load() != before {
			t.Fatal("the interruption waited for a transcript")
		}
		if b := r.bargeIns(); len(b) != 1 || b[0].Text != "" {
			t.Fatalf("barge-ins %+v", b)
		}
		r.line.Close()
		r.end()
	})
}

func TestEmptyInterruptionResumesTheAgent(t *testing.T) {
	for _, line := range []string{"", "Sorry, go ahead."} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("One. Two. Three.") })
			r.cfg.BargeIn.MinWords = 0
			r.cfg.BargeIn.ResumeLine = line
			r.run()
			r.say(lvlChange, time.Second)
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 3 })
			r.line.Ack(r.line.Queued()[0])
			r.say(lvlNoise, 500*time.Millisecond)
			if len(r.line.Clears()) != 1 {
				t.Fatal("no barge-in")
			}
			clear := r.line.Clears()[0].Sub(r.start)
			r.hush(3 * time.Second)
			q := r.line.Queued()
			if len(q) != 4 || !r.line.Ack(q[3]) {
				t.Fatalf("marks %q", q)
			}
			r.hush(20 * time.Millisecond)
			want := line
			if want == "" {
				want = "Two." // the sentence that was cut
			}
			res := r.entries(session.EntryResume)
			if len(res) != 1 || res[0].Text != want || !near(res[0].At, clear+session.DefaultResumeAfter, 40*time.Millisecond) {
				t.Fatalf("resume %+v; clear at %v", res, clear)
			}
			if n := len(r.model.requests()); n != 1 {
				t.Fatalf("%d model calls", n)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestEchoOfTheAgentIsNotABargeIn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Your appointment is on Tuesday at noon.") })
		r.cfg.BargeIn.EchoThreshold = session.DefaultEchoThreshold
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 1 })
		r.say(lvlEcho, 700*time.Millisecond) // every word is the agent's own
		r.hush(time.Second)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("the agent's echo cut it off (%d clears)", n)
		}
		r.say(lvlTuesday, 700*time.Millisecond) // 2 of 6 words are the agent's
		r.hush(100 * time.Millisecond)
		if n := len(r.line.Clears()); n != 1 {
			t.Fatalf("a real interruption was taken for echo (%d clears)", n)
		}
		r.line.Close()
		r.end()
	})
}

func TestEndOfTurnCheck(t *testing.T) {
	cases := []struct {
		name     string
		decision session.TurnDecision
		hushes   []time.Duration // silence fed after the caller speaks
		turns    []int           // model calls after each
	}{
		{"end now before the silence rule", session.TurnEndNow, []time.Duration{400 * time.Millisecond, 2 * time.Second}, []int{1, 1}},
		{"wait for the silence rule", session.TurnWait, []time.Duration{400 * time.Millisecond, 600 * time.Millisecond}, []int{0, 1}},
		{"keep listening past it", session.TurnKeepListening, []time.Duration{time.Second, 1500 * time.Millisecond}, []int{0, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r := newRig(t, false, func(i int, _ llm.Request) []llm.Event { return text("Sure.") })
				r.cfg.FirstMessage = "Hello."
				var mu sync.Mutex
				var checks []session.TurnCheck
				r.cfg.EndOfTurnCheck = func(_ context.Context, c session.TurnCheck) session.TurnDecision {
					mu.Lock()
					checks = append(checks, c)
					mu.Unlock()
					return tc.decision
				}
				r.run()
				r.hush(time.Second)
				r.say(lvlChange, time.Second)
				for i, d := range tc.hushes {
					r.hush(d)
					if n := len(r.model.requests()); n != tc.turns[i] {
						t.Fatalf("after hush %d: %d model calls, want %d", i, n, tc.turns[i])
					}
				}
				mu.Lock()
				defer mu.Unlock()
				if len(checks) == 0 {
					t.Fatal("the check was never asked")
				}
				c := checks[0]
				if c.Transcript != "I need to change my appointment" || c.LastAgentLine != "Hello." ||
					c.Pause < session.DefaultEndOfTurnCheckPause || len(c.Audio) == 0 {
					t.Fatalf("check %+v", session.TurnCheck{Transcript: c.Transcript, LastAgentLine: c.LastAgentLine, Pause: c.Pause})
				}
				if ct := r.callerTurns(); len(ct) != 1 || ct[0].Ignored {
					t.Fatalf("caller turns %+v", ct)
				}
				r.line.Close()
				r.end()
			})
		})
	}
}

// confSTT gives each phrase a confidence.
type confSTT struct {
	fakeSTT
	conf map[string]float64
}

func (s *confSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	tr, err := s.fakeSTT.Transcribe(ctx, pcm, lang)
	if c, ok := s.conf[tr.Text]; ok {
		tr.Confidence = &c
	}
	return tr, err
}

func TestHallucinatedTextsGetNoReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		r.cfg.STT = &confSTT{conf: map[string]float64{"I need to change my appointment": 0.3, "no wait it is for Tuesday": 0.9}}
		r.cfg.IgnoreTexts = []string{"thank you", "you", "."}
		r.cfg.MinConfidence = 0.5
		r.run()
		r.say(lvlThanks, 600*time.Millisecond) // on the list
		r.hush(time.Second)
		r.say(lvlChange, time.Second) // confidence 0.3
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model calls for ignored texts", n)
		}
		r.say(lvlTuesday, time.Second) // confidence 0.9
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls", n)
		}
		ct := r.callerTurns()
		if len(ct) != 3 || !ct[0].Ignored || ct[0].Text != "Thank you." || !ct[1].Ignored || ct[2].Ignored {
			t.Fatalf("caller turns %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

// countingDetector counts Reset calls.
type countingDetector struct {
	detector
	resets *atomic.Int32
}

func (d countingDetector) Reset() { d.resets.Add(1) }

func TestDetectorResetAfterEachCallerTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		var resets atomic.Int32
		r.cfg.Detector = func() (vad.Detector, error) { return countingDetector{resets: &resets}, nil }
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		if n := resets.Load(); n != 1 {
			t.Fatalf("%d resets after one turn", n)
		}
		r.hush(time.Second)
		r.say(lvlTuesday, time.Second)
		r.hush(800 * time.Millisecond)
		if n := resets.Load(); n != 2 {
			t.Fatalf("%d resets after two turns", n)
		}
		r.line.Close()
		r.end()
	})
}

func TestSayFromAToolThenReleaseKeepsTheLine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return []llm.Event{{ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function",
					Function: llm.FunctionCall{Name: "transfer", Arguments: "{}"}}}}}
			}
			return text("Anything else?")
		})
		sayErr := make(chan error, 1)
		r.cfg.ToolSpecs = []llm.Tool{{Type: "function", Function: llm.ToolFunction{Name: "transfer"}}}
		r.cfg.Tools = tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
			err := r.sess.Say(ctx, "Connecting you now. Please hold.")
			sayErr <- err
			if err == nil {
				err = r.sess.Release(ctx)
			}
			return "{}", err
		})
		r.run()
		if err := r.sess.Say(context.Background(), "x"); err != nil && err != session.ErrNoCall {
			t.Fatalf("say before the call: %v", err)
		}
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.tick(2 * time.Second)
		if err := <-sayErr; err != nil {
			t.Fatalf("say: %v", err)
		}
		if reason := r.end(); reason != session.EndReleased {
			t.Fatalf("reason %q", reason)
		}
		if r.line.Hangups() != 0 {
			t.Fatal("Release hung up the line")
		}
		says := r.entries(session.EntrySay)
		if len(says) != 2 || says[0].Text != "Connecting you now." || !says[0].Heard || !says[1].Heard {
			t.Fatalf("say entries %+v", says)
		}
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls; the model went on after Release", n)
		}
		if err := r.sess.Release(context.Background()); err != session.ErrNoCall {
			t.Fatalf("release after the call: %v", err)
		}
	})
}

func TestCallSayJoinsTheHistory(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		s, err := session.New(r.cfg)
		if err != nil {
			t.Fatal(err)
		}
		cl, err := s.Start(context.Background(), r.line)
		if err != nil {
			t.Fatal(err)
		}
		said := make(chan error, 1)
		go func() { said <- cl.Say(context.Background(), "This call may be recorded.") }()
		r.hush(time.Second)
		if err := <-said; err != nil {
			t.Fatalf("say: %v", err)
		}
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		r.waitFor("turn", func() bool { return len(r.model.requests()) == 1 })
		m := r.model.requests()[0].Messages
		if m[1].Role != "assistant" || m[1].Content != "This call may be recorded." {
			t.Fatalf("history %+v", m)
		}
		r.line.Close()
		if reason, _ := cl.Wait(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
		if err := cl.Say(context.Background(), "Too late."); err != session.ErrCallEnded {
			t.Fatalf("say after the call: %v", err)
		}
	})
}

func TestLineCacheDurationAndFixedLines(t *testing.T) {
	c := session.NewLineCache(&fakeVoice{})
	if _, ok := c.Duration("Hello.", "en"); ok {
		t.Fatal("duration of a line not cached")
	}
	if err := c.Warm(context.Background(), "en", "Hello."); err != nil {
		t.Fatal(err)
	}
	if d, ok := c.Duration("Hello.", "en"); !ok || d != 400*time.Millisecond {
		t.Fatalf("duration %v %v", d, ok)
	}
	cfg := session.Config{ToolLines: map[string]turn.ToolLines{"lookup": {Complete: "Got it.", Filler: "Checking."}},
		BargeIn: session.BargeIn{ResumeLine: "Go ahead."}}
	got := strings.Join(cfg.FixedLines(), "|")
	for _, want := range []string{"Got it.", "Checking.", "Go ahead."} {
		if !strings.Contains(got, want) {
			t.Fatalf("fixed lines %q lack %q", got, want)
		}
	}
}

func TestEndOfTurnCheckAnsweringAfterTheSilenceRule(t *testing.T) {
	never := session.TurnDecision(-1)
	cases := []struct {
		name     string
		decision session.TurnDecision
		answerAt time.Duration // after the end of speech
		turnAt   time.Duration // when the model is called, after the end of speech
	}{
		{"end now at 800 ms", session.TurnEndNow, 800 * time.Millisecond, 800 * time.Millisecond},
		{"keep listening runs to the cap", session.TurnKeepListening, 800 * time.Millisecond, session.DefaultEndOfTurnWait},
		{"wait ends at once", session.TurnWait, 900 * time.Millisecond, 900 * time.Millisecond},
		{"no answer ends at the cap", never, 0, session.DefaultEndOfTurnWait},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var mu sync.Mutex
				var modelAt, speechEnd time.Time
				var pause time.Duration
				r := newRig(t, false, nil)
				r.model.reply = func(int, llm.Request) []llm.Event {
					mu.Lock()
					modelAt = r.clock.Now()
					mu.Unlock()
					return text("Sure.")
				}
				r.cfg.EndOfTurnCheckPause = 200 * time.Millisecond
				r.cfg.EndOfTurnCheck = func(ctx context.Context, c session.TurnCheck) session.TurnDecision {
					mu.Lock()
					first := speechEnd.IsZero()
					if first {
						speechEnd, pause = r.clock.Now().Add(-c.Pause), c.Pause
					}
					mu.Unlock()
					if !first {
						return session.TurnWait
					}
					ready := make(chan struct{})
					if tc.decision != never {
						r.clock.AfterFunc(tc.answerAt-c.Pause, func() { close(ready) })
					}
					select {
					case <-ready:
						return tc.decision
					case <-ctx.Done():
						return session.TurnWait
					}
				}
				r.run()
				r.say(lvlChange, time.Second)
				r.hush(3 * time.Second)
				mu.Lock()
				got := modelAt.Sub(speechEnd)
				p := pause
				mu.Unlock()
				if modelAt.IsZero() || !near(got, tc.turnAt, 40*time.Millisecond) {
					t.Fatalf("turn at %v after the end of speech, want %v", got, tc.turnAt)
				}
				if p < 200*time.Millisecond || p >= session.DefaultEndOfTurnCheckPause {
					t.Fatalf("asked at a pause of %v with EndOfTurnCheckPause 200ms", p)
				}
				if n := len(r.model.requests()); n != 1 {
					t.Fatalf("%d model calls", n)
				}
				r.line.Close()
				r.end()
			})
		})
	}
}

func TestIgnoredWordsAfterBargeInResumeTheAgent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("One. Two. Three.") })
		r.cfg.BargeIn.MinWords = 0
		r.cfg.IgnoreTexts = []string{"thank you"}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 3 })
		r.say(lvlThanks, 500*time.Millisecond)
		r.hush(3 * time.Second)
		if q := r.line.Queued(); len(q) != 4 || !r.line.Ack(q[3]) {
			t.Fatalf("marks %q", r.line.Queued())
		}
		r.hush(20 * time.Millisecond)
		if res := r.entries(session.EntryResume); len(res) != 1 || res[0].Text != "One." {
			t.Fatalf("resume %+v", res)
		}
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls; the ignored words got a reply", n)
		}
		r.line.Close()
		r.end()
	})
}
