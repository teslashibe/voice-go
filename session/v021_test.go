package session_test

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
)

// startCall starts the rig's call with Start and returns it; Run's reason
// still arrives on r.done for r.end.
func (r *rig) startCall() *session.Call {
	r.t.Helper()
	s, err := session.New(r.cfg)
	if err != nil {
		r.t.Fatal(err)
	}
	r.sess = s
	cl, err := s.Start(context.Background(), r.line)
	if err != nil {
		r.t.Fatal(err)
	}
	go func() {
		reason, _ := cl.Wait()
		r.done <- reason
	}()
	return cl
}

func (r *rig) turnTimings() []session.TurnTimings {
	var out []session.TurnTimings
	for _, e := range r.list() {
		if tt, ok := e.(session.TurnTimings); ok {
			out = append(out, tt)
		}
	}
	return out
}

func messages(req llm.Request) []string {
	var out []string
	for _, m := range req.Messages[1:] {
		out = append(out, m.Role+":"+m.Content)
	}
	return out
}

// langSTT adds a language and scores to the fake transcriber's words.
type langSTT struct{ fakeSTT }

func (s *langSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	tr, err := s.fakeSTT.Transcribe(ctx, pcm, lang)
	if tr.Text != "" {
		conf, none := 0.91, 0.03
		tr.Language, tr.Confidence, tr.NoSpeechProb = "english", &conf, &none
	}
	return tr, err
}

func TestTranscriptLanguageReachesTheObserver(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
		r.cfg.STT = &langSTT{}
		r.run()
		r.say(lvlChange, time.Second) // into quiet: reported by the turn
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
		r.say(lvlTuesday, 600*time.Millisecond) // over the agent: reported by the session
		r.hush(time.Second)
		ct := r.callerTurns()
		if len(ct) != 2 {
			t.Fatalf("caller turns %+v", ct)
		}
		for _, c := range ct {
			if c.Language != "english" || c.Confidence == nil || *c.Confidence != 0.91 || c.NoSpeechProb == nil || *c.NoSpeechProb != 0.03 {
				t.Fatalf("caller turn %q: language %q confidence %v no-speech %v", c.Text, c.Language, c.Confidence, c.NoSpeechProb)
			}
		}
		r.line.Close()
		r.end()
	})
}

// openModel is the rig's model with each stream kept open after its events
// until the request's context ends, so the turn is still running.
type openModel struct{ m *fakeModel }

func (o openModel) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	ch, err := o.m.Stream(ctx, req)
	if err != nil {
		return nil, err
	}
	out := make(chan llm.Event, 16)
	go func() {
		defer close(out)
		for e := range ch {
			out <- e
		}
		<-ctx.Done()
	}()
	return out, nil
}

func TestHoldCutsTheTurnHoldsLinesAndSayStillWorks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
		r.cfg.Model = openModel{r.model}
		r.cfg.Idle = session.Idle{After: time.Second, Max: 3, Lines: []string{"Are you still there?"}}
		cl := r.startCall()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		// The last sentence waits for the stream to end, which it doesn't.
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 5 })
		if err := cl.Hold(context.Background()); err != nil {
			t.Fatalf("hold: %v", err)
		}
		if n := len(r.line.Clears()); n != 1 {
			t.Fatalf("%d clears at Hold", n)
		}
		r.hush(4 * time.Second) // idle lines would fall due at 1 s, 2 s and 3 s
		if idle := r.entries(session.EntryIdle); len(idle) != 0 {
			t.Fatalf("idle lines during the hold: %+v", idle)
		}
		cut := 0
		for _, b := range r.entries(session.EntryReply) {
			if !b.Heard {
				cut++
			}
		}
		if cut == 0 {
			t.Fatal("no reply sentence was cut")
		}
		if tt := r.turnTimings(); len(tt) != 1 || !tt[0].Cancelled {
			t.Fatalf("turn timings %+v", tt)
		}
		said := make(chan error, 1)
		go func() { said <- cl.Say(context.Background(), "Connecting you now.") }()
		r.hush(time.Second)
		if err := <-said; err != nil {
			t.Fatalf("say during the hold: %v", err)
		}
		if says := r.entries(session.EntrySay); len(says) != 1 || !says[0].Heard {
			t.Fatalf("say entries %+v", says)
		}
		if err := cl.Release(context.Background()); err != nil {
			t.Fatalf("release: %v", err)
		}
		if reason := r.end(); reason != session.EndReleased {
			t.Fatalf("reason %q", reason)
		}
		if r.line.Hangups() != 0 {
			t.Fatal("the line was hung up")
		}
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls", n)
		}
		if err := cl.Hold(context.Background()); !errors.Is(err, session.ErrCallEnded) {
			t.Fatalf("hold after release: %v", err)
		}
	})
}

func TestCallerWordsDuringHoldAreAnsweredAfterResume(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		cl := r.startCall()
		if err := cl.Hold(context.Background()); err != nil {
			t.Fatalf("hold: %v", err)
		}
		r.say(lvlChange, time.Second)
		r.hush(2 * time.Second)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model calls during the hold", n)
		}
		if ct := r.callerTurns(); len(ct) != 1 || ct[0].Ignored {
			t.Fatalf("caller turns %+v", ct)
		}
		if err := cl.Resume(context.Background()); err != nil {
			t.Fatalf("resume: %v", err)
		}
		r.hush(time.Second)
		reqs := r.model.requests()
		if len(reqs) != 1 {
			t.Fatalf("%d model calls after Resume", len(reqs))
		}
		if m := messages(reqs[0]); len(m) != 1 || m[0] != "user:I need to change my appointment" {
			t.Fatalf("request %q", m)
		}
		r.line.Close()
		r.end()
	})
}

func TestSayTimesOutWhenTheMarkNeverComes(t *testing.T) {
	for _, heard := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Sure.") })
			cl := r.startCall()
			type answer struct {
				err error
				at  time.Duration
			}
			said := make(chan answer, 1)
			go func() {
				err := cl.SayWith(context.Background(), "Please hold. Connecting you now.", session.SayOptions{HeardOnTimeout: heard})
				said <- answer{err, r.clock.Now().Sub(r.start)}
			}()
			// Two sentences of 400 ms that the line never reports: the wait
			// ends 800 ms + DefaultSayMargin after they were sent.
			r.hush(3700 * time.Millisecond)
			if len(said) != 0 {
				t.Fatalf("heard %v: Say returned early: %+v", heard, <-said)
			}
			r.hush(200 * time.Millisecond)
			var a answer
			select {
			case a = <-said:
			default:
				t.Fatalf("heard %v: Say still waiting at 3.9 s", heard)
			}
			want := 800*time.Millisecond + session.DefaultSayMargin
			if !errors.Is(a.err, session.ErrNotHeard) || !near(a.at, want, 40*time.Millisecond) {
				t.Fatalf("heard %v: Say returned %v at %v, want ErrNotHeard at %v", heard, a.err, a.at, want)
			}
			says := r.entries(session.EntrySay)
			if len(says) != 2 || says[0].Heard != heard || says[1].Heard != heard {
				t.Fatalf("heard %v: say entries %+v", heard, says)
			}
			// The call goes on: the caller's next words get a turn.
			r.say(lvlChange, time.Second)
			r.hush(time.Second)
			reqs := r.model.requests()
			if len(reqs) != 1 {
				t.Fatalf("heard %v: %d model calls after the timeout", heard, len(reqs))
			}
			wantMsgs := "user:I need to change my appointment"
			if heard {
				wantMsgs = "assistant:Please hold. Connecting you now.|" + wantMsgs
			}
			if got := joined(messages(reqs[0])); got != wantMsgs {
				t.Fatalf("heard %v: history %q, want %q", heard, got, wantMsgs)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestSayWithNegativeTimeoutWaitsForTheMark(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Sure.") })
		cl := r.startCall()
		said := make(chan error, 1)
		go func() {
			said <- cl.SayWith(context.Background(), "Please hold.", session.SayOptions{Timeout: -1})
		}()
		r.hush(10 * time.Second)
		if len(said) != 0 {
			t.Fatalf("Say returned without its mark: %v", <-said)
		}
		q := r.line.Queued()
		if len(q) != 1 || !r.line.Ack(q[0]) {
			t.Fatalf("marks %q", q)
		}
		r.hush(20 * time.Millisecond)
		if err := <-said; err != nil {
			t.Fatalf("say: %v", err)
		}
		r.line.Close()
		r.end()
	})
}

func TestCallerCannotBargeIntoTheQueuedEndOfASay(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Sure.") })
		r.cfg.BargeIn.MinWords = 0 // voice alone interrupts
		cl := r.startCall()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 1 })
		r.line.Ack(r.line.Queued()[0]) // the turn is over and was interruptible
		r.hush(200 * time.Millisecond)
		said := make(chan error, 1)
		go func() { said <- cl.Say(context.Background(), "Please hold.") }()
		r.waitFor("say queued", func() bool { return len(r.line.Queued()) == 2 })
		r.hush(20 * time.Millisecond) // all of the Say's audio is on the line; its mark isn't back
		r.say(lvlNoise, 600*time.Millisecond)
		r.hush(100 * time.Millisecond)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("the caller cut into the Say (%d clears)", n)
		}
		if b := r.bargeIns(); len(b) != 0 {
			t.Fatalf("barge-ins %+v", b)
		}
		if !r.line.Ack(r.line.Queued()[1]) {
			t.Fatal("say mark not reported")
		}
		r.hush(20 * time.Millisecond)
		if err := <-said; err != nil {
			t.Fatalf("say: %v", err)
		}
		r.line.Close()
		r.end()
	})
}

func joined(ss []string) string {
	out := ""
	for i, s := range ss {
		if i > 0 {
			out += "|"
		}
		out += s
	}
	return out
}
