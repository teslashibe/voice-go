package session_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tts"
)

// detectSTT adds a language to the fake transcriber's words, detected only
// when the request named none, as stt.OpenAI reports it.
type detectSTT struct{ fakeSTT }

func (s *detectSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	tr, err := s.fakeSTT.Transcribe(ctx, pcm, lang)
	if tr.Text != "" {
		tr.Language, tr.LanguageDetected = "english", lang == ""
	}
	return tr, err
}

func TestLanguageDetectedReachesTheObserver(t *testing.T) {
	for _, lang := range []string{"", "en"} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
			r.cfg.STT = &detectSTT{}
			r.cfg.Language = lang
			r.run()
			r.say(lvlChange, time.Second) // into quiet: reported by the turn
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
			r.say(lvlTuesday, 600*time.Millisecond) // over the agent: reported by the session
			r.hush(time.Second)
			ct := r.callerTurns()
			if len(ct) != 2 {
				t.Fatalf("lang %q: caller turns %+v", lang, ct)
			}
			for _, c := range ct {
				if c.Language != "english" || c.LanguageDetected != (lang == "") {
					t.Fatalf("lang %q: caller turn %q: language %q detected %v", lang, c.Text, c.Language, c.LanguageDetected)
				}
			}
			r.line.Close()
			r.end()
		})
	}
}

// stallVoice is the rig's voice, except that for one sentence it gives
// 100 ms of audio and then nothing more until its context ends.
type stallVoice struct {
	fakeVoice
	stallOn string
}

func (v *stallVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	if text != v.stallOn {
		return v.fakeVoice.Speak(ctx, text, lang)
	}
	ch := make(chan tts.Chunk)
	go func() {
		defer close(ch)
		select {
		case ch <- tts.Chunk{PCM: make([]int16, tts.SampleRate/10)}:
		case <-ctx.Done():
			return
		}
		<-ctx.Done()
	}()
	return ch, nil
}

// failVoice is the rig's voice, except that it refuses one sentence.
type failVoice struct {
	fakeVoice
	failOn string
}

func (v *failVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	if text == v.failOn {
		return nil, errors.New("voice refused")
	}
	return v.fakeVoice.Speak(ctx, text, lang)
}

type sayAnswer struct {
	err error
	at  time.Duration
}

// sayAsync runs SayWith on its own goroutine and reports its answer and
// when it came.
func (r *rig) sayAsync(cl *session.Call, text string, opt session.SayOptions) chan sayAnswer {
	out := make(chan sayAnswer, 1)
	go func() {
		err := cl.SayWith(context.Background(), text, opt)
		out <- sayAnswer{err, r.clock.Now().Sub(r.start)}
	}()
	return out
}

func TestSayReturnsWithinSynthTimeoutWhenTheVoiceStallsMidLine(t *testing.T) {
	for _, bound := range []time.Duration{2 * time.Second, 0} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
			r.cfg.Voice = &stallVoice{stallOn: "Connecting you now."}
			cl := r.startCall()
			said := r.sayAsync(cl, "Please hold. Connecting you now.", session.SayOptions{SynthTimeout: bound})
			want := bound
			if want == 0 {
				want = session.DefaultSaySynthTimeout
			}
			// The second sentence's first 100 ms go out at once; then the
			// voice goes quiet.
			r.hush(want - 100*time.Millisecond)
			if len(said) != 0 {
				t.Fatalf("bound %v: Say returned early: %+v", bound, <-said)
			}
			r.hush(200 * time.Millisecond)
			var a sayAnswer
			select {
			case a = <-said:
			default:
				t.Fatalf("bound %v: Say still waiting past the bound", bound)
			}
			if !errors.Is(a.err, session.ErrSayStalled) || !errors.Is(a.err, session.ErrSayCut) ||
				!errors.Is(a.err, session.ErrNotHeard) || errors.Is(a.err, session.ErrSayTimeout) || !near(a.at, want, 40*time.Millisecond) {
				t.Fatalf("bound %v: Say returned %v at %v, want ErrSayStalled at %v", bound, a.err, a.at, want)
			}
			says := r.entries(session.EntrySay)
			if len(says) != 1 || says[0].Text != "Please hold." || !says[0].Heard {
				t.Fatalf("bound %v: say entries %+v", bound, says)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestSayErrorsTellATimeoutFromACut(t *testing.T) {
	t.Run("timeout", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Sure.") })
			cl := r.startCall()
			said := r.sayAsync(cl, "Please hold.", session.SayOptions{Timeout: time.Second})
			r.hush(1500 * time.Millisecond)
			a := <-said
			if !errors.Is(a.err, session.ErrSayTimeout) || !errors.Is(a.err, session.ErrNotHeard) || errors.Is(a.err, session.ErrSayCut) {
				t.Fatalf("Say returned %v", a.err)
			}
			r.line.Close()
			r.end()
		})
	})
	t.Run("voice failed", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
			r.cfg.Voice = &failVoice{failOn: "Connecting you now."}
			cl := r.startCall()
			said := r.sayAsync(cl, "Please hold. Connecting you now.", session.SayOptions{})
			r.hush(time.Second)
			a := <-said
			if !errors.Is(a.err, session.ErrSayCut) || !errors.Is(a.err, session.ErrNotHeard) ||
				errors.Is(a.err, session.ErrSayTimeout) || errors.Is(a.err, session.ErrSayStalled) {
				t.Fatalf("Say returned %v", a.err)
			}
			r.line.Close()
			r.end()
		})
	})
	t.Run("call ending", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Sure.") })
			r.cfg.MaxDuration = time.Second
			cl := r.startCall()
			said := r.sayAsync(cl, "Please hold.", session.SayOptions{Timeout: -1})
			r.hush(1500 * time.Millisecond)
			a := <-said
			if !errors.Is(a.err, session.ErrSayCut) || errors.Is(a.err, session.ErrSayTimeout) || !near(a.at, time.Second, 40*time.Millisecond) {
				t.Fatalf("Say returned %v at %v", a.err, a.at)
			}
			if reason := r.end(); reason != session.EndMaxDuration {
				t.Fatalf("reason %q", reason)
			}
		})
	})
}

func TestHoldLeavesAPlayingSayToBeHeard(t *testing.T) {
	const line = "Please hold. Connecting you now."
	// firstHeard: Hold comes after the caller heard the Say's first
	// sentence, so only the second is said again.
	for _, firstHeard := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
			r.cfg.Model = openModel{r.model} // the turn is still running at Hold
			cl := r.startCall()
			r.say(lvlChange, time.Second)
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 5 })
			said := r.sayAsync(cl, line, session.SayOptions{})
			r.waitFor("say queued", func() bool { return len(r.line.Queued()) == 7 })
			sayMarks := r.line.Queued()[5:]
			if firstHeard {
				for i := 0; !slices.Contains(r.line.Reported(), sayMarks[0]); i++ {
					if i > 200 {
						t.Fatal("the Say's first mark never came")
					}
					r.tick(20 * time.Millisecond)
				}
			}
			if err := cl.Hold(context.Background()); err != nil {
				t.Fatalf("firstHeard %v: hold: %v", firstHeard, err)
			}
			if n := len(r.line.Clears()); n != 1 {
				t.Fatalf("firstHeard %v: %d clears at Hold", firstHeard, n)
			}
			r.hush(2 * time.Second)
			var a sayAnswer
			select {
			case a = <-said:
			default:
				t.Fatalf("firstHeard %v: Say still waiting", firstHeard)
			}
			if a.err != nil {
				t.Fatalf("firstHeard %v: Say returned %v", firstHeard, a.err)
			}
			heard := map[string]int{}
			var got []string
			for _, b := range r.entries(session.EntrySay) {
				got = append(got, fmt.Sprintf("%s:%v", b.Text, b.Heard))
				if b.Heard {
					heard[b.Text]++
				}
			}
			if heard["Please hold."] != 1 || heard["Connecting you now."] != 1 {
				t.Fatalf("firstHeard %v: say entries %q", firstHeard, got)
			}
			want := []string{"Please hold.:false", "Connecting you now.:false", "Please hold.:true", "Connecting you now.:true"}
			if firstHeard {
				want = []string{"Please hold.:true", "Connecting you now.:false", "Connecting you now.:true"}
			}
			// Dropped marks are reported in no set order; compare as sets
			// of entries, then check the heard ones came last.
			if !sameItems(got, want) || got[len(got)-1] != "Connecting you now.:true" {
				t.Fatalf("firstHeard %v: say entries %q, want %q", firstHeard, got, want)
			}
			if r.line.Hangups() != 0 {
				t.Fatal("the line was hung up")
			}
			r.line.Close()
			r.end()
		})
	}
}

func sameItems(a, b []string) bool {
	a, b = slices.Clone(a), slices.Clone(b)
	slices.Sort(a)
	slices.Sort(b)
	return slices.Equal(a, b)
}

func TestHoldAndResumeWithAnEndedContextAreNotApplied(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		cl := r.startCall()
		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		expired, cancel2 := context.WithTimeout(context.Background(), -time.Second)
		defer cancel2()

		for _, c := range []struct {
			ctx  context.Context
			want error
		}{{cancelled, context.Canceled}, {expired, context.DeadlineExceeded}} {
			err := cl.Hold(c.ctx)
			if !errors.Is(err, session.ErrHoldNotApplied) || !errors.Is(err, c.want) {
				t.Fatalf("hold: %v", err)
			}
		}
		// Not on hold: the caller's words get a turn.
		r.say(lvlChange, time.Second)
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls; the call was held", n)
		}

		if err := cl.Hold(context.Background()); err != nil {
			t.Fatalf("hold: %v", err)
		}
		err := cl.Resume(cancelled)
		if !errors.Is(err, session.ErrResumeNotApplied) || !errors.Is(err, context.Canceled) {
			t.Fatalf("resume: %v", err)
		}
		// Still on hold: the caller's words wait.
		r.say(lvlTuesday, time.Second)
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls; the call was taken off hold", n)
		}
		if err := cl.Resume(context.Background()); err != nil {
			t.Fatalf("resume: %v", err)
		}
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 2 {
			t.Fatalf("%d model calls after Resume", n)
		}
		r.line.Close()
		r.end()
	})
}

// gateVoice is the rig's voice, except that its first request for one
// sentence blocks until its context ends and then until the test opens
// the gate, so the job asking for it is still sending at Hold and stops
// only when the test says.
type gateVoice struct {
	fakeVoice
	blockOn string
	gate    chan struct{}
	blocked chan struct{}
	once    sync.Once
}

func (v *gateVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	first := false
	if text == v.blockOn {
		v.once.Do(func() { first = true })
	}
	if !first {
		return v.fakeVoice.Speak(ctx, text, lang)
	}
	close(v.blocked)
	<-ctx.Done()
	<-v.gate
	return nil, ctx.Err()
}

func TestHistoryKeepsTheOrderTheCallerHeardAfterHoldRestartsASay(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text(longReply) })
		r.cfg.Model = openModel{r.model} // the turn is still running at Hold
		v := &gateVoice{blockOn: "Connecting you now.", gate: make(chan struct{}), blocked: make(chan struct{})}
		r.cfg.Voice = v
		cl := r.startCall()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 5 })
		said := r.sayAsync(cl, "Please hold. Connecting you now.", session.SayOptions{SynthTimeout: -1})
		r.waitFor("say's first sentence queued", func() bool { return len(r.line.Queued()) == 6 })
		<-v.blocked // the old job is now making the second sentence
		first := r.line.Queued()[5]
		for i := 0; !slices.Contains(r.line.Reported(), first); i++ {
			if i > 200 {
				t.Fatal("the Say's first mark never came")
			}
			r.tick(20 * time.Millisecond)
		}
		if err := cl.Hold(context.Background()); err != nil {
			t.Fatalf("hold: %v", err)
		}
		// The old job hasn't stopped: the rest of the line must wait for it.
		r.hush(time.Second)
		if n := len(r.line.Queued()); n != 6 {
			t.Fatalf("%d marks queued before the old job stopped", n)
		}
		close(v.gate)
		r.hush(time.Second)
		if a := <-said; a.err != nil {
			t.Fatalf("say: %v", a.err)
		}
		if err := cl.Resume(context.Background()); err != nil {
			t.Fatalf("resume: %v", err)
		}
		r.say(lvlTuesday, time.Second)
		r.hush(time.Second)
		reqs := r.model.requests()
		if len(reqs) != 2 {
			t.Fatalf("%d model calls", len(reqs))
		}
		got := joined(messages(reqs[1]))
		want := "user:I need to change my appointment|assistant:One. Two. Three. Four. Five.|" +
			"assistant:Please hold.|assistant:Connecting you now.|user:no wait it is for Tuesday"
		if got != want {
			t.Fatalf("history %q, want %q", got, want)
		}
		r.line.Close()
		r.end()
	})
}
