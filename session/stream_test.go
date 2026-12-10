package session_test

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/stt/batchstream"
	"github.com/teslashibe/voice-go/vad"
)

// scriptStream is a streaming recognizer the test speaks for.
type scriptStream struct {
	events chan stt.StreamEvent
	once   sync.Once
	mu     sync.Mutex
	wrote  int
	rate   int
	closed bool
}

func (s *scriptStream) Write(pcm []int16) error {
	s.mu.Lock()
	s.wrote += len(pcm)
	s.mu.Unlock()
	return nil
}
func (s *scriptStream) Events() <-chan stt.StreamEvent { return s.events }
func (s *scriptStream) Close() error {
	s.once.Do(func() {
		s.mu.Lock()
		s.closed = true
		s.mu.Unlock()
		close(s.events)
	})
	return nil
}

func (s *scriptStream) heard() time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	return time.Duration(s.wrote) * time.Second / time.Duration(s.rate)
}

type scriptStreamer struct {
	s   *scriptStream
	err error
}

func (f *scriptStreamer) OpenStream(_ context.Context, cfg stt.StreamConfig) (stt.Stream, error) {
	if f.err != nil {
		return nil, f.err
	}
	f.s = &scriptStream{events: make(chan stt.StreamEvent), rate: cfg.SampleRate}
	return f.s, nil
}

const fakeStream = "fake-stream"

// streamRig is a rig whose call has a scripted streaming recognizer.
type streamRig struct {
	*rig
	sr *scriptStreamer
}

// newStreamRig wires the recognizer in. With streamedText the batch
// recognizer sits under an stt.Streamed, so streamed words are used.
func newStreamRig(t *testing.T, manualMarks, streamedText bool, reply func(int, llm.Request) []llm.Event) *streamRig {
	r := &streamRig{rig: newRig(t, manualMarks, reply), sr: &scriptStreamer{}}
	r.cfg.Streaming = r.sr
	if streamedText {
		r.cfg.STT = stt.Streamed{Base: r.stt}
	}
	return r
}

// ev has the recognizer report e and lets the session take it in.
func (r *streamRig) ev(kind stt.StreamEventKind, turn int, text string, start, end time.Duration) {
	r.sr.s.events <- stt.StreamEvent{Kind: kind, Turn: turn, Text: text, Start: start, End: end, Source: fakeStream}
	synctest.Wait()
}

func (r *streamRig) up() { r.ev(stt.StreamUp, 0, "", 0, 0) }

func (r *streamRig) down(err error) {
	r.sr.s.events <- stt.StreamEvent{Kind: stt.StreamDown, Err: err, Source: fakeStream}
	synctest.Wait()
}

func (r *rig) userTexts() []string {
	var out []string
	for _, req := range r.model.requests() {
		out = append(out, req.Messages[len(req.Messages)-1].Content)
	}
	return out
}

func (r *rig) streamStates() []session.StreamState {
	var out []session.StreamState
	for _, e := range r.list() {
		if s, ok := e.(session.StreamState); ok {
			out = append(out, s)
		}
	}
	return out
}

func answer(string) func(int, llm.Request) []llm.Event {
	return func(int, llm.Request) []llm.Event { return text("Sure.") }
}

func TestStreamEndOfTurnEndsTheTurnAheadOfTheSilenceRule(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I would", 100*time.Millisecond, 400*time.Millisecond)
		r.ev(stt.StreamPartial, 0, "I would like to", 100*time.Millisecond, 900*time.Millisecond)
		r.hush(300 * time.Millisecond)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model calls before the end of turn", n)
		}
		r.ev(stt.StreamEndOfTurn, 0, "I would like to book a visit", 100*time.Millisecond, 1300*time.Millisecond)
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		// 300 ms after the caller stopped, not the silence rule's 700 ms.
		if at := r.clock.Now().Sub(r.start); at > 1400*time.Millisecond {
			t.Fatalf("the turn started at %s", at)
		}
		if got := r.userTexts(); len(got) != 1 || got[0] != "I would like to book a visit" {
			t.Fatalf("model heard %q", got)
		}
		if n := r.stt.calls.Load(); n != 0 {
			t.Fatalf("the batch recognizer was asked %d times", n)
		}
		r.hush(2 * time.Second) // the silence rule has nothing left to end
		turns := r.callerTurns()
		if len(turns) != 1 {
			t.Fatalf("%d caller turns", len(turns))
		}
		ct := turns[0]
		if ct.EndedBy != session.TurnEndedByStream || ct.Recognizer != fakeStream || ct.Backup || ct.Ignored {
			t.Fatalf("caller turn %+v", ct)
		}
		if !near(ct.FinalAfter, 300*time.Millisecond, 60*time.Millisecond) {
			t.Fatalf("final after %s", ct.FinalAfter)
		}
		if got := r.sr.s.heard(); !near(got, 3300*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("the recognizer was given %s of audio", got)
		}
		r.line.Close()
		r.end()
		if !r.sr.s.closed {
			t.Fatal("the stream was not closed at hang-up")
		}
	})
}

func TestStreamWithoutStreamedOnlyDecidesTheEndOfTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, false, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "the recognizer's words", 100*time.Millisecond, 1200*time.Millisecond)
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		// The batch recognizer transcribed the audio; the stream only timed the turn.
		if got := r.userTexts(); len(got) != 1 || got[0] != phrases[lvlChange] {
			t.Fatalf("model heard %q", got)
		}
		if ct := r.callerTurns()[0]; ct.EndedBy != session.TurnEndedByStream || ct.Backup || ct.Recognizer != "" {
			t.Fatalf("caller turn %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamHoldsTheSilenceRuleWhileTheCallerPauses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "my number is", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(2 * time.Second) // well past the 700 ms rule: the recognizer says the caller is not done
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model calls during the caller's pause", n)
		}
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(250 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "my number is five five five one two one two", 100*time.Millisecond, 3850*time.Millisecond)
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.userTexts(); len(got) != 1 || got[0] != "my number is five five five one two one two" {
			t.Fatalf("model heard %q", got)
		}
		if n := len(r.callerTurns()); n != 1 {
			t.Fatalf("%d caller turns", n)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamBackstopEndsATurnTheRecognizerNeverEnds(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(6 * time.Second)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model calls before the backstop", n)
		}
		r.hush(700 * time.Millisecond) // 6.5 s after the caller's last speech
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.userTexts(); len(got) != 1 || got[0] != phrases[lvlChange] {
			t.Fatalf("model heard %q", got)
		}
		ct := r.callerTurns()[0]
		if ct.EndedBy != session.TurnEndedBySilence || !ct.Backup {
			t.Fatalf("caller turn %+v", ct)
		}
		if ct.FinalAfter < 6400*time.Millisecond || ct.FinalAfter > 6700*time.Millisecond {
			t.Fatalf("final after %s", ct.FinalAfter)
		}
		// The recognizer's own end comes at last: those words were answered.
		r.ev(stt.StreamEndOfTurn, 0, "I need to change my appointment", 100*time.Millisecond, 7600*time.Millisecond)
		r.hush(time.Second)
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls, the late end of turn was answered again", n)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamDownMidTurnFallsBackToSilenceAndBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, 500*time.Millisecond)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.down(errors.New("socket dropped"))
		r.say(lvlChange, 500*time.Millisecond)
		r.up() // it reconnects before the caller stops, having missed half the turn
		r.ev(stt.StreamStartOfTurn, 1, "my appointment", 600*time.Millisecond, 900*time.Millisecond)
		r.hush(500 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 1, "my appointment", 600*time.Millisecond, 1500*time.Millisecond)
		if n := len(r.model.requests()); n != 0 {
			t.Fatal("half a transcript ended the turn")
		}
		r.hush(300 * time.Millisecond) // the silence rule, 700 ms after the caller stopped
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		// The batch recognizer got the whole turn's audio: no words lost.
		if got := r.userTexts(); len(got) != 1 || got[0] != phrases[lvlChange] {
			t.Fatalf("model heard %q", got)
		}
		if ct := r.callerTurns()[0]; ct.EndedBy != session.TurnEndedBySilence || !ct.Backup {
			t.Fatalf("caller turn %+v", ct)
		}
		states := r.streamStates()
		if len(states) != 3 || !states[0].Up || states[1].Up || states[1].Err == nil || !states[2].Up {
			t.Fatalf("stream states %+v", states)
		}

		// The next turn is the recognizer's again.
		r.hush(time.Second) // the reply plays out
		r.waitFor("the reply played", func() bool { return len(r.line.Reported()) == 1 })
		r.say(lvlTuesday, 600*time.Millisecond)
		now := r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 2, "Tuesday", now-500*time.Millisecond, now)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 2, "Tuesday at ten please", now-500*time.Millisecond, now+200*time.Millisecond)
		r.waitFor("the second reply", func() bool { return len(r.model.requests()) == 2 })
		if got := r.userTexts()[1]; got != "Tuesday at ten please" {
			t.Fatalf("second turn %q", got)
		}
		if ct := r.callerTurns()[1]; ct.EndedBy != session.TurnEndedByStream || ct.Backup {
			t.Fatalf("second caller turn %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamDownWhileWaitingOnItEndsTheTurnAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(1500 * time.Millisecond) // the silence rule fired and is waiting on the recognizer
		if n := len(r.model.requests()); n != 0 {
			t.Fatal("the turn ended while the recognizer was following it")
		}
		r.down(errors.New("stalled"))
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.userTexts(); len(got) != 1 || got[0] != phrases[lvlChange] {
			t.Fatalf("model heard %q", got)
		}
		if at := r.clock.Now().Sub(r.start); at > 2600*time.Millisecond {
			t.Fatalf("the fallback waited until %s", at)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamThatCannotOpenLeavesTheBatchPath(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.sr.err = errors.New("no key")
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.userTexts(); len(got) != 1 || got[0] != phrases[lvlChange] {
			t.Fatalf("model heard %q", got)
		}
		states := r.streamStates()
		if len(states) != 1 || states[0].Up || !states[0].Final || states[0].Err == nil {
			t.Fatalf("stream states %+v", states)
		}
		if ct := r.callerTurns()[0]; !ct.Backup || ct.EndedBy != session.TurnEndedBySilence {
			t.Fatalf("caller turn %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamTurnTheDetectorDidNotHear(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		r.hush(time.Second) // too quiet for the detector; the recognizer hears a word in it
		r.ev(stt.StreamStartOfTurn, 0, "yes", 300*time.Millisecond, 600*time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "yes", 300*time.Millisecond, 1000*time.Millisecond)
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.userTexts(); len(got) != 1 || got[0] != "yes" {
			t.Fatalf("model heard %q", got)
		}
		ct := r.callerTurns()[0]
		if ct.EndedBy != session.TurnEndedByStream || !near(ct.Start, 300*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("caller turn %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

func TestStreamedWordsOverTheAgentFollowTheInterruptionRules(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, true, true, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("One. Two. Three.")
			}
			return text("Okay, Tuesday it is.")
		})
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "I need to change my appointment", 100*time.Millisecond, 1200*time.Millisecond)
		r.waitFor("three sentences queued", func() bool { return len(r.line.Queued()) == 3 })
		q := r.line.Queued()
		r.line.Ack(q[0])

		// A backchannel over the agent: the recognizer ends it, nothing is cut.
		r.say(lvlMmHmm, 300*time.Millisecond)
		now := r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 1, "mm-hmm", now-250*time.Millisecond, now)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 1, "mm-hmm", now-250*time.Millisecond, now+200*time.Millisecond)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("a backchannel cleared the line %d times", n)
		}

		// Real words over the agent: cut, and answered with the streamed text.
		r.hush(300 * time.Millisecond)
		r.say(lvlTuesday, 300*time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 2, "no wait", now-250*time.Millisecond, now)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 2, "no wait make it Tuesday", now-250*time.Millisecond, now+200*time.Millisecond)
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		if n := len(r.line.Clears()); n != 1 {
			t.Fatalf("%d clears", n)
		}
		if got := r.userTexts()[1]; got != "no wait make it Tuesday" {
			t.Fatalf("second turn %q", got)
		}
		var ignored []string
		for _, c := range r.callerTurns() {
			if c.Ignored {
				ignored = append(ignored, c.Text)
			}
		}
		if !slices.Equal(ignored, []string{"mm-hmm"}) {
			t.Fatalf("ignored %q", ignored)
		}
		r.line.Close()
		r.end()
	})
}

// captureSTT records the audio it is asked to transcribe.
type captureSTT struct {
	fakeSTT
	mu   sync.Mutex
	clip [][]int16
}

func (s *captureSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	s.mu.Lock()
	s.clip = append(s.clip, append([]int16(nil), pcm...))
	s.mu.Unlock()
	return s.fakeSTT.Transcribe(ctx, pcm, lang)
}

// TestBatchStreamIsTheSessionsOwnPath runs the same call twice, once on the
// session's own silence rule and batch recognizer and once with that path
// behind the streaming interface, and expects the same audio transcribed,
// the same words and the same replies at the same moments.
func TestBatchStreamIsTheSessionsOwnPath(t *testing.T) {
	type outcome struct {
		clips   [][]int16
		users   []string
		turns   []string
		replies []string
	}
	play := func(t *testing.T, streaming bool) outcome {
		var out outcome
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
				return text([]string{"Sure, which day?", "Tuesday works."}[min(i, 1)])
			})
			cap := &captureSTT{}
			r.cfg.STT = cap
			if streaming {
				r.cfg.Streaming = &batchstream.Recognizer{STT: cap, Source: "batch",
					Detector: func() (vad.Detector, error) { return detector{}, nil },
					Endpointer: vad.EndpointerConfig{Threshold: session.DefaultThreshold,
						MinSpeech: session.DefaultMinSpeech, Silence: session.DefaultSilence}}
				r.cfg.STT = stt.Streamed{Base: failSTT{}}
			}
			r.run()
			synctest.Wait()
			r.say(lvlChange, 1300*time.Millisecond)
			r.hush(2 * time.Second) // the turn ends 700 ms in; the reply plays out
			r.waitFor("first reply", func() bool { return len(r.line.Reported()) == 1 })
			r.say(lvlTuesday, 700*time.Millisecond)
			r.hush(2 * time.Second)
			r.waitFor("second reply", func() bool { return len(r.line.Reported()) == 2 })
			cap.mu.Lock()
			out.clips = cap.clip
			cap.mu.Unlock()
			out.users = r.userTexts()
			for _, c := range r.callerTurns() {
				out.turns = append(out.turns, strings.Join([]string{c.Text, c.Start.String(), c.End.String()}, "|"))
			}
			for _, b := range r.entries(session.EntryReply) {
				out.replies = append(out.replies, b.Text+"|"+b.At.String())
			}
			r.line.Close()
			r.end()
		})
		return out
	}
	own, behind := play(t, false), play(t, true)
	if len(own.clips) != 2 || len(behind.clips) != 2 {
		t.Fatalf("clips transcribed: %d on the session's path, %d behind the interface", len(own.clips), len(behind.clips))
	}
	for i := range own.clips {
		if !slices.Equal(own.clips[i], behind.clips[i]) {
			t.Errorf("clip %d differs: %d samples against %d", i, len(own.clips[i]), len(behind.clips[i]))
		}
	}
	if !slices.Equal(own.users, behind.users) || !slices.Equal(own.turns, behind.turns) || !slices.Equal(own.replies, behind.replies) {
		t.Fatalf("the two paths differ:\n own    %q %q %q\n behind %q %q %q",
			own.users, own.turns, own.replies, behind.users, behind.turns, behind.replies)
	}
}

// failSTT fails any request: nothing should reach it.
type failSTT struct{}

func (failSTT) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	return stt.Transcript{}, errors.New("the batch recognizer was asked directly")
}

// A turn that Config.EndOfTurnCheck ended is answered once: the
// recognizer's own end of turn for the same words, arriving late, starts
// no second turn.
func TestATurnEndedByTheCheckIsNotAnsweredAgainByTheRecognizer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.cfg.EndOfTurnCheck = func(context.Context, session.TurnCheck) session.TurnDecision {
			return session.TurnEndNow
		}
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(300 * time.Millisecond) // the check is asked at the pause; no recognizer turn is open yet
		r.waitFor("the reply", func() bool { return len(r.model.requests()) == 1 })
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 900*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, phrases[lvlChange], 100*time.Millisecond, 1100*time.Millisecond)
		r.hush(4 * time.Second)
		if len(r.callerTurns()) != 1 || len(r.model.requests()) != 1 {
			t.Fatalf("%d caller turns, model asked about %q for one thing said", len(r.callerTurns()), r.userTexts())
		}
		for _, e := range r.list() {
			if _, ok := e.(session.BargedIn); ok {
				t.Fatal("the recognizer's late end of turn cut the reply")
			}
		}
		r.line.Close()
		r.end()
	})
}

// An end of turn that is discarded because the silence rule had already
// answered its audio leaves the words said since to the silence rule too:
// a later recognizer turn does not end them with only its own part.
func TestWordsSaidAfterADiscardedEndOfTurnAreNotLost(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, answer(""))
		r.run()
		synctest.Wait()
		r.up()
		// The recognizer is late: the silence rule and STT answer.
		r.say(lvlChange, 500*time.Millisecond)
		r.hush(800 * time.Millisecond)
		r.waitFor("the first reply", func() bool { return len(r.model.requests()) == 1 })
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 1300*time.Millisecond)
		r.hush(1500 * time.Millisecond)
		r.waitFor("the reply played", func() bool { return len(r.line.Reported()) == 1 })

		// The caller goes on while the recognizer still has that turn open.
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(200 * time.Millisecond)
		now := r.clock.Now().Sub(r.start)
		r.ev(stt.StreamEndOfTurn, 0, phrases[lvlChange]+" no wait it is", 100*time.Millisecond, now)
		// The caller finishes the sentence, which the recognizer hears as a
		// new turn.
		r.say(lvlTuesday, 400*time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 1, "for", now-300*time.Millisecond, now)
		r.hush(200 * time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamEndOfTurn, 1, "for Tuesday", now-500*time.Millisecond, now)
		r.hush(3 * time.Second)
		got := r.userTexts()
		if len(got) != 2 || got[1] != phrases[lvlTuesday] {
			t.Fatalf("the model was asked about %q, want the whole second sentence", got)
		}
		if ct := r.callerTurns()[1]; ct.EndedBy != session.TurnEndedBySilence || !ct.Backup {
			t.Fatalf("second caller turn %+v", ct)
		}
		r.line.Close()
		r.end()
	})
}

// A word about a turn that has ended is ignored: a batch recognizer's slow
// partial of the turn being answered is no interruption.
func TestALateWordAboutAnEndedTurnIsIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, true, true, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("One. Two. Three.")
			}
			return text("Okay.")
		})
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, phrases[lvlChange], 100*time.Millisecond, 1200*time.Millisecond)
		r.waitFor("three sentences queued", func() bool { return len(r.line.Queued()) == 3 })
		r.line.Ack(r.line.Queued()[0])

		// A backchannel over the agent, then turn 0's partial and a second
		// end of turn for it, both late.
		r.say(lvlMmHmm, 500*time.Millisecond)
		now := r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 1, "mm-hmm", now-450*time.Millisecond, now)
		r.ev(stt.StreamPartial, 0, "I need to change my", 100*time.Millisecond, 900*time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, phrases[lvlChange], 100*time.Millisecond, 1200*time.Millisecond)
		r.hush(300 * time.Millisecond)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("a late word about the turn being answered cut the agent (%d clears)", n)
		}
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model requests", n)
		}
		r.line.Close()
		r.end()
	})
}
