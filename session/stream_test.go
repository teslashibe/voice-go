package session_test

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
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

// bookingTools counts the bookings a call made.
type bookingTools struct {
	mu    sync.Mutex
	calls []string
}

func (b *bookingTools) Call(_ context.Context, c llm.ToolCall) (string, error) {
	b.mu.Lock()
	b.calls = append(b.calls, c.Function.Arguments)
	b.mu.Unlock()
	return `{"booked":true}`, nil
}

func (b *bookingTools) count() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.calls)
}

var bookSpec = []llm.Tool{{Type: "function", Function: llm.ToolFunction{Name: "book_appointment"}}}

// booker answers the caller's words with a booking call, and the booking's
// result with a confirmation.
func booker(_ int, req llm.Request) []llm.Event {
	if last := req.Messages[len(req.Messages)-1]; last.Role == "tool" {
		return text("You are booked.")
	}
	return []llm.Event{{ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function",
		Function: llm.FunctionCall{Name: "book_appointment", Arguments: `{"for":"` + req.Messages[len(req.Messages)-1].Content + `"}`}}}}}
}

// chainProbe is the application's side of a call: a recognizer wrapper and
// a model wrapper, each counting how often it was entered.
type chainProbe struct {
	stt     stt.Transcriber
	model   llm.Model
	sttIn   atomic.Int32
	modelIn atomic.Int32
	clips   []int
	mu      sync.Mutex
}

func (p *chainProbe) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	p.sttIn.Add(1)
	p.mu.Lock()
	p.clips = append(p.clips, len(pcm))
	p.mu.Unlock()
	return p.stt.Transcribe(ctx, pcm, lang)
}

func (p *chainProbe) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	p.modelIn.Add(1)
	return p.model.Stream(ctx, req)
}

// newEarlyRig is a call with early ends of turn on: the fake model is the
// provider, asked early as EarlyModel, and the call's own recognizer and
// model chains go through a chainProbe.
func newEarlyRig(t *testing.T) (*streamRig, *bookingTools, *chainProbe) {
	return newEarlyRigWith(t, true)
}

func newEarlyRigWith(t *testing.T, streamedText bool) (*streamRig, *bookingTools, *chainProbe) {
	r := newStreamRig(t, false, streamedText, booker)
	book := &bookingTools{}
	r.cfg.Tools, r.cfg.ToolSpecs = book, bookSpec
	probe := &chainProbe{stt: r.cfg.STT, model: llm.Prefetched{Base: r.model}}
	r.cfg.STT, r.cfg.Model, r.cfg.EarlyModel = probe, probe, r.model
	r.cfg.EarlyEndOfTurn = true
	return r, book, probe
}

func (r *rig) earlyTurns() []session.EarlyTurn {
	var out []session.EarlyTurn
	for _, e := range r.list() {
		if x, ok := e.(session.EarlyTurn); ok {
			out = append(out, x)
		}
	}
	return out
}

func (r *rig) toolCallEvents() int {
	n := 0
	for _, e := range r.list() {
		if _, ok := e.(session.ToolCall); ok {
			n++
		}
	}
	return n
}

// TestWithdrawnEarlyTurnCannotBook is the proof for early ends of turn: the
// model answered the early transcript with a booking, the caller went on,
// and the booking never ran. Only the caller's finished turn booked.
func TestWithdrawnEarlyTurnCannotBook(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, probe := newEarlyRig(t)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.hush(100 * time.Millisecond)
		// The provider was asked and has answered with a booking call.
		// Nothing of that has reached the clinic, the line or the record,
		// and nothing of the call's own chain has been entered.
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model requests after the early end of turn", n)
		}
		quiet := func(when string) {
			t.Helper()
			if book.count() != 0 || r.voice.count() != 0 || len(r.line.Queued()) != 0 ||
				len(r.callerTurns()) != 0 || r.toolCallEvents() != 0 || probe.sttIn.Load() != 0 || probe.modelIn.Load() != 0 {
				t.Fatalf("%s: %d bookings, %d sentences rendered, %d played, %d caller turns, %d tool events, recognizer chain entered %d times, model chain %d",
					when, book.count(), r.voice.count(), len(r.line.Queued()), len(r.callerTurns()), r.toolCallEvents(),
					probe.sttIn.Load(), probe.modelIn.Load())
			}
		}
		quiet("while the early turn waits")

		r.ev(stt.StreamTurnResumed, 0, "book me in for Tuesday", 100*time.Millisecond, 1250*time.Millisecond)
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(time.Second) // long enough for anything the cancelled turn still meant to do
		quiet("after the caller went on")
		early := r.earlyTurns()
		if len(early) != 1 || early[0].Used || early[0].Reason != "resumed" || early[0].Text != "book me in for Tuesday" {
			t.Fatalf("early turns %+v", early)
		}

		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday no wait Wednesday", 100*time.Millisecond, 2850*time.Millisecond)
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		if book.calls[0] != `{"for":"book me in for Tuesday no wait Wednesday"}` {
			t.Fatalf("booked %s", book.calls[0])
		}
		// The finished turn starts from a clean history: the withdrawn turn
		// left no message behind.
		reqs := r.model.requests()
		if len(reqs) != 3 {
			t.Fatalf("%d model requests", len(reqs))
		}
		var second []string
		for _, m := range reqs[1].Messages {
			second = append(second, m.Role+":"+m.Content)
		}
		if strings.Join(second, "|") != "system:You answer the phone for a small office.|user:book me in for Tuesday no wait Wednesday" {
			t.Fatalf("the finished turn's request: %q", second)
		}
		turns := r.callerTurns()
		if len(turns) != 1 || turns[0].Early || turns[0].Text != "book me in for Tuesday no wait Wednesday" {
			t.Fatalf("caller turns %+v", turns)
		}
		r.hush(time.Second)
		if book.count() != 1 || r.toolCallEvents() != 1 {
			t.Fatalf("%d bookings, %d tool events", book.count(), r.toolCallEvents())
		}
		r.line.Close()
		r.end()
	})
}

func TestConfirmedEarlyTurnUsesTheHeldAnswer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, probe := newEarlyRig(t)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.hush(200 * time.Millisecond)
		if len(r.model.requests()) != 1 || book.count() != 0 || r.voice.count() != 0 || len(r.callerTurns()) != 0 ||
			probe.sttIn.Load() != 0 || probe.modelIn.Load() != 0 {
			t.Fatalf("before the final end of turn: %d requests, %d bookings, %d sentences, %d caller turns, chain entered %d/%d",
				len(r.model.requests()), book.count(), r.voice.count(), len(r.callerTurns()), probe.sttIn.Load(), probe.modelIn.Load())
		}
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1350*time.Millisecond)
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		r.waitFor("the reply", func() bool { return len(r.line.Queued()) == 1 })
		// One request for the caller's words (the early one, reused) and one
		// after the tool: the provider was not asked twice for the same
		// turn, though the call's own chain was entered for both rounds.
		if n := len(r.model.requests()); n != 2 {
			t.Fatalf("%d model requests", n)
		}
		if probe.modelIn.Load() != 2 || probe.sttIn.Load() != 1 {
			t.Fatalf("chain entered %d times for the model, %d for the recognizer", probe.modelIn.Load(), probe.sttIn.Load())
		}
		turns := r.callerTurns()
		if len(turns) != 1 || !turns[0].Early || turns[0].EndedBy != session.TurnEndedByStream {
			t.Fatalf("caller turns %+v", turns)
		}
		early := r.earlyTurns()
		if len(early) != 1 || !early[0].Used || !near(early[0].Lead, 200*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("early turns %+v", early)
		}
		r.hush(time.Second)
		var tt *session.TurnTimings
		for _, e := range r.list() {
			if x, ok := e.(session.TurnTimings); ok {
				tt = &x
			}
		}
		if tt == nil || !near(tt.Timing.EarlyLead, 200*time.Millisecond, 40*time.Millisecond) {
			t.Fatalf("turn timings %+v", tt)
		}
		r.line.Close()
		r.end()
	})
}

func TestEarlyTurnIsDroppedWhenTheFinalWordsDiffer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, _ := newEarlyRig(t)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.hush(150 * time.Millisecond)
		// No TurnResumed came, but the final words are not the early ones.
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Thursday", 100*time.Millisecond, 1300*time.Millisecond)
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		r.hush(time.Second)
		if book.count() != 1 || book.calls[0] != `{"for":"book me in for Thursday"}` {
			t.Fatalf("bookings %q", book.calls)
		}
		early := r.earlyTurns()
		if len(early) != 1 || early[0].Used || early[0].Reason != "changed" {
			t.Fatalf("early turns %+v", early)
		}
		if turns := r.callerTurns(); len(turns) != 1 || turns[0].Early {
			t.Fatalf("caller turns %+v", turns)
		}
		r.line.Close()
		r.end()
	})
}

func TestEarlyTurnIsDroppedWhenTheRecognizerGoesDown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, _ := newEarlyRig(t)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.down(errors.New("socket dropped"))
		r.hush(300 * time.Millisecond)
		if book.count() != 0 || len(r.callerTurns()) != 0 {
			t.Fatalf("%d bookings, %d caller turns from a turn nobody confirmed", book.count(), len(r.callerTurns()))
		}
		r.hush(400 * time.Millisecond) // the silence rule ends the turn; the batch recognizer has the words
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		if book.calls[0] != `{"for":"`+phrases[lvlChange]+`"}` {
			t.Fatalf("booked %s", book.calls[0])
		}
		if early := r.earlyTurns(); len(early) != 1 || early[0].Reason != "down" {
			t.Fatalf("early turns %+v", early)
		}
		r.line.Close()
		r.end()
	})
}

func TestEarlyEndOfTurnDoesNothingUnlessEnabled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, _ := newEarlyRig(t)
		r.cfg.EarlyEndOfTurn = false
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.hush(200 * time.Millisecond)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("%d model requests on an early end of turn with the setting off", n)
		}
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1350*time.Millisecond)
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		if len(r.earlyTurns()) != 0 || r.callerTurns()[0].Early {
			t.Fatal("an early turn was reported with the setting off")
		}
		r.line.Close()
		r.end()
	})
}

func TestPartialWordsInterruptWhileTheCallerIsStillTalking(t *testing.T) {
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
		r.line.Ack(r.line.Queued()[0])
		asked := r.stt.calls.Load()

		// The caller starts talking over the agent and keeps going.
		began := r.clock.Now()
		r.say(lvlTuesday, 200*time.Millisecond)
		now := r.clock.Now().Sub(r.start)
		r.ev(stt.StreamStartOfTurn, 1, "mm-hmm", now-150*time.Millisecond, now)
		r.say(lvlTuesday, 300*time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamPartial, 1, "mm-hmm", now-450*time.Millisecond, now) // a backchannel so far: the agent talks on
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("a backchannel cleared the line %d times", n)
		}
		r.say(lvlTuesday, 200*time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamPartial, 1, "mm-hmm no wait it is", now-650*time.Millisecond, now)
		// Cut at once, mid-speech: no silence was needed and no batch check.
		if n := len(r.line.Clears()); n != 1 {
			t.Fatalf("%d clears after words that interrupt", n)
		}
		if d := r.clock.Now().Sub(began); d > 750*time.Millisecond {
			t.Fatalf("the interruption took %s", d)
		}
		if n := r.stt.calls.Load() - asked; n != 0 {
			t.Fatalf("the batch recognizer was asked %d times about the interruption", n)
		}
		var bi *session.BargedIn
		for _, e := range r.list() {
			if b, ok := e.(session.BargedIn); ok {
				bi = &b
			}
		}
		if bi == nil || bi.Text != "mm-hmm no wait it is" {
			t.Fatalf("barge-in %+v", bi)
		}
		r.say(lvlTuesday, 300*time.Millisecond)
		r.hush(200 * time.Millisecond)
		now = r.clock.Now().Sub(r.start)
		r.ev(stt.StreamEndOfTurn, 1, "mm-hmm no wait it is for Tuesday", now-1150*time.Millisecond, now)
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		if got := r.userTexts()[1]; got != "mm-hmm no wait it is for Tuesday" {
			t.Fatalf("second turn %q", got)
		}
		r.line.Close()
		r.end()
	})
}

// screenSTT stands for an application's wrapper that decides what may
// interrupt: while drop is set it hears nothing in what it is given.
type screenSTT struct {
	base stt.Transcriber
	drop *atomic.Bool
}

func (s screenSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	tr, err := s.base.Transcribe(ctx, pcm, lang)
	if err != nil || s.drop.Load() {
		return stt.Transcript{}, err
	}
	return tr, nil
}

// With HoldPartialWords the recognizer's partial words do not interrupt.
// Speech over the agent is checked through Config.STT, while it goes on and
// when it ends, as without a streaming recognizer, so an application's
// screen there still decides: what it drops interrupts nothing, and what it
// passes interrupts by the words STT gave.
func TestHeldPartialWordsLeaveTheInterruptionToSTT(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, true, true, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("One. Two. Three.")
			}
			return text("Okay, Tuesday it is.")
		})
		var background atomic.Bool
		r.cfg.STT = screenSTT{base: r.cfg.STT, drop: &background}
		r.cfg.BargeIn.HoldPartialWords = func() bool { return true }
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "I need to change my appointment", 100*time.Millisecond, 1200*time.Millisecond)
		r.waitFor("three sentences queued", func() bool { return len(r.line.Queued()) == 3 })
		r.line.Ack(r.line.Queued()[0])

		// over has a voice talk over the agent. The recognizer reports words
		// that would interrupt while it is still talking, and then its end.
		over := func(turn int) {
			r.say(lvlTuesday, 200*time.Millisecond)
			now := r.clock.Now().Sub(r.start)
			r.ev(stt.StreamStartOfTurn, turn, "stop", now-150*time.Millisecond, now)
			r.say(lvlTuesday, 300*time.Millisecond)
			now = r.clock.Now().Sub(r.start)
			r.ev(stt.StreamPartial, turn, "stop please stop", now-450*time.Millisecond, now)
			r.say(lvlTuesday, 200*time.Millisecond)
			now = r.clock.Now().Sub(r.start)
			r.ev(stt.StreamPartial, turn, "stop please stop talking", now-650*time.Millisecond, now)
			r.hush(200 * time.Millisecond)
			now = r.clock.Now().Sub(r.start)
			r.ev(stt.StreamEndOfTurn, turn, "stop please stop talking now", now-850*time.Millisecond, now)
			synctest.Wait()
		}

		// The screen hears background speech in it: the agent talks on,
		// whatever the partial words were.
		background.Store(true)
		asked := r.stt.calls.Load()
		over(1)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("speech the screen dropped cleared the line %d times", n)
		}
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls: the dropped speech was answered", n)
		}
		if r.stt.calls.Load() == asked {
			t.Fatal("the speech was not checked through STT while partial words were held")
		}

		// The screen passes the caller: the agent is cut, by the words STT
		// gave for the audio and not by the recognizer's partial words.
		background.Store(false)
		over(2)
		r.waitFor("the interruption", func() bool { return len(r.line.Clears()) == 1 })
		var bi *session.BargedIn
		for _, e := range r.list() {
			if b, ok := e.(session.BargedIn); ok {
				bi = &b
			}
		}
		if bi == nil || bi.Text != "no wait it is for Tuesday" {
			t.Fatalf("barge-in %+v", bi)
		}
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		r.line.Close()
		r.end()
	})
}

func TestInterruptionsFallBackToBatchChecksWhileTheRecognizerIsDown(t *testing.T) {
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
		r.line.Ack(r.line.Queued()[0])
		r.down(errors.New("socket dropped"))
		r.say(lvlTuesday, 600*time.Millisecond)
		// Today's rule: the growing clip is transcribed after MinVoice.
		r.waitFor("clear", func() bool { return len(r.line.Clears()) == 1 })
		if r.stt.calls.Load() == 0 {
			t.Fatal("the batch recognizer was not asked")
		}
		r.line.Close()
		r.end()
	})
}

// Without stt.Streamed in the chain the stream only decides when the turn
// ends: a confirmed early turn then has the batch recognizer transcribe the
// caller's whole turn, not the clip cut at the early end, and the answer
// asked for early (to other words) is not used.
func TestConfirmedEarlyTurnWithoutStreamedTranscribesTheWholeTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, probe := newEarlyRigWith(t, false)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		r.hush(400 * time.Millisecond)
		if book.count() != 0 || len(r.callerTurns()) != 0 || probe.sttIn.Load() != 0 {
			t.Fatalf("%d bookings, %d caller turns, recognizer asked %d times before the final end of turn",
				book.count(), len(r.callerTurns()), probe.sttIn.Load())
		}
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1550*time.Millisecond)
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		r.hush(time.Second)
		if book.count() != 1 || book.calls[0] != `{"for":"`+phrases[lvlChange]+`"}` {
			t.Fatalf("bookings %q", book.calls)
		}
		// The clip is the whole turn up to the final end of turn (1.55 s, to
		// within a frame), not the 1.15 s there were at the early end.
		probe.mu.Lock()
		clips := append([]int(nil), probe.clips...)
		probe.mu.Unlock()
		if len(clips) != 1 || clips[0] < 16000*150/100 {
			t.Fatalf("clips of %v samples", clips)
		}
		// Three provider requests: the early one (given up: other words),
		// the turn's own, and the one after the tool.
		if n := len(r.model.requests()); n != 3 {
			t.Fatalf("%d model requests", n)
		}
		if early := r.earlyTurns(); len(early) != 1 || !early[0].Used {
			t.Fatalf("early turns %+v", early)
		}
		for _, tt := range r.turnTimings() {
			if tt.Timing.EarlyLead != 0 {
				t.Fatalf("an answer asked for other words was used: %+v", tt)
			}
		}
		r.line.Close()
		r.end()
	})
}

func TestEarlyEndOfTurnNeedsARecognizerAndAnEarlyModel(t *testing.T) {
	r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
	r.cfg.EarlyEndOfTurn = true
	if _, err := session.New(r.cfg); err == nil || !strings.Contains(err.Error(), "EarlyEndOfTurn") {
		t.Fatalf("err %v", err)
	}
	r.cfg.Streaming, r.cfg.EarlyModel = &scriptStreamer{}, r.model
	if _, err := session.New(r.cfg); err != nil {
		t.Fatal(err)
	}
}

// A line the agent says between the early end of turn and the final one
// makes the early turn stale: it was written without that line.
func TestEarlyTurnIsDroppedWhenTheAgentSpokeMeanwhile(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, _ := newEarlyRig(t)
		cl := r.startCall()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		done := r.sayAsync(cl, "Your clinician is running late.", session.SayOptions{})
		synctest.Wait()
		r.hush(100 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1350*time.Millisecond)
		r.hush(3 * time.Second)
		<-done
		early := r.earlyTurns()
		if len(early) != 1 || early[0].Used || early[0].Reason != "busy" {
			t.Fatalf("early turns %+v", early)
		}
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		if book.count() != 1 {
			t.Fatalf("%d bookings", book.count())
		}
		r.line.Close()
		r.end()
	})
}

// A turn that Config.EndOfTurnCheck ended is answered once: the
// recognizer's own end of turn for the same words, arriving late, starts
// no second turn and books nothing a second time.
func TestATurnEndedByTheCheckIsNotAnsweredAgainByTheRecognizer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newStreamRig(t, false, true, booker)
		book := &bookingTools{}
		r.cfg.Tools, r.cfg.ToolSpecs = book, bookSpec
		r.cfg.EndOfTurnCheck = func(context.Context, session.TurnCheck) session.TurnDecision {
			return session.TurnEndNow
		}
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(300 * time.Millisecond) // the check is asked at the pause; no recognizer turn is open yet
		r.waitFor("the booking", func() bool { return book.count() == 1 })
		r.ev(stt.StreamStartOfTurn, 0, "I need", 100*time.Millisecond, 900*time.Millisecond)
		r.hush(200 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, phrases[lvlChange], 100*time.Millisecond, 1100*time.Millisecond)
		r.hush(4 * time.Second)
		// One turn: the caller's words, then the booking's result.
		if book.count() != 1 || len(r.callerTurns()) != 1 || len(r.model.requests()) != 2 {
			t.Fatalf("%d bookings, %d caller turns, model asked about %q for one thing said",
				book.count(), len(r.callerTurns()), r.userTexts())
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

// Putting the call on hold withdraws a turn begun early: the answer asked
// for before the hold is not the one given after it. The final end of turn
// after the hold starts an ordinary turn.
func TestHoldWithdrawsATurnBegunEarly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, probe := newEarlyRig(t)
		cl := r.startCall()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		if err := cl.Hold(context.Background()); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if early := r.earlyTurns(); len(early) != 1 || early[0].Used || early[0].Reason != "held" {
			t.Fatalf("early turns after the hold %+v", early)
		}
		if book.count() != 0 || probe.sttIn.Load() != 0 || probe.modelIn.Load() != 0 {
			t.Fatalf("the withdrawn turn reached the application: %d bookings, recognizer %d, model %d",
				book.count(), probe.sttIn.Load(), probe.modelIn.Load())
		}
		if err := cl.Resume(context.Background()); err != nil {
			t.Fatal(err)
		}
		r.hush(100 * time.Millisecond)
		r.ev(stt.StreamEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1350*time.Millisecond)
		r.hush(2 * time.Second)
		if early := r.earlyTurns(); len(early) != 1 {
			t.Fatalf("early turns %+v", early)
		}
		if book.count() != 1 || len(r.callerTurns()) != 1 || r.callerTurns()[0].Early {
			t.Fatalf("%d bookings, caller turns %+v", book.count(), r.callerTurns())
		}
		r.line.Close()
		r.end()
	})
}

// A call that ends while a turn begun early is waiting reports it withdrawn.
func TestACallThatEndsWithdrawsATurnBegunEarly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r, book, _ := newEarlyRig(t)
		r.run()
		synctest.Wait()
		r.up()
		r.say(lvlChange, time.Second)
		r.ev(stt.StreamStartOfTurn, 0, "book me", 100*time.Millisecond, 400*time.Millisecond)
		r.hush(150 * time.Millisecond)
		r.ev(stt.StreamEarlyEndOfTurn, 0, "book me in for Tuesday", 100*time.Millisecond, 1150*time.Millisecond)
		synctest.Wait()
		r.line.Close()
		r.end()
		if early := r.earlyTurns(); len(early) != 1 || early[0].Used || early[0].Reason != "ended" {
			t.Fatalf("early turns %+v", early)
		}
		if book.count() != 0 {
			t.Fatalf("%d bookings", book.count())
		}
	})
}
