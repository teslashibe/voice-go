package session_test

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/deepgram"
	"github.com/teslashibe/voice-go/deepgram/dgtest"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/session/testline"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/vad"
)

// fluxCall is a real-time call whose streaming recognizer is the Flux
// client talking to the fake Deepgram.
type fluxCall struct {
	t      *testing.T
	srv    *dgtest.Server
	line   *testline.Line
	stt    *fakeSTT
	model  *fakeModel
	mu     sync.Mutex
	events []session.Event
	done   chan struct{}
}

func startFluxCall(t *testing.T, scripts ...[]dgtest.Step) *fluxCall {
	t.Helper()
	c := &fluxCall{t: t, srv: dgtest.New("call-test-key"), stt: &fakeSTT{}, done: make(chan struct{}),
		model: &fakeModel{reply: func(int, llm.Request) []llm.Event { return text("Sure.") }}}
	c.srv.Script(scripts...)
	c.line = testline.New(testline.Options{Rate: rate})
	s, err := session.New(session.Config{
		STT:       stt.Streamed{Base: c.stt},
		Streaming: &deepgram.Flux{APIKey: "call-test-key", BaseURL: c.srv.URL(), Backoff: 20 * time.Millisecond, KeyTerms: []string{"Okafor"}},
		Model:     c.model, Voice: &fakeVoice{},
		Detector:     func() (vad.Detector, error) { return detector{}, nil },
		SystemPrompt: "You answer the phone for a small office.", Language: "en",
		Observer: func(e session.Event) {
			c.mu.Lock()
			c.events = append(c.events, e)
			c.mu.Unlock()
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		defer close(c.done)
		_, _ = s.Run(context.Background(), c.line)
	}()
	t.Cleanup(func() {
		c.line.Close()
		select {
		case <-c.done:
		case <-time.After(5 * time.Second):
			t.Error("the call did not end")
		}
		c.srv.Close()
	})
	c.wait("the recognizer to come up", func() bool { return len(c.states()) > 0 })
	return c
}

func (c *fluxCall) wait(what string, cond func() bool) {
	c.t.Helper()
	for deadline := time.Now().Add(8 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if cond() {
			return
		}
	}
	c.t.Fatalf("timed out waiting for %s", what)
}

func (c *fluxCall) states() []session.StreamState {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []session.StreamState
	for _, e := range c.events {
		if s, ok := e.(session.StreamState); ok {
			out = append(out, s)
		}
	}
	return out
}

func (c *fluxCall) turns() []session.CallerTurn {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []session.CallerTurn
	for _, e := range c.events {
		if t, ok := e.(session.CallerTurn); ok {
			out = append(out, t)
		}
	}
	return out
}

func TestFluxEndsACallersTurnOverTheSocket(t *testing.T) {
	c := startFluxCall(t, []dgtest.Step{
		dgtest.Start(300*time.Millisecond, "I need"),
		dgtest.Update(700*time.Millisecond, "I need to see"),
		dgtest.End(1200*time.Millisecond, "I need to see Dr. Okafor"),
	})
	c.line.Feed(testline.Speech(rate, time.Second, lvlChange))
	began := time.Now()
	c.line.Feed(testline.Silence(rate, 400*time.Millisecond))
	c.wait("the caller's turn", func() bool { return len(c.turns()) == 1 })
	ct := c.turns()[0]
	if ct.Text != "I need to see Dr. Okafor" || ct.EndedBy != session.TurnEndedByStream || ct.Backup ||
		ct.Recognizer != "deepgram-flux-general-en" {
		t.Fatalf("caller turn %+v", ct)
	}
	// Flux ended the turn 200 ms into the silence; the silence rule needs 700.
	if waited := time.Since(began); waited > 650*time.Millisecond {
		t.Fatalf("the turn took %s of silence to end", waited)
	}
	if n := c.stt.calls.Load(); n != 0 {
		t.Fatalf("the batch recognizer was asked %d times", n)
	}
	conn := c.srv.Conns()[0]
	if conn.Query.Get("encoding") != "mulaw" || conn.Query.Get("sample_rate") != "8000" ||
		conn.Query.Get("mip_opt_out") != "true" || conn.Query.Get("keyterm") != "Okafor" {
		t.Fatalf("connection %v", conn.Query)
	}
	c.line.Close()
	<-c.done
	c.wait("a clean close", func() bool { k := c.srv.Conns()[0]; return k.Ended && k.CloseFrame && len(k.Texts) == 1 })
}

func TestFluxSocketDropMidTurnCostsNoWords(t *testing.T) {
	c := startFluxCall(t,
		[]dgtest.Step{dgtest.Start(300*time.Millisecond, "I need"), dgtest.Drop(600 * time.Millisecond)},
		[]dgtest.Step{dgtest.Start(100*time.Millisecond, "appointment"), dgtest.End(300*time.Millisecond, "appointment")},
	)
	c.line.Feed(testline.Speech(rate, 1200*time.Millisecond, lvlChange))
	c.line.Feed(testline.Silence(rate, time.Second))
	c.wait("the caller's turn", func() bool { return len(c.turns()) >= 1 })
	ct := c.turns()[0]
	// The reconnected socket heard only the tail and said so; the silence
	// rule ended the turn and the batch recognizer had all of its audio.
	if ct.Text != phrases[lvlChange] || ct.EndedBy != session.TurnEndedBySilence || !ct.Backup {
		t.Fatalf("caller turn %+v", ct)
	}
	c.wait("the socket to come back", func() bool {
		s := c.states()
		return len(s) >= 3 && s[0].Up && !s[1].Up && s[2].Up
	})
	c.line.Feed(testline.Silence(rate, 300*time.Millisecond))
	if n := len(c.turns()); n != 1 {
		t.Fatalf("%d caller turns: the tail was answered twice", n)
	}
}
