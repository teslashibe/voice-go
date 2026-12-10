package turn_test

import (
	"context"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session/testline"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/turn"
)

// timedEvent is an event a timedModel sends after its clock has moved on by
// after.
type timedEvent struct {
	after time.Duration
	ev    llm.Event
}

// timedModel sends each event at its own moment on the fake clock.
type timedModel struct {
	clock  *testline.Clock
	events []timedEvent
}

func (m timedModel) Stream(ctx context.Context, _ llm.Request) (<-chan llm.Event, error) {
	ch := make(chan llm.Event)
	go func() {
		defer close(ch)
		send := func(ev llm.Event) bool {
			select {
			case ch <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}
		for _, e := range m.events {
			m.clock.Advance(e.after)
			// The empty event is taken only once the turn has dealt with the
			// one before it, so the clock never moves on under that one.
			if !send(e.ev) || !send(llm.Event{}) {
				return
			}
		}
	}()
	return ch, nil
}

// A holding line that a wrapping Model has the turn say while the model is
// slow is not the model's first token: the call record's first-token time is
// when the model itself first answered.
func TestFirstTokenIgnoresEventsTheModelDidNotSend(t *testing.T) {
	const holding = "One moment please."
	cases := []struct {
		name       string
		events     []timedEvent
		firstToken time.Duration
		spoke      []string
	}{
		{"a holding line, then the model's words", []timedEvent{
			{3 * time.Second, llm.Event{ToolStart: "hold", Injected: true}},
			{2 * time.Second, llm.Event{Text: "Your order is ready. "}},
		}, 5 * time.Second, []string{holding, "Your order is ready."}},
		{"a holding line, then the model's tool call", []timedEvent{
			{3 * time.Second, llm.Event{ToolStart: "hold", Injected: true}},
			{1 * time.Second, llm.Event{ToolCalls: []llm.ToolCall{call("c1", "lookup")}}},
		}, 4 * time.Second, []string{holding}},
		{"a tool the model itself names still counts", []timedEvent{
			{3 * time.Second, llm.Event{ToolStart: "hold"}},
			{2 * time.Second, llm.Event{Text: "Your order is ready. "}},
		}, 3 * time.Second, []string{holding, "Your order is ready."}},
		{"only a fixed line the wrapper sent as text", []timedEvent{
			{8 * time.Second, llm.Event{Text: "Sorry, could you say that again? ", Injected: true}},
		}, 0, []string{"Sorry, could you say that again?"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(nil, tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }))
			h.deps.Model = timedModel{clock: h.clock, events: c.events}
			res := <-h.run(turn.Input{MaxToolRounds: 1, ToolLines: map[string]turn.ToolLines{"hold": {Filler: holding}}})
			if res.Timing.FirstToken != c.firstToken {
				t.Fatalf("first token at %v, want %v", res.Timing.FirstToken, c.firstToken)
			}
			// The holding line is still said, when the wrapper asked for it.
			if got := h.voice.spoke(); len(got) < len(c.spoke) || got[0] != c.spoke[0] {
				t.Fatalf("spoke %q, want %q first", got, c.spoke)
			}
			if c.events[0].ev.ToolStart != "" && res.Timing.FirstSpoken != 3*time.Second {
				t.Fatalf("the holding line was handed to the voice at %v, want 3s", res.Timing.FirstSpoken)
			}
		})
	}
}
