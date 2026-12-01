package turn_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session/testline"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
)

type sttText string

func (s sttText) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	return stt.Transcript{Text: string(s)}, nil
}

// script answers each model call with the next list of events. A nil list
// sends nothing and closes; block keeps the stream open until ctx ends.
type script struct {
	mu     sync.Mutex
	rounds [][]llm.Event
	block  map[int]bool
	errAt  map[int]error
	reqs   []llm.Request
}

func (s *script) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	s.mu.Lock()
	i := len(s.reqs)
	req.Messages = append([]llm.Message(nil), req.Messages...)
	s.reqs = append(s.reqs, req)
	var evs []llm.Event
	if i < len(s.rounds) {
		evs = s.rounds[i]
	}
	block, err := s.block[i], s.errAt[i]
	s.mu.Unlock()
	if err != nil {
		return nil, err
	}
	ch := make(chan llm.Event, len(evs))
	for _, e := range evs {
		ch <- e
	}
	if !block {
		close(ch)
		return ch, nil
	}
	go func() {
		<-ctx.Done()
		close(ch)
	}()
	return ch, nil
}

func (s *script) requests() []llm.Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]llm.Request(nil), s.reqs...)
}

// voice makes 500 ms of audio per sentence and fails on texts in fail.
type voice struct {
	mu   sync.Mutex
	said []string
	fail map[string]bool
}

func (v *voice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	v.mu.Lock()
	v.said = append(v.said, text)
	bad := v.fail[text]
	v.mu.Unlock()
	if bad {
		return nil, errors.New("voice down")
	}
	ch := make(chan tts.Chunk, 1)
	ch <- tts.Chunk{PCM: make([]int16, tts.SampleRate/2)}
	close(ch)
	return ch, nil
}

func (v *voice) spoke() []string {
	v.mu.Lock()
	defer v.mu.Unlock()
	return append([]string(nil), v.said...)
}

// sentences collects OnSentence reports.
type sentences struct {
	mu  sync.Mutex
	all []turn.Sentence
}

func (s *sentences) add(x turn.Sentence) {
	s.mu.Lock()
	s.all = append(s.all, x)
	s.mu.Unlock()
}

func (s *sentences) list() []turn.Sentence {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]turn.Sentence(nil), s.all...)
}

func (s *sentences) has(text string) bool {
	for _, x := range s.list() {
		if x.Text == text {
			return true
		}
	}
	return false
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for i := 0; i < 4000; i++ {
		if cond() {
			return
		}
		time.Sleep(500 * time.Microsecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func call(id, name string) llm.ToolCall {
	return llm.ToolCall{ID: id, Type: "function", Function: llm.FunctionCall{Name: name, Arguments: "{}"}}
}

// slowTool answers after a delay on the test clock.
func slowTool(clock *testline.Clock, after map[string]time.Duration, called chan<- string) tools.Tools {
	return tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
		done := make(chan struct{})
		clock.AfterFunc(after[c.Function.Name], func() { close(done) })
		if called != nil {
			called <- c.Function.Name
		}
		select {
		case <-done:
			return `{"ok":true}`, nil
		case <-ctx.Done():
			return "", context.Cause(ctx)
		}
	})
}

type harness struct {
	clock *testline.Clock
	voice *voice
	model *script
	sent  *sentences
	deps  turn.Deps
	start time.Time
}

func newHarness(rounds [][]llm.Event, tl tools.Tools) *harness {
	h := &harness{clock: testline.NewClock(time.Time{}), voice: &voice{}, model: &script{rounds: rounds}, sent: &sentences{}}
	h.start = h.clock.Now()
	h.deps = turn.Deps{STT: sttText("is my order ready"), Model: h.model, Voice: h.voice, Tools: tl,
		Clock: h.clock, OnSentence: h.sent.add,
		Play: func(context.Context, []int16, string) error { return nil }}
	return h
}

func (h *harness) at(text string) time.Duration {
	for _, s := range h.sent.list() {
		if s.Text == text {
			return s.Sent.Sub(h.start)
		}
	}
	return -1
}

func (h *harness) run(in turn.Input) chan turn.Result {
	out := make(chan turn.Result, 1)
	go func() {
		in.EndOfTurn = h.start
		res, _ := turn.Run(context.Background(), h.deps, in)
		out <- res
	}()
	return out
}

func toolRounds(name string) [][]llm.Event {
	return [][]llm.Event{
		{{ToolStart: name}, {ToolCalls: []llm.ToolCall{call("c1", name)}}},
		{{Text: "Your order is ready."}},
	}
}

func TestTemperatureAndMaxTokensComeFromInput(t *testing.T) {
	h := newHarness([][]llm.Event{{{Text: "Hi."}}, {{Text: "Hi."}}}, nil)
	temp := 0.7
	<-h.run(turn.Input{Temperature: &temp, MaxTokens: 99})
	<-h.run(turn.Input{})
	r := h.model.requests()
	if r[0].Temperature == nil || *r[0].Temperature != 0.7 || r[0].MaxTokens != 99 {
		t.Fatalf("set: %+v", r[0])
	}
	if r[1].Temperature != nil || r[1].MaxTokens != 0 {
		t.Fatalf("unset: temperature %v max tokens %d", r[1].Temperature, r[1].MaxTokens)
	}
}

func TestDelayedLineAt8sForToolAnsweringAt9s(t *testing.T) {
	called := make(chan string, 1)
	h := newHarness(toolRounds("order_status"), slowTool(nil, nil, nil))
	h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 9 * time.Second}, called)
	done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"order_status": {
		Delayed: []turn.DelayedLine{{After: 8 * time.Second, Text: "Still looking."}},
		Failed:  "Sorry, I couldn't check that.",
	}}})
	<-called
	waitFor(t, "tool timers", func() bool { return h.clock.Pending() >= 3 })
	h.clock.Advance(8 * time.Second)
	waitFor(t, "delayed line", func() bool { return h.sent.has("Still looking.") })
	h.clock.Advance(time.Second)
	res := <-done
	if at := h.at("Still looking."); at != 8*time.Second {
		t.Fatalf("delayed line at %v", at)
	}
	if h.sent.has("Sorry, I couldn't check that.") || !h.sent.has("Your order is ready.") {
		t.Fatalf("spoke %q", h.voice.spoke())
	}
	if len(res.ToolResults) != 1 || res.ToolResults[0].Took != 9*time.Second || res.ToolResults[0].Content != `{"ok":true}` {
		t.Fatalf("tool results %+v", res.ToolResults)
	}
}

func TestFailedLineOnTimeoutLeavesNoLongSilence(t *testing.T) {
	causes := make(chan error, 1)
	tl := tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
		<-ctx.Done()
		causes <- context.Cause(ctx)
		return "", ctx.Err()
	})
	h := newHarness(toolRounds("order_status"), tl)
	done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"order_status": {
		Start:   "Let me check.",
		Delayed: []turn.DelayedLine{{After: 8 * time.Second, Text: "Still checking."}},
		Failed:  "Sorry, the system is slow right now.",
		Timeout: 15 * time.Second,
	}}})
	waitFor(t, "tool timers", func() bool { return h.clock.Pending() >= 2 })
	h.clock.Advance(8 * time.Second)
	waitFor(t, "delayed line", func() bool { return h.sent.has("Still checking.") })
	h.clock.Advance(7 * time.Second)
	res := <-done
	if cause := <-causes; !errors.Is(cause, turn.ErrToolTimeout) {
		t.Fatalf("tool context cause %v", cause)
	}
	if !strings.Contains(res.ToolResults[0].Content, "timed out") || !res.ToolResults[0].TimedOut {
		t.Fatalf("result %+v", res.ToolResults[0])
	}
	want := []string{"Let me check.", "Still checking.", "Sorry, the system is slow right now.", "Your order is ready."}
	var end time.Duration
	for i, text := range want {
		at := h.at(text)
		if at < 0 {
			t.Fatalf("%q not spoken; spoke %q", text, h.voice.spoke())
		}
		if i > 0 && at-end > 10*time.Second {
			t.Fatalf("%v of agent silence before %q", at-end, text)
		}
		end = at + 500*time.Millisecond
	}
	if h.at("Sorry, the system is slow right now.") != 15*time.Second {
		t.Fatalf("failed line at %v", h.at("Sorry, the system is slow right now."))
	}
}

func TestFallbackForEachNoAudioCause(t *testing.T) {
	calls := []llm.Event{{ToolCalls: []llm.ToolCall{call("c1", "lookup")}}}
	answer := []llm.Event{{Text: "Here is what I found."}}
	cases := []struct {
		name   string
		rounds [][]llm.Event
		errAt  map[int]error
		fail   map[string]bool
		max    int
		cause  turn.FallbackCause
		models int
	}{
		{name: "empty reply", rounds: [][]llm.Event{nil, answer}, cause: turn.FallbackEmpty, models: 2},
		{name: "tool-only last round", rounds: [][]llm.Event{calls, nil, answer}, cause: turn.FallbackToolOnly, models: 3},
		{name: "max tool rounds", rounds: [][]llm.Event{calls, calls, answer}, max: 2, cause: turn.FallbackMaxRounds, models: 3},
		{name: "voice error", rounds: [][]llm.Event{{{Text: "Broken words."}}, answer}, fail: map[string]bool{"Broken words.": true}, cause: turn.FallbackVoiceError, models: 2},
		{name: "model error", rounds: [][]llm.Event{nil, answer}, errAt: map[int]error{0: errors.New("model down")}, cause: turn.FallbackModelError, models: 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := newHarness(c.rounds, tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }))
			h.model.errAt = c.errAt
			h.voice.fail = c.fail
			res := <-h.run(turn.Input{Fallback: "Sorry, one moment.", MaxToolRounds: c.max,
				Tools: []llm.Tool{{Type: "function", Function: llm.ToolFunction{Name: "lookup"}}}})
			if res.Fallback != c.cause {
				t.Fatalf("cause %q, want %q", res.Fallback, c.cause)
			}
			reqs := h.model.requests()
			if len(reqs) != c.models {
				t.Fatalf("%d model calls, want %d", len(reqs), c.models)
			}
			if last := reqs[len(reqs)-1]; last.Tools != nil {
				t.Fatal("the retry offered tools")
			}
			spoke := h.voice.spoke()
			if !h.sent.has("Sorry, one moment.") || spoke[len(spoke)-1] != "Here is what I found." {
				t.Fatalf("spoke %q", spoke)
			}
			for _, m := range reqs[len(reqs)-1].Messages {
				if strings.Contains(m.Content, "Sorry, one moment.") || strings.Contains(m.Content, "Broken words.") {
					t.Fatalf("retry saw %q", m.Content)
				}
			}
		})
	}
}

func TestFillerOncePerRoundAndNeverInHistory(t *testing.T) {
	rounds := [][]llm.Event{
		{{ToolStart: "a"}, {ToolStart: "b"}, {ToolCalls: []llm.ToolCall{call("c1", "a"), call("c2", "b")}}},
		{{ToolStart: "c"}, {ToolCalls: []llm.ToolCall{call("c3", "c")}}},
		{{Text: "All done."}},
	}
	h := newHarness(rounds, tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }))
	res := <-h.run(turn.Input{Filler: "One second."})
	n := 0
	for _, s := range res.Sentences {
		if s.Kind == turn.KindFiller {
			n++
			if s.Message != -1 {
				t.Fatalf("filler tied to message %d", s.Message)
			}
		}
	}
	if n != 2 {
		t.Fatalf("%d fillers for 2 rounds; spoke %q", n, h.voice.spoke())
	}
	for _, r := range h.model.requests() {
		for _, m := range r.Messages {
			if strings.Contains(m.Content, "One second.") {
				t.Fatalf("filler in model history: %+v", m)
			}
		}
	}
	for _, m := range res.Messages {
		if strings.Contains(m.Content, "One second.") {
			t.Fatal("filler in the turn's messages")
		}
	}
}

func waitFillerKinds(h *harness) []turn.Sentence {
	var out []turn.Sentence
	for _, s := range h.sent.list() {
		if s.Kind == turn.KindWaitFiller {
			out = append(out, s)
		}
	}
	return out
}

func TestWaitFillersAt2500msAnd6500msForToolAnsweringAt9s(t *testing.T) {
	called := make(chan string, 1)
	h := newHarness(toolRounds("order_status"), nil)
	h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 9 * time.Second}, called)
	cfg := fillers.Config{Lines: []string{"One moment while I pull that up.", "Okay, still checking on that for you."},
		First: fillers.Duration(2500 * time.Millisecond), Every: fillers.Duration(4 * time.Second), Max: 3}
	h.deps.WaitFillers = fillers.NewPicker(cfg, nil)
	done := h.run(turn.Input{})
	<-called
	waitFor(t, "timers", func() bool { return h.clock.Pending() == 3 }) // timeout, tool, filler
	h.clock.Advance(2500 * time.Millisecond)
	waitFor(t, "first filler", func() bool { return len(waitFillerKinds(h)) == 1 && h.clock.Pending() == 3 })
	h.clock.Advance(4 * time.Second)
	waitFor(t, "second filler", func() bool { return len(waitFillerKinds(h)) == 2 && h.clock.Pending() == 3 })
	h.clock.Advance(2500 * time.Millisecond)
	res := <-done
	got := waitFillerKinds(h)
	if len(got) != 2 || got[0].Sent.Sub(h.start) != 2500*time.Millisecond || got[1].Sent.Sub(h.start) != 6500*time.Millisecond {
		for _, s := range got {
			t.Logf("filler %q at %v", s.Text, s.Sent.Sub(h.start))
		}
		t.Fatalf("%d fillers", len(got))
	}
	if got[0].Text == got[1].Text {
		t.Fatalf("same filler twice in a row: %q", got[0].Text)
	}
	for _, r := range h.model.requests() {
		for _, m := range r.Messages {
			for _, l := range cfg.Lines {
				if strings.Contains(m.Content, l) {
					t.Fatal("wait filler in model history")
				}
			}
		}
	}
	if strings.Contains(res.Reply, "One moment") {
		t.Fatalf("reply %q", res.Reply)
	}
}

func TestWaitFillerPerToolOverride(t *testing.T) {
	cfg := fillers.Config{Lines: []string{"One moment."}, PerTool: map[string]fillers.Tool{
		"slow":  {Lines: []string{"Bear with me."}, First: fillers.Duration(time.Second), Max: 1},
		"quick": {Off: true},
	}}
	for _, name := range []string{"slow", "quick"} {
		called := make(chan string, 1)
		h := newHarness(toolRounds(name), nil)
		h.deps.Tools = slowTool(h.clock, map[string]time.Duration{name: 5 * time.Second}, called)
		h.deps.WaitFillers = fillers.NewPicker(cfg, nil)
		done := h.run(turn.Input{})
		<-called
		for i := 0; i < 50; i++ {
			h.clock.Advance(100 * time.Millisecond)
			time.Sleep(200 * time.Microsecond)
		}
		waitFor(t, "turn end", func() bool { return len(done) == 1 })
		got := waitFillerKinds(h)
		switch name {
		case "slow":
			if len(got) != 1 || got[0].Text != "Bear with me." || got[0].Sent.Sub(h.start) < time.Second {
				t.Fatalf("slow tool fillers %+v", got)
			}
		case "quick":
			if len(got) != 0 {
				t.Fatalf("filler for a tool with fillers off: %+v", got)
			}
		}
	}
}

func TestNoWaitFillerWhileDelayedLinePlays(t *testing.T) {
	called := make(chan string, 1)
	h := newHarness(toolRounds("order_status"), nil)
	h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 6 * time.Second}, called)
	h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: []string{"One moment.", "Still with you."},
		First: fillers.Duration(2200 * time.Millisecond), Max: 1}, nil)
	done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"order_status": {
		Delayed: []turn.DelayedLine{{After: 2 * time.Second, Text: "This is taking a moment."}},
	}}})
	<-called
	waitFor(t, "timers", func() bool { return h.clock.Pending() == 4 })
	h.clock.Advance(2 * time.Second)
	waitFor(t, "delayed line", func() bool { return h.sent.has("This is taking a moment.") })
	for i := 0; i < 40; i++ {
		h.clock.Advance(100 * time.Millisecond)
		time.Sleep(200 * time.Microsecond)
	}
	<-done
	got := waitFillerKinds(h)
	if len(got) != 1 {
		t.Fatalf("%d fillers", len(got))
	}
	delayedEnd := h.at("This is taking a moment.") + 500*time.Millisecond
	if at := got[0].Sent.Sub(h.start); at < delayedEnd {
		t.Fatalf("filler at %v overlaps the delayed line ending at %v", at, delayedEnd)
	}
}

func TestWaitFillersNeverRepeatBackToBack(t *testing.T) {
	called := make(chan string, 1)
	h := newHarness(toolRounds("order_status"), nil)
	h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 20 * time.Second}, called)
	h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: []string{"A moment.", "Still checking."},
		First: fillers.Duration(time.Second), Every: fillers.Duration(time.Second), Max: 10}, nil)
	done := h.run(turn.Input{})
	<-called
	for len(done) == 0 {
		h.clock.Advance(100 * time.Millisecond)
		time.Sleep(200 * time.Microsecond)
	}
	got := waitFillerKinds(h)
	if len(got) < 5 {
		t.Fatalf("only %d fillers", len(got))
	}
	for i := 1; i < len(got); i++ {
		if got[i].Text == got[i-1].Text {
			t.Fatalf("filler %d repeats %q", i, got[i].Text)
		}
	}
}

func TestToolSurvivesCancelAndResultIsKept(t *testing.T) {
	release := make(chan struct{})
	called := make(chan struct{})
	var toolCtxErr error
	tl := tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
		close(called)
		<-release
		toolCtxErr = ctx.Err()
		return `{"booked":true}`, nil
	})
	h := newHarness(toolRounds("book"), tl)
	var reported []turn.ToolResult
	var mu sync.Mutex
	h.deps.OnToolResult = func(r turn.ToolResult) { mu.Lock(); reported = append(reported, r); mu.Unlock() }
	ctx, cancel := context.WithCancel(context.Background())
	out := make(chan turn.Result, 1)
	go func() {
		res, _ := turn.Run(ctx, h.deps, turn.Input{EndOfTurn: h.start})
		out <- res
	}()
	<-called
	cancel()
	time.Sleep(2 * time.Millisecond)
	if len(out) != 0 {
		t.Fatal("the turn returned before its tool answered")
	}
	close(release)
	res := <-out
	if toolCtxErr != nil {
		t.Fatalf("tool context ended: %v", toolCtxErr)
	}
	if !res.Cancelled || len(reported) != 1 || reported[0].CallID != "c1" {
		t.Fatalf("cancelled %v reported %+v", res.Cancelled, reported)
	}
	last := res.Messages[len(res.Messages)-1]
	if last.Role != "tool" || last.ToolCallID != "c1" || last.Content != `{"booked":true}` {
		t.Fatalf("messages %+v", res.Messages)
	}
	if len(h.model.requests()) != 1 {
		t.Fatal("the model was asked again after the cancel")
	}
}

func TestCancelReturnsSentencesWithMarks(t *testing.T) {
	h := newHarness([][]llm.Event{{{Text: "One. "}, {Text: "Two. "}, {Text: "Three. "}}}, nil)
	h.model.block = map[int]bool{0: true}
	ctx, cancel := context.WithCancel(context.Background())
	out := make(chan turn.Result, 1)
	go func() {
		res, _ := turn.Run(ctx, h.deps, turn.Input{EndOfTurn: h.start, ID: "t1"})
		out <- res
	}()
	waitFor(t, "three marks", func() bool { return len(h.sent.list()) == 3 })
	cancel()
	res := <-out
	if !res.Cancelled || len(res.Sentences) != 3 {
		t.Fatalf("cancelled %v sentences %+v", res.Cancelled, res.Sentences)
	}
	for i, s := range res.Sentences {
		if s.Mark != "t1."+string(rune('1'+i)) {
			t.Fatalf("sentence %d mark %q", i, s.Mark)
		}
	}
	heard := res.HeardMessages(func(m string) bool { return m == "t1.1" })
	if len(heard) != 2 || heard[1].Content != "One." {
		t.Fatalf("heard %+v", heard)
	}
}

func TestInterjectionsJoinTheNextRound(t *testing.T) {
	h := newHarness(toolRounds("lookup"), tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }))
	h.deps.Interjections = func(context.Context) []string { return []string{"also my address changed"} }
	<-h.run(turn.Input{})
	msgs := h.model.requests()[1].Messages
	n := len(msgs)
	if msgs[n-2].Role != "tool" || msgs[n-1].Role != "user" || msgs[n-1].Content != "also my address changed" {
		t.Fatalf("round two messages %+v", msgs)
	}
}

func TestWaitFillersStopWhenTheCallerSpeaks(t *testing.T) {
	called := make(chan string, 1)
	h := newHarness(toolRounds("order_status"), nil)
	h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 9 * time.Second}, called)
	h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: []string{"One moment.", "Still checking."}}, nil)
	h.deps.CallerSpeaking = func() bool { return true }
	done := h.run(turn.Input{})
	<-called
	waitFor(t, "timers", func() bool { return h.clock.Pending() == 3 })
	h.clock.Advance(9 * time.Second)
	<-done
	if got := waitFillerKinds(h); len(got) != 0 {
		t.Fatalf("filler while the caller spoke: %+v", got)
	}
}
