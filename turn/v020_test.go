package turn_test

import (
	"context"
	"errors"
	"sort"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
)

// timedVoice makes audio of a set length per text, 500 ms by default.
type timedVoice struct {
	dur map[string]time.Duration
}

func (v timedVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	d, ok := v.dur[text]
	if !ok {
		d = 500 * time.Millisecond
	}
	ch := make(chan tts.Chunk, 1)
	ch <- tts.Chunk{PCM: make([]int16, int(d*tts.SampleRate/time.Second))}
	close(ch)
	return ch, nil
}

// advance moves the harness clock forward in small steps, letting every
// goroutine in the bubble settle after each one.
func (h *harness) advance(d time.Duration) {
	const step = 50 * time.Millisecond
	for d > 0 {
		s := min(step, d)
		h.clock.Advance(s)
		synctest.Wait()
		d -= s
	}
}

// heard returns when each sentence starts playing on a line that plays
// audio back to back: no earlier than it was sent, and not before the one
// before it ends.
func heard(ss []turn.Sentence, start time.Time) map[string][]time.Duration {
	sorted := append([]turn.Sentence(nil), ss...)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].Sent.Before(sorted[j].Sent) })
	out := map[string][]time.Duration{}
	var end time.Time
	for _, s := range sorted {
		at := s.Sent
		if end.After(at) {
			at = end
		}
		end = at.Add(s.Audio)
		out[s.Text] = append(out[s.Text], at.Sub(start))
	}
	return out
}

// maxGap is the longest stretch with no agent audio between from and to.
func maxGap(ss []turn.Sentence, start time.Time, from, to time.Duration) time.Duration {
	type span struct{ a, b time.Duration }
	var spans []span
	for text, ats := range heard(ss, start) {
		for _, at := range ats {
			for _, s := range ss {
				if s.Text == text {
					spans = append(spans, span{at, at + s.Audio})
					break
				}
			}
		}
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].a < spans[j].a })
	gap, end := time.Duration(0), from
	for _, s := range spans {
		if s.a > end {
			gap = max(gap, s.a-end)
		}
		end = max(end, s.b)
	}
	return max(gap, to-end)
}

func TestCompleteLineWhenToolAnswersNotWhenItFails(t *testing.T) {
	for _, fail := range []bool{false, true} {
		h := newHarness(toolRounds("lookup"), tools.Func(func(context.Context, llm.ToolCall) (string, error) {
			if fail {
				return "", errors.New("down")
			}
			return "{}", nil
		}))
		<-h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"lookup": {
			Start: "Let me look.", Complete: "Okay, I have it.", Failed: "Sorry, that didn't work.",
		}}})
		if got := h.sent.has("Okay, I have it."); got == fail {
			t.Fatalf("fail=%v: complete line said %v; spoke %q", fail, got, h.voice.spoke())
		}
		if got := h.sent.has("Sorry, that didn't work."); got != fail {
			t.Fatalf("fail=%v: failed line said %v", fail, got)
		}
	}
}

func TestPerToolFillerOverridesTheDefault(t *testing.T) {
	rounds := [][]llm.Event{
		{{ToolStart: "schedule"}, {ToolCalls: []llm.ToolCall{call("c1", "schedule")}}},
		{{ToolStart: "lookup"}, {ToolCalls: []llm.ToolCall{call("c2", "lookup")}}},
		{{ToolStart: "knowledge"}, {ToolCalls: []llm.ToolCall{call("c3", "knowledge")}}},
		{{Text: "Done."}},
	}
	h := newHarness(rounds, tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }))
	res := <-h.run(turn.Input{Filler: "One second.", MaxToolRounds: 5, ToolLines: map[string]turn.ToolLines{
		"schedule":  {Filler: "Checking the schedule."},
		"knowledge": {Start: "Let me check our notes."},
	}})
	var got []string
	for _, s := range res.Sentences {
		if s.Kind == turn.KindFiller {
			got = append(got, s.Tool+":"+s.Text)
		}
	}
	if strings.Join(got, "|") != "schedule:Checking the schedule.|lookup:One second." {
		t.Fatalf("fillers %q", got)
	}
}

func TestBatchCallerGetsTheWholeRoundWithTheConversation(t *testing.T) {
	var mu sync.Mutex
	var batches []tools.Batch
	bt := tools.BatchFunc(func(_ context.Context, b tools.Batch) ([]tools.Result, error) {
		mu.Lock()
		batches = append(batches, b)
		mu.Unlock()
		return []tools.Result{{Content: `{"a":1}`}, {Err: errors.New("no record")}}, nil
	})
	rounds := [][]llm.Event{
		{{ToolCalls: []llm.ToolCall{call("c1", "lookup"), call("c2", "lookup")}}},
		{{Text: "Found one of them."}},
	}
	h := newHarness(rounds, bt)
	res := <-h.run(turn.Input{System: "Be brief.", History: []llm.Message{{Role: "assistant", Content: "Hello."}}})
	if len(batches) != 1 || len(batches[0].Calls) != 2 {
		t.Fatalf("batches %+v", batches)
	}
	m := batches[0].Messages
	if len(m) != 4 || m[0].Content != "Be brief." || m[1].Content != "Hello." || m[2].Content != "is my order ready" ||
		m[3].Role != "assistant" || len(m[3].ToolCalls) != 2 {
		t.Fatalf("batch conversation %+v", m)
	}
	if len(res.ToolResults) != 2 {
		t.Fatalf("results %+v", res.ToolResults)
	}
	byID := map[string]turn.ToolResult{}
	for _, r := range res.ToolResults {
		byID[r.CallID] = r
	}
	if byID["c1"].Content != `{"a":1}` || byID["c1"].Err != nil || byID["c2"].Err == nil {
		t.Fatalf("results %+v", byID)
	}
	msgs := h.model.requests()[1].Messages
	n := len(msgs)
	if msgs[n-2].ToolCallID != "c1" || msgs[n-1].ToolCallID != "c2" {
		t.Fatalf("tool messages out of order: %+v", msgs[n-2:])
	}
}

func TestBatchCallsKeepTheirOwnTimeouts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		causes := make(chan error, 1)
		bt := tools.BatchFunc(func(ctx context.Context, b tools.Batch) ([]tools.Result, error) {
			<-ctx.Done()
			causes <- context.Cause(ctx)
			return nil, ctx.Err()
		})
		rounds := [][]llm.Event{{{ToolCalls: []llm.ToolCall{call("c1", "fast"), call("c2", "slow")}}}, {{Text: "Sorry."}}}
		h := newHarness(rounds, bt)
		done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{
			"fast": {Timeout: 2 * time.Second, Failed: "The first check failed."},
			"slow": {Timeout: 4 * time.Second},
		}})
		synctest.Wait()
		h.advance(2 * time.Second)
		if len(causes) != 0 {
			t.Fatal("the batch was cut at the first call's timeout")
		}
		if at := h.at("The first check failed."); at != 2*time.Second {
			t.Fatalf("failed line at %v", at)
		}
		h.advance(2 * time.Second)
		res := <-done
		if cause := <-causes; !errors.Is(cause, turn.ErrToolTimeout) {
			t.Fatalf("batch cause %v", cause)
		}
		for _, r := range res.ToolResults {
			if !r.TimedOut {
				t.Fatalf("result %+v", r)
			}
		}
		if res.ToolResults[0].Took != 2*time.Second || res.ToolResults[1].Took != 4*time.Second {
			t.Fatalf("took %v %v", res.ToolResults[0].Took, res.ToolResults[1].Took)
		}
	})
}

func TestWaitFillersStopOnceTheCallerSpokeBetweenFillers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newHarness(toolRounds("order_status"), nil)
		h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"order_status": 12 * time.Second}, nil)
		h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: []string{"One moment.", "Still checking."}}, nil)
		var mu sync.Mutex
		var last time.Time
		h.deps.LastCallerSpeech = func() time.Time { mu.Lock(); defer mu.Unlock(); return last }
		h.deps.CallerSpeaking = func() bool { return false }
		done := h.run(turn.Input{})
		synctest.Wait()
		h.advance(3 * time.Second)
		if n := len(waitFillerKinds(h)); n != 1 {
			t.Fatalf("%d fillers by 3 s", n)
		}
		mu.Lock()
		last = h.clock.Now() // the caller said something at 3 s and stopped
		mu.Unlock()
		h.advance(9 * time.Second)
		<-done
		if n := len(waitFillerKinds(h)); n != 1 {
			t.Fatalf("%d fillers after the caller spoke", n)
		}
	})
}

func TestKeepAliveLeavesNoGapOver10sForToolTimingOutAt25s(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tl := tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
			<-ctx.Done()
			return "", ctx.Err()
		})
		h := newHarness(toolRounds("transfer"), tl)
		h.deps.WaitFillers = fillers.NewPicker(fillers.Config{
			Lines: []string{"One moment.", "Still with you.", "Thanks for holding."},
			First: fillers.Duration(2500 * time.Millisecond), Every: fillers.Duration(4 * time.Second), Max: 3,
			KeepAlive: fillers.Duration(8 * time.Second),
		}, nil)
		done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"transfer": {
			Timeout: 25 * time.Second, Failed: "Sorry, I couldn't get that done.",
		}}})
		synctest.Wait()
		h.advance(26 * time.Second)
		res := <-done
		if !res.ToolResults[0].TimedOut {
			t.Fatalf("result %+v", res.ToolResults[0])
		}
		wf := waitFillerKinds(h)
		if len(wf) != 4 {
			t.Fatalf("%d wait fillers, want 3 plus one keep-alive", len(wf))
		}
		if at := wf[3].Sent.Sub(h.start); at != 19*time.Second {
			t.Fatalf("keep-alive filler at %v, want 19s (8 s after 11 s)", at)
		}
		if at := h.at("Sorry, I couldn't get that done."); at != 25*time.Second {
			t.Fatalf("failed line at %v", at)
		}
		if gap := maxGap(h.sent.list(), h.start, 0, 25*time.Second); gap > 10*time.Second {
			t.Fatalf("%v with no agent audio", gap)
		}
	})
}

func TestKeepAliveZeroStopsAtMax(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newHarness(toolRounds("lookup"), nil)
		h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"lookup": 24 * time.Second}, nil)
		h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: []string{"One moment.", "Still with you."}, Max: 3}, nil)
		done := h.run(turn.Input{ToolTimeout: 30 * time.Second})
		synctest.Wait()
		h.advance(24 * time.Second)
		<-done
		if n := len(waitFillerKinds(h)); n != 3 {
			t.Fatalf("%d fillers", n)
		}
	})
}

func TestDelayedLineHeardAt8sNotPushedByALongFiller(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		lines := []string{"One moment while I pull that up.", "Okay, still checking on that for you."}
		dur := map[string]time.Duration{lines[0]: 2500 * time.Millisecond, lines[1]: 2500 * time.Millisecond}
		h := newHarness(toolRounds("lookup"), nil)
		h.deps.Voice = timedVoice{dur: dur}
		h.deps.LineDuration = func(text, _ string) (time.Duration, bool) { d, ok := dur[text]; return d, ok }
		h.deps.Tools = slowTool(h.clock, map[string]time.Duration{"lookup": 12 * time.Second}, nil)
		h.deps.WaitFillers = fillers.NewPicker(fillers.Config{Lines: lines,
			First: fillers.Duration(2500 * time.Millisecond), Every: fillers.Duration(4 * time.Second), Max: 3}, nil)
		done := h.run(turn.Input{ToolLines: map[string]turn.ToolLines{"lookup": {
			Delayed: []turn.DelayedLine{{After: 8 * time.Second, Text: "This is taking a little longer."}},
		}}})
		synctest.Wait()
		h.advance(12 * time.Second)
		<-done
		at := heard(h.sent.list(), h.start)["This is taking a little longer."]
		if len(at) != 1 || at[0] != 8*time.Second {
			t.Fatalf("delayed line heard at %v, want 8s", at)
		}
		for _, s := range waitFillerKinds(h) {
			if a := s.Sent.Sub(h.start); a > 5*time.Second && a < 9*time.Second {
				t.Fatalf("filler at %v runs into the delayed line", a)
			}
		}
	})
}

func TestEstimateSpeech(t *testing.T) {
	if d := turn.EstimateSpeech("Okay, still checking on that for you."); d < 2*time.Second || d > 3*time.Second {
		t.Fatalf("estimate %v", d)
	}
	if d := turn.EstimateSpeech("Hm."); d != 300*time.Millisecond {
		t.Fatalf("short estimate %v", d)
	}
}

type failSTT struct{}

func (failSTT) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	return stt.Transcript{}, errors.New("no audio to transcribe")
}

func TestOpeningTurnSpeaksFirstWithoutCallerWords(t *testing.T) {
	h := newHarness([][]llm.Event{{{Text: "Hello, thanks for calling. How can I help?"}}}, nil)
	h.deps.STT = failSTT{}
	var transcripts []string
	h.deps.OnTranscript = func(s string) { transcripts = append(transcripts, s) }
	res := <-h.run(turn.Input{Opening: true, Text: "Greet the caller.", System: "Be brief.", Tools: []llm.Tool{{Type: "function"}}})
	req := h.model.requests()[0]
	if len(req.Messages) != 2 || req.Messages[1].Role != "user" || req.Messages[1].Content != "Greet the caller." || req.Tools != nil {
		t.Fatalf("request %+v", req)
	}
	if len(res.Messages) != 1 || res.Messages[0].Role != "assistant" || res.Transcript != "" || len(transcripts) != 0 {
		t.Fatalf("messages %+v transcript %q reported %q", res.Messages, res.Transcript, transcripts)
	}
	if !h.sent.has("Hello, thanks for calling.") {
		t.Fatalf("spoke %q", h.voice.spoke())
	}
}

func TestIgnoreTurnsTheWordsDown(t *testing.T) {
	h := newHarness([][]llm.Event{{{Text: "Hi."}}}, nil)
	h.deps.STT = sttText("Thank you.")
	h.deps.Ignore = func(tr stt.Transcript) bool { return tr.Text == "Thank you." }
	res := <-h.run(turn.Input{})
	if !res.Ignored || len(h.model.requests()) != 0 || len(res.Messages) != 0 {
		t.Fatalf("ignored %v, %d model calls", res.Ignored, len(h.model.requests()))
	}
}
