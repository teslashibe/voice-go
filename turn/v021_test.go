package turn_test

import (
	"context"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/turn"
)

func TestBatchResultReportedEarlyCountsAsAnsweredThen(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		rounds := [][]llm.Event{
			{{ToolCalls: []llm.ToolCall{call("c1", "first"), call("c2", "second")}}},
			{{Text: "Both are done."}},
		}
		h := newHarness(rounds, nil)
		h.deps.Tools = tools.BatchFunc(func(ctx context.Context, b tools.Batch) ([]tools.Result, error) {
			h.clock.AfterFunc(time.Second, func() { b.Report(0, tools.Result{Content: `{"first":1}`}) })
			done := make(chan struct{})
			h.clock.AfterFunc(10*time.Second, func() { close(done) })
			<-done
			// The first call's answer here comes too late and is ignored.
			return []tools.Result{{Content: "late copy"}, {Content: `{"second":2}`}}, nil
		})
		done := h.run(turn.Input{ToolTimeout: 30 * time.Second, ToolLines: map[string]turn.ToolLines{
			"first": {
				Delayed:  []turn.DelayedLine{{After: 8 * time.Second, Text: "Still looking for the first one."}},
				Complete: "Found the first one.",
			},
			"second": {
				Delayed:  []turn.DelayedLine{{After: 8 * time.Second, Text: "Still looking for the second one."}},
				Complete: "Found the second one.",
			},
		}})
		synctest.Wait()
		h.advance(11 * time.Second)
		res := <-done
		if at := h.at("Found the first one."); at != time.Second {
			t.Fatalf("first call's Complete line at %v, want 1s", at)
		}
		if h.sent.has("Still looking for the first one.") {
			t.Fatal("the first call's delayed line played after it answered")
		}
		if at := h.at("Still looking for the second one."); at != 8*time.Second {
			t.Fatalf("second call's delayed line at %v, want 8s", at)
		}
		if at := h.at("Found the second one."); at != 10*time.Second {
			t.Fatalf("second call's Complete line at %v, want 10s", at)
		}
		byID := map[string]turn.ToolResult{}
		for _, r := range res.ToolResults {
			byID[r.CallID] = r
		}
		if r := byID["c1"]; r.Took != time.Second || r.Content != `{"first":1}` {
			t.Fatalf("first result %+v", r)
		}
		if r := byID["c2"]; r.Took != 10*time.Second || r.Content != `{"second":2}` {
			t.Fatalf("second result %+v", r)
		}
		msgs := h.model.requests()[1].Messages
		n := len(msgs)
		if msgs[n-2].ToolCallID != "c1" || msgs[n-2].Content != `{"first":1}` || msgs[n-1].ToolCallID != "c2" {
			t.Fatalf("tool messages %+v", msgs[n-2:])
		}
	})
}

type langSTT struct{}

func (langSTT) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	conf, none := 0.82, 0.04
	return stt.Transcript{Text: " hola, necesito una cita ", Language: "spanish", Confidence: &conf, NoSpeechProb: &none}, nil
}

func TestTranscriptLanguageAndScoresReachTheResultAndCallback(t *testing.T) {
	h := newHarness([][]llm.Event{{{Text: "Claro."}}}, nil)
	h.deps.STT = langSTT{}
	var got stt.Transcript
	var text string
	h.deps.OnTranscribed = func(tr stt.Transcript) { got = tr }
	h.deps.OnTranscript = func(s string) { text = s }
	res := <-h.run(turn.Input{})
	if got.Text != "hola, necesito una cita" || got.Language != "spanish" || got.Confidence == nil || *got.Confidence != 0.82 ||
		got.NoSpeechProb == nil || *got.NoSpeechProb != 0.04 {
		t.Fatalf("OnTranscribed got %+v", got)
	}
	if text != "hola, necesito una cita" {
		t.Fatalf("OnTranscript got %q", text)
	}
	if res.Language != "spanish" || res.Confidence == nil || *res.Confidence != 0.82 || res.NoSpeechProb == nil || *res.NoSpeechProb != 0.04 {
		t.Fatalf("result language %q confidence %v no-speech %v", res.Language, res.Confidence, res.NoSpeechProb)
	}
}
