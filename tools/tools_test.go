package tools_test

import (
	"context"
	"errors"
	"testing"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/tools"
)

var _ tools.BatchCaller = tools.BatchFunc(nil)

func TestBatchFuncCallSendsABatchOfOne(t *testing.T) {
	var got tools.Batch
	f := tools.BatchFunc(func(_ context.Context, b tools.Batch) ([]tools.Result, error) {
		got = b
		if b.Calls[0].ID == "empty" {
			return nil, nil
		}
		return []tools.Result{{Content: `{"ok":true}`}}, nil
	})
	out, err := f.Call(context.Background(), llm.ToolCall{ID: "c1"})
	if err != nil || out != `{"ok":true}` || len(got.Calls) != 1 || got.Calls[0].ID != "c1" || got.Messages != nil {
		t.Fatalf("out %q err %v batch %+v", out, err, got)
	}
	if _, err := f.Call(context.Background(), llm.ToolCall{ID: "empty"}); !errors.Is(err, tools.ErrNoResult) {
		t.Fatalf("missing result: %v", err)
	}
}

func TestBatchReportGoesToOnResultAndIsSafeWithout(t *testing.T) {
	tools.Batch{}.Report(0, tools.Result{Content: "nobody listening"}) // must not panic
	var gotI int
	var got tools.Result
	b := tools.Batch{OnResult: func(i int, r tools.Result) { gotI, got = i, r }}
	b.Report(1, tools.Result{Content: `{"ok":true}`})
	if gotI != 1 || got.Content != `{"ok":true}` {
		t.Fatalf("OnResult got %d %+v", gotI, got)
	}
}
