package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func sse(w http.ResponseWriter, chunks ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, c := range chunks {
		fmt.Fprintf(w, "data: %s\n\n", c)
		w.(http.Flusher).Flush()
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}

func collect(t *testing.T, ch <-chan Event) (string, []ToolCall) {
	t.Helper()
	var text strings.Builder
	var calls []ToolCall
	for ev := range ch {
		if ev.Err != nil {
			t.Fatal(ev.Err)
		}
		text.WriteString(ev.Text)
		calls = append(calls, ev.ToolCalls...)
	}
	return text.String(), calls
}

func TestStreamsTextAndTurnsThinkingOff(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b chatBody
		json.NewDecoder(r.Body).Decode(&b)
		if !b.Stream || b.ChatTemplateKwargs["enable_thinking"] != false || b.Model != "llm" {
			t.Errorf("request %+v", b)
		}
		sse(w, `{"choices":[{"delta":{"content":"Sure, "}}]}`, `{"choices":[{"delta":{"content":"one moment."}}]}`)
	}))
	defer srv.Close()
	ch, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "llm"}).Stream(context.Background(), Request{Messages: []Message{{Role: "user", Content: "hi"}}})
	if err != nil {
		t.Fatal(err)
	}
	if text, calls := collect(t, ch); text != "Sure, one moment." || calls != nil {
		t.Fatalf("text %q calls %v", text, calls)
	}
}

func TestAssemblesToolCallsFromDeltas(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"find_","arguments":""}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"slots","arguments":"{\"visit_type\":"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"follow-up\"}"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"lookup","arguments":"{}"}}]}}]}`,
		)
	}))
	defer srv.Close()
	ch, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "llm"}).Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	_, calls := collect(t, ch)
	if len(calls) != 2 || calls[0].ID != "call_1" || calls[0].Function.Name != "find_slots" ||
		calls[0].Function.Arguments != `{"visit_type":"follow-up"}` || calls[1].Function.Name != "lookup" {
		t.Fatalf("calls %+v", calls)
	}
}

func TestStatusErrorCarriesNoBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "prompt text here", http.StatusBadRequest)
	}))
	defer srv.Close()
	_, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "llm"}).Stream(context.Background(), Request{})
	if err == nil || err.Error() != "llm: status 400" {
		t.Fatalf("err %v", err)
	}
}
