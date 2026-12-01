package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// sentBody streams req to a test server and returns the body it got.
func sentBody(t *testing.T, c *OpenAI, req Request) map[string]any {
	t.Helper()
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Errorf("body is not JSON: %v", err)
		}
		sse(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
	}))
	defer srv.Close()
	c.BaseURL = srv.URL + "/v1"
	ch, err := c.Stream(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	collect(t, ch)
	return got
}

func TestExtraFieldsAreAddedToTheBody(t *testing.T) {
	b := sentBody(t, &OpenAI{Model: "m"}, Request{
		Messages: []Message{{Role: "user", Content: "hi"}},
		Extra: map[string]any{
			"cache_salt": "s1",
			"top_k":      20,
			"nested":     map[string]any{"a": true},
		},
	})
	if b["cache_salt"] != "s1" || b["top_k"] != float64(20) {
		t.Fatalf("extra fields missing: %v", b)
	}
	if n, _ := b["nested"].(map[string]any); n["a"] != true {
		t.Fatalf("nested extra field %v", b["nested"])
	}
	if b["model"] != "m" || b["stream"] != true {
		t.Fatalf("client fields lost: %v", b)
	}
}

func TestExtraNeverOverridesTheClientsFields(t *testing.T) {
	temp := 0.2
	b := sentBody(t, &OpenAI{Model: "m", ReasoningStyle: ReasoningOpenAI, ReasoningEffort: "low"}, Request{
		Messages:    []Message{{Role: "user", Content: "hi"}},
		MaxTokens:   50,
		Temperature: &temp,
		Extra: map[string]any{
			"model":            "other",
			"messages":         []any{},
			"stream":           false,
			"max_tokens":       9999,
			"temperature":      1.5,
			"reasoning_effort": "high",
			"cache_salt":       "s1",
		},
	})
	msgs, _ := b["messages"].([]any)
	if b["model"] != "m" || len(msgs) != 1 || b["stream"] != true || b["max_tokens"] != float64(50) ||
		b["temperature"] != 0.2 || b["reasoning_effort"] != "low" || b["cache_salt"] != "s1" {
		t.Fatalf("body %v", b)
	}
}

func TestExtraFillsAFieldTheClientLeftUnset(t *testing.T) {
	// No Temperature in the request, so the body has none and Extra's goes in.
	b := sentBody(t, &OpenAI{Model: "m"}, Request{Extra: map[string]any{"temperature": 0.7}})
	if b["temperature"] != 0.7 {
		t.Fatalf("temperature %v", b["temperature"])
	}
}

func TestExtraGoesToTheBackupToo(t *testing.T) {
	var got map[string]any
	bk := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&got)
		sse(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
	}))
	defer bk.Close()
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "down", http.StatusServiceUnavailable)
	}))
	defer primary.Close()
	c := &OpenAI{BaseURL: primary.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1"}
	ch, err := c.Stream(context.Background(), Request{Extra: map[string]any{"cache_salt": "s1"}})
	if err != nil {
		t.Fatal(err)
	}
	collect(t, ch)
	if got["cache_salt"] != "s1" {
		t.Fatalf("backup body %v", got)
	}
}

func TestExtraThatCannotBeEncodedIsAnError(t *testing.T) {
	c := &OpenAI{BaseURL: "http://127.0.0.1:1/v1", Model: "m"}
	_, err := c.Stream(context.Background(), Request{Extra: map[string]any{"bad": make(chan int)}})
	if err == nil || !strings.Contains(err.Error(), `extra field "bad"`) {
		t.Fatalf("err %v", err)
	}
}
