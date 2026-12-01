package llm

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func bodyOf(t *testing.T, c *OpenAI) map[string]any {
	t.Helper()
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		json.Unmarshal(raw, &got)
		sse(w, `{"choices":[{"delta":{"content":"ok"}}]}`)
	}))
	defer srv.Close()
	c.BaseURL = srv.URL + "/v1"
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	collect(t, ch)
	return got
}

func TestReasoningIsSentTheWayTheServerExpects(t *testing.T) {
	// The default stays as before: enable_thinking only.
	b := bodyOf(t, &OpenAI{Model: "m"})
	if kw, _ := b["chat_template_kwargs"].(map[string]any); kw["enable_thinking"] != false || b["reasoning_effort"] != nil || b["reasoning"] != nil {
		t.Fatalf("default body %v", b)
	}
	b = bodyOf(t, &OpenAI{Model: "m", ReasoningEffort: "low"})
	if kw, _ := b["chat_template_kwargs"].(map[string]any); kw["enable_thinking"] != false || b["reasoning_effort"] != "low" {
		t.Fatalf("vLLM with effort %v", b)
	}
	b = bodyOf(t, &OpenAI{Model: "m", ReasoningStyle: ReasoningOpenAI, ReasoningEffort: "minimal"})
	if b["chat_template_kwargs"] != nil || b["reasoning_effort"] != "minimal" || b["reasoning"] != nil {
		t.Fatalf("OpenAI style %v", b)
	}
	b = bodyOf(t, &OpenAI{Model: "m", ReasoningStyle: ReasoningOpenRouter, ReasoningEffort: "none"})
	if r, _ := b["reasoning"].(map[string]any); r["effort"] != "none" || b["chat_template_kwargs"] != nil || b["reasoning_effort"] != nil {
		t.Fatalf("OpenRouter style %v", b)
	}
	b = bodyOf(t, &OpenAI{Model: "m", ReasoningStyle: ReasoningOpenRouter})
	if _, ok := b["reasoning"]; ok {
		t.Fatalf("OpenRouter with no effort sent %v", b)
	}
}

func TestAPIKeyIsABearerToken(t *testing.T) {
	var auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		sse(w)
	}))
	defer srv.Close()
	ch, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "m", APIKey: "k1"}).Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	collect(t, ch)
	if auth != "Bearer k1" {
		t.Fatalf("Authorization %q", auth)
	}
}

// backup answers with text and records the model and key it was sent.
func backup(t *testing.T) (*httptest.Server, *atomic.Int32, *string) {
	var calls atomic.Int32
	var seen string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var b chatBody
		json.NewDecoder(r.Body).Decode(&b)
		seen = b.Model + " " + r.Header.Get("Authorization")
		sse(w, `{"choices":[{"delta":{"content":"from backup"}}]}`)
	}))
	t.Cleanup(srv.Close)
	return srv, &calls, &seen
}

func TestBackupAnswersWhenThePrimaryFails(t *testing.T) {
	// A server that cannot be reached: a listener closed straight away.
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	dead := "http://" + l.Addr().String() + "/v1"
	l.Close()

	for _, primary := range []string{"5xx", "unreachable", "broken stream"} {
		bk, calls, seen := backup(t)
		url := dead
		if primary != "unreachable" {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if primary == "5xx" {
					http.Error(w, "overloaded", http.StatusServiceUnavailable)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				w.(http.Flusher).Flush()
				panic(http.ErrAbortHandler)
			}))
			defer srv.Close()
			url = srv.URL + "/v1"
		}
		c := &OpenAI{BaseURL: url, Model: "big", APIKey: "k1", BackupURL: bk.URL + "/v1", BackupModel: "small", BackupAPIKey: "k2"}
		ch, err := c.Stream(context.Background(), Request{})
		if err != nil {
			t.Fatalf("%s: %v", primary, err)
		}
		if text, _ := collect(t, ch); text != "from backup" || calls.Load() != 1 || *seen != "small Bearer k2" {
			t.Fatalf("%s: text %q, backup called %d times with %q", primary, text, calls.Load(), *seen)
		}
	}
}

func TestBackupIsNotUsedForRefusalsOrAfterTheFirstToken(t *testing.T) {
	bk, calls, _ := backup(t)
	refuse := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad request", http.StatusBadRequest)
	}))
	defer refuse.Close()
	_, err := (&OpenAI{BaseURL: refuse.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1"}).Stream(context.Background(), Request{})
	if err == nil || err.Error() != "llm: status 400" || calls.Load() != 0 {
		t.Fatalf("refusal: err %v, backup called %d times", err, calls.Load())
	}

	midway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n"))
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}))
	defer midway.Close()
	ch, err := (&OpenAI{BaseURL: midway.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1"}).Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	var streamErr error
	for ev := range ch {
		text += ev.Text
		if ev.Err != nil {
			streamErr = ev.Err
		}
	}
	if text != "Hel" || streamErr == nil || calls.Load() != 0 {
		t.Fatalf("after first token: text %q, err %v, backup called %d times", text, streamErr, calls.Load())
	}
}

func TestBothServersFailing(t *testing.T) {
	down := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "down", http.StatusBadGateway)
	}))
	defer down.Close()
	_, err := (&OpenAI{BaseURL: down.URL + "/v1", Model: "m", BackupURL: down.URL + "/v1"}).Stream(context.Background(), Request{})
	if err == nil || err.Error() != "llm: status 502 (backup: llm: status 502)" {
		t.Fatalf("err %v", err)
	}
}

func TestResponseHeaderTimeoutFailsOverToTheBackup(t *testing.T) {
	bk, calls, _ := backup(t)
	stuck := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body) // so the server sees the client hang up
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	}))
	defer stuck.Close()
	c := &OpenAI{BaseURL: stuck.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1", ResponseHeaderTimeout: 100 * time.Millisecond}
	start := time.Now()
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	if text, _ := collect(t, ch); text != "from backup" || calls.Load() != 1 || time.Since(start) > 2*time.Second {
		t.Fatalf("text %q, backup called %d times, took %v", text, calls.Load(), time.Since(start))
	}
}

func TestDefaultClientIsSharedAndBounded(t *testing.T) {
	a, b := (&OpenAI{}).client(), (&OpenAI{}).client()
	if a != b || a == http.DefaultClient {
		t.Fatal("the default client is not one shared, bounded client")
	}
	if tr := a.Transport.(*http.Transport); tr.ResponseHeaderTimeout != DefaultResponseHeaderTimeout {
		t.Fatalf("header timeout %v", tr.ResponseHeaderTimeout)
	}
	if (&OpenAI{ResponseHeaderTimeout: -1}).client().Transport.(*http.Transport).ResponseHeaderTimeout != 0 {
		t.Fatal("a negative timeout should mean none")
	}
}
