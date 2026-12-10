package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// hang keeps a request open until the client hangs up.
func hang(r *http.Request) {
	select {
	case <-r.Context().Done():
	case <-time.After(5 * time.Second):
	}
}

// token writes one text delta to an event stream and flushes it.
func token(w http.ResponseWriter, text string) {
	fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", text)
	w.(http.Flusher).Flush()
}

// outcome reads a stream to its end: its text and its error event, if any.
func outcome(ch <-chan Event) (text string, err error) {
	for ev := range ch {
		text += ev.Text
		if ev.Err != nil {
			err = ev.Err
		}
	}
	return text, err
}

func TestFirstTokenTimeoutEndsAStreamThatSaysNothing(t *testing.T) {
	bk, backupCalls, _ := backup(t)
	silent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body) // so the server sees the client hang up
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush() // headers, then not a token
		hang(r)
	}))
	defer silent.Close()
	c := &OpenAI{BaseURL: silent.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1", FirstTokenTimeout: 100 * time.Millisecond}
	start := time.Now()
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	text, err := outcome(ch)
	if !errors.Is(err, ErrFirstTokenTimeout) || text != "" || time.Since(start) > 2*time.Second {
		t.Fatalf("text %q, err %v after %v", text, err, time.Since(start))
	}
	if n := backupCalls.Load(); n != 0 {
		t.Fatalf("the backup was tried %d times after the time ran out", n)
	}
}

func TestFirstTokenTimeoutCoversTheWaitForAnAnswer(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		hang(r) // never answers; the default header wait is 90 s
	}))
	defer dead.Close()
	c := &OpenAI{BaseURL: dead.URL + "/v1", Model: "m", FirstTokenTimeout: 100 * time.Millisecond}
	start := time.Now()
	_, err := c.Stream(context.Background(), Request{})
	if !errors.Is(err, ErrFirstTokenTimeout) || time.Since(start) > 2*time.Second {
		t.Fatalf("err %v after %v", err, time.Since(start))
	}
}

func TestFirstTokenTimeoutBoundsOnlyTheFirstToken(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		token(w, "Sure, ")
		time.Sleep(300 * time.Millisecond) // a pause longer than the wait, after the first token
		token(w, "one moment.")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "m", FirstTokenTimeout: 150 * time.Millisecond}
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	if text, err := outcome(ch); err != nil || text != "Sure, one moment." {
		t.Fatalf("text %q, err %v", text, err)
	}
}

func TestReplyTimeoutEndsAnAnswerThatRunsOn(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		for r.Context().Err() == nil { // a token every 20 ms, and never done
			token(w, "la ")
			time.Sleep(20 * time.Millisecond)
		}
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "m", FirstTokenTimeout: time.Second, ReplyTimeout: 200 * time.Millisecond}
	start := time.Now()
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	text, err := outcome(ch)
	if !errors.Is(err, ErrReplyTimeout) || errors.Is(err, ErrFirstTokenTimeout) || text == "" || time.Since(start) > 2*time.Second {
		t.Fatalf("text %q, err %v after %v", text, err, time.Since(start))
	}
}

func TestLimitsLeaveAnAnswerInTimeAlone(t *testing.T) {
	bk, backupCalls, _ := backup(t)
	down := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "overloaded", http.StatusServiceUnavailable)
	}))
	defer down.Close()
	// The limits cover the move to the backup, which answers well in time.
	c := &OpenAI{BaseURL: down.URL + "/v1", Model: "m", BackupURL: bk.URL + "/v1", FirstTokenTimeout: 2 * time.Second, ReplyTimeout: 3 * time.Second}
	ch, err := c.Stream(context.Background(), Request{})
	if err != nil {
		t.Fatal(err)
	}
	if text, err := outcome(ch); err != nil || text != "from backup" || backupCalls.Load() != 1 {
		t.Fatalf("text %q, err %v, backup called %d times", text, err, backupCalls.Load())
	}
}

func TestCallerCancelIsNotATimeLimit(t *testing.T) {
	silent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
		hang(r)
	}))
	defer silent.Close()
	c := &OpenAI{BaseURL: silent.URL + "/v1", Model: "m", FirstTokenTimeout: 5 * time.Second, ReplyTimeout: 5 * time.Second}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	ch, err := c.Stream(ctx, Request{})
	if err != nil {
		t.Fatal(err)
	}
	if text, err := outcome(ch); err != nil || text != "" {
		t.Fatalf("text %q, err %v; a cancelled call ends without an error event", text, err)
	}
}

func TestNoLimitsByDefault(t *testing.T) {
	l := (&OpenAI{}).limits(context.Background())
	defer l.stop()
	if l.first != nil || l.whole != nil || !l.token() || l.passed() != nil {
		t.Fatal("the zero value should set no time limits")
	}
}
