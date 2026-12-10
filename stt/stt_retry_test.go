package stt

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestTimeoutGrowsWithAudio(t *testing.T) {
	c := &OpenAI{}
	if got := c.wait(0); got != 4*time.Second {
		t.Fatalf("no audio: %v", got)
	}
	if got := c.wait(10 * 16000); got != 5*time.Second {
		t.Fatalf("10 s of audio: %v, want 5s", got)
	}
	c = &OpenAI{Timeout: time.Second, TimeoutPerAudioSecond: -1}
	if got := c.wait(30 * 16000); got != time.Second {
		t.Fatalf("no per-second time: %v", got)
	}
	if got := (&OpenAI{Timeout: -1}).wait(16000); got != 0 {
		t.Fatalf("no timeout: %v", got)
	}
}

// server answers each request with the next of answers: a status, or 0 to
// stall until the client gives up.
func server(t *testing.T, answers ...int) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body) // so the server sees the client hang up
		n := int(calls.Add(1)) - 1
		status := http.StatusOK
		if n < len(answers) {
			status = answers[n]
		}
		switch status {
		case 0:
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
		case http.StatusOK:
			w.Write([]byte(`{"text":"hello"}`))
		default:
			http.Error(w, "echoed text", status)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

func TestRetriesOnceOnTimeout429And5xx(t *testing.T) {
	for _, first := range []int{0, 429, 500, 503} {
		srv, calls := server(t, first)
		c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Timeout: 100 * time.Millisecond}
		tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "en")
		if err != nil || tr.Text != "hello" || calls.Load() != 2 {
			t.Fatalf("first answer %d: %q, err %v, %d requests", first, tr.Text, err, calls.Load())
		}
	}
}

func TestDoesNotRetryRefusals(t *testing.T) {
	srv, calls := server(t, 400)
	_, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr"}).Transcribe(context.Background(), make([]int16, 10), "")
	if err == nil || err.Error() != "stt: status 400" || calls.Load() != 1 {
		t.Fatalf("err %v after %d requests", err, calls.Load())
	}
}

func TestGivesUpAfterTheRetry(t *testing.T) {
	srv, calls := server(t, 0, 0, 0)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Timeout: 50 * time.Millisecond}
	_, err := c.Transcribe(context.Background(), make([]int16, 10), "")
	if !errors.Is(err, ErrTimeout) || calls.Load() != 2 {
		t.Fatalf("err %v after %d requests", err, calls.Load())
	}
}

func TestRetriesAreConfigurable(t *testing.T) {
	srv, calls := server(t, 503, 503, 503)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Retries: -1}
	if _, err := c.Transcribe(context.Background(), make([]int16, 10), ""); err == nil || calls.Load() != 1 {
		t.Fatalf("no retries: err %v after %d requests", err, calls.Load())
	}
	srv, calls = server(t, 503, 503)
	c = &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Retries: 2}
	if tr, err := c.Transcribe(context.Background(), make([]int16, 10), ""); err != nil || tr.Text != "hello" || calls.Load() != 3 {
		t.Fatalf("two retries: err %v after %d requests", err, calls.Load())
	}
}

func TestCallerCancelIsNotRetried(t *testing.T) {
	srv, calls := server(t, 0, 0)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr"}).Transcribe(ctx, make([]int16, 10), "")
	if !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrTimeout) || calls.Load() != 1 {
		t.Fatalf("err %v after %d requests", err, calls.Load())
	}
}

func TestTotalTimeoutGrowsWithAudioAndIsOffByDefault(t *testing.T) {
	if got := (&OpenAI{}).total(16000); got != 0 {
		t.Fatalf("zero value: %v, want no limit", got)
	}
	if got := (&OpenAI{TotalTimeout: -1}).total(16000); got != 0 {
		t.Fatalf("negative: %v, want no limit", got)
	}
	if got := (&OpenAI{TotalTimeout: 3 * time.Second}).total(10 * 16000); got != 4*time.Second {
		t.Fatalf("10 s of audio: %v, want 4s", got)
	}
	if got := (&OpenAI{TotalTimeout: 3 * time.Second, TimeoutPerAudioSecond: -1}).total(10 * 16000); got != 3*time.Second {
		t.Fatalf("no per-second time: %v", got)
	}
}

func TestTotalTimeoutBoundsTheCallAcrossRetries(t *testing.T) {
	srv, calls := server(t, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
	// Each request is given up at 150 ms and sent again, up to 20 times:
	// about 3 s, were the whole call not bounded to 400 ms.
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Timeout: 150 * time.Millisecond, TimeoutPerAudioSecond: -1,
		Retries: 20, TotalTimeout: 400 * time.Millisecond}
	start := time.Now()
	_, err := c.Transcribe(context.Background(), make([]int16, 10), "")
	took := time.Since(start)
	if !errors.Is(err, ErrTimeout) || took < 350*time.Millisecond || took > 1500*time.Millisecond {
		t.Fatalf("err %v after %v", err, took)
	}
	if n := calls.Load(); n < 2 || n > 3 {
		t.Fatalf("%d requests in a 400 ms call of 150 ms requests", n)
	}
}

func TestTotalTimeoutLeavesAnAnswerInTimeAndACancelAlone(t *testing.T) {
	srv, calls := server(t, 503)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", TotalTimeout: 5 * time.Second}
	if tr, err := c.Transcribe(context.Background(), make([]int16, 10), ""); err != nil || tr.Text != "hello" || calls.Load() != 2 {
		t.Fatalf("%q, err %v after %d requests", tr.Text, err, calls.Load())
	}
	srv, _ = server(t, 0, 0)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	c = &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", TotalTimeout: 5 * time.Second}
	if _, err := c.Transcribe(ctx, make([]int16, 10), ""); !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrTimeout) {
		t.Fatalf("the caller's own deadline was reported as %v", err)
	}
}
