package tts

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

// stuck is a speech server that stops answering. With headers it sends its
// response headers first, then first (when there is any), and then nothing
// until the client hangs up. It counts the requests it got.
func stuck(t *testing.T, headers bool, first []byte) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		io.Copy(io.Discard, r.Body) // so the server sees the client hang up
		if headers {
			w.WriteHeader(http.StatusOK)
			w.Write(first)
			w.(http.Flusher).Flush()
		}
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

func kokoro(url string) *Kokoro {
	return &Kokoro{BaseURL: url + "/v1", Voices: map[string]string{"en": "af_heart"}}
}

func TestKokoroGivesUpAServerThatNeverAnswers(t *testing.T) {
	srv, _ := stuck(t, false, nil)
	for name, hc := range map[string]*http.Client{"default client": nil, "caller's client": {}} {
		k := kokoro(srv.URL)
		k.HTTP, k.HeaderTimeout = hc, 100*time.Millisecond
		start := time.Now()
		_, err := k.Speak(context.Background(), "hello", "en")
		if !errors.Is(err, ErrHeaderTimeout) || time.Since(start) > 2*time.Second {
			t.Fatalf("%s: err %v after %v", name, err, time.Since(start))
		}
	}
}

func TestKokoroHeaderTimeoutHasADefaultAndCanBeTurnedOff(t *testing.T) {
	if got := (&Kokoro{}).headerWait(); got != DefaultKokoroHeaderTimeout || got <= 0 {
		t.Fatalf("zero value waits %v, want DefaultKokoroHeaderTimeout", got)
	}
	if got := (&Kokoro{HeaderTimeout: 2 * time.Second}).headerWait(); got != 2*time.Second {
		t.Fatalf("set to 2s, waits %v", got)
	}
	if got := (&Kokoro{HeaderTimeout: -1}).headerWait(); got != 0 {
		t.Fatalf("negative should set no limit, waits %v", got)
	}
	// A server that takes 300 ms to answer: too slow for a 50 ms wait, fine
	// with no limit.
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
			return
		case <-time.After(300 * time.Millisecond):
		}
		w.Write(pcmBytes([]int16{1, 2, 3}))
	}))
	defer slow.Close()
	k := kokoro(slow.URL)
	k.HeaderTimeout = 50 * time.Millisecond
	if _, err := k.Speak(context.Background(), "hello", "en"); !errors.Is(err, ErrHeaderTimeout) {
		t.Fatalf("50 ms wait: err %v", err)
	}
	k.HeaderTimeout = -1
	ch, err := k.Speak(context.Background(), "hello", "en")
	if err != nil {
		t.Fatal(err)
	}
	if got, err := drain(t, ch); err != nil || len(got) != 3 {
		t.Fatalf("no limit: %v, err %v", got, err)
	}
}

func TestKokoroFirstAudioTimeout(t *testing.T) {
	t.Run("no answer at all", func(t *testing.T) {
		srv, _ := stuck(t, false, nil)
		k := kokoro(srv.URL)
		k.HeaderTimeout, k.FirstAudioTimeout = -1, 100*time.Millisecond
		start := time.Now()
		_, err := k.Speak(context.Background(), "hello", "en")
		if !errors.Is(err, ErrFirstAudioTimeout) || errors.Is(err, ErrHeaderTimeout) || time.Since(start) > 2*time.Second {
			t.Fatalf("err %v after %v", err, time.Since(start))
		}
	})
	t.Run("headers, then no audio", func(t *testing.T) {
		srv, _ := stuck(t, true, nil)
		k := kokoro(srv.URL)
		k.FirstAudioTimeout = 100 * time.Millisecond
		start := time.Now()
		ch, err := k.Speak(context.Background(), "hello", "en")
		if err != nil {
			t.Fatal(err)
		}
		got, err := drain(t, ch)
		if !errors.Is(err, ErrFirstAudioTimeout) || len(got) != 0 || time.Since(start) > 2*time.Second {
			t.Fatalf("%d samples, err %v after %v", len(got), err, time.Since(start))
		}
	})
	t.Run("only the first audio is bounded", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Write(pcmBytes([]int16{1, 2}))
			w.(http.Flusher).Flush()
			time.Sleep(300 * time.Millisecond) // a pause longer than the wait, after audio began
			w.Write(pcmBytes([]int16{3, 4}))
		}))
		defer srv.Close()
		k := kokoro(srv.URL)
		k.FirstAudioTimeout = 150 * time.Millisecond
		ch, err := k.Speak(context.Background(), "hello", "en")
		if err != nil {
			t.Fatal(err)
		}
		if got, err := drain(t, ch); err != nil || len(got) != 4 {
			t.Fatalf("%v, err %v", got, err)
		}
	})
	t.Run("the caller's own cancel is not a timeout", func(t *testing.T) {
		srv, _ := stuck(t, true, nil)
		k := kokoro(srv.URL)
		k.FirstAudioTimeout = 5 * time.Second
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		ch, err := k.Speak(ctx, "hello", "en")
		if err != nil {
			t.Fatal(err)
		}
		if got, err := drain(t, ch); err != nil || len(got) != 0 {
			t.Fatalf("%d samples, err %v; a cancelled call ends without an error chunk", len(got), err)
		}
	})
	t.Run("zero sets no limit", func(t *testing.T) {
		f := awaitFirstAudio(context.Background(), 0)
		defer f.stop()
		if f.timer != nil || !f.arrived() || f.expired() != nil {
			t.Fatal("a zero wait should never run out")
		}
	})
}

func TestZonos3FirstAudioTimeout(t *testing.T) {
	t.Run("headers, then no audio", func(t *testing.T) {
		srv, calls := stuck(t, true, nil)
		z := zonos(srv.URL)
		z.FirstAudioTimeout = 100 * time.Millisecond
		start := time.Now()
		ch, err := z.Speak(context.Background(), "hello", "en")
		if err != nil {
			t.Fatal(err)
		}
		got, err := drain(t, ch)
		if !errors.Is(err, ErrFirstAudioTimeout) || len(got) != 0 || time.Since(start) > 2*time.Second {
			t.Fatalf("%d samples, err %v after %v", len(got), err, time.Since(start))
		}
		if n := calls.Load(); n != 1 {
			t.Fatalf("%d requests: a call that ran out of time must not be sent again", n)
		}
	})
	t.Run("no answer at all", func(t *testing.T) {
		srv, calls := stuck(t, false, nil)
		z := zonos(srv.URL)
		z.HeaderTimeout, z.FirstAudioTimeout = -1, 100*time.Millisecond
		_, err := z.Speak(context.Background(), "hello", "en")
		if !errors.Is(err, ErrFirstAudioTimeout) || calls.Load() != 1 {
			t.Fatalf("err %v after %d requests", err, calls.Load())
		}
	})
	t.Run("the retry counts toward it", func(t *testing.T) {
		srv, calls := stuck(t, false, nil)
		z := zonos(srv.URL)
		// The first request is given up at 300 ms and sent again; the wait
		// for first audio runs out 150 ms into the second.
		z.HeaderTimeout, z.FirstAudioTimeout = 300*time.Millisecond, 450*time.Millisecond
		start := time.Now()
		_, err := z.Speak(context.Background(), "hello", "en")
		if !errors.Is(err, ErrFirstAudioTimeout) || calls.Load() != 2 || time.Since(start) > 2*time.Second {
			t.Fatalf("err %v after %d requests and %v", err, calls.Load(), time.Since(start))
		}
	})
}
