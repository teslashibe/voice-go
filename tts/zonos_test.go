package tts

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/audio"
)

func pcmBytes(s []int16) []byte {
	b := make([]byte, 2*len(s))
	for i, v := range s {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	return b
}

func sine(hz float64, rate int, seconds float64) []int16 {
	out := make([]int16, int(float64(rate)*seconds))
	for i := range out {
		out[i] = int16(9000 * math.Sin(2*math.Pi*hz*float64(i)/float64(rate)))
	}
	return out
}

func drain(t *testing.T, ch <-chan Chunk) ([]int16, error) {
	t.Helper()
	var got []int16
	for c := range ch {
		if c.Err != nil {
			return got, c.Err
		}
		got = append(got, c.PCM...)
	}
	return got, nil
}

func zonos(url string) *Zonos3 {
	return &Zonos3{BaseURL: url, Voices: map[string]string{"en": "/clip.wav"}, HeaderTimeout: 100 * time.Millisecond}
}

func TestZonos3StreamsWithoutClicksAtChunkEdges(t *testing.T) {
	in := sine(437, 44100, 1)
	raw := pcmBytes(in)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Odd-sized pieces, so samples and resampler chunks split everywhere.
		for i := 0; i < len(raw); i += 3001 {
			w.Write(raw[i:min(i+3001, len(raw))])
			w.(http.Flusher).Flush()
		}
	}))
	defer srv.Close()
	ch, err := zonos(srv.URL).Speak(context.Background(), "hello", "en")
	if err != nil {
		t.Fatal(err)
	}
	got, err := drain(t, ch)
	if err != nil {
		t.Fatal(err)
	}
	want := audio.Resample(in, 44100, SampleRate)
	if len(got) != len(want) {
		t.Fatalf("%d samples, want %d", len(got), len(want))
	}
	for i := range want {
		if d := int(got[i]) - int(want[i]); d < -1 || d > 1 {
			t.Fatalf("sample %d is %d, whole-buffer resample gives %d", i, got[i], want[i])
		}
	}
}

func TestZonos3ReadsRateFromContentType(t *testing.T) {
	cases := []struct {
		ct   string
		in   []int16
		want int
	}{
		{"audio/pcm;rate=24000", []int16{5, -7, 9, 11}, 4},                      // passes through untouched
		{"audio/pcm; rate=16000; channels=1", make([]int16, 16000), 24000},      // 16 kHz up to 24 kHz
		{"audio/pcm;rate=24000;channels=2", []int16{10, 30, -10, -30, 4, 6}, 3}, // stereo mixed to mono
		{"application/octet-stream", make([]int16, 44100), 24000},               // the default rate
	}
	for _, c := range cases {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", c.ct)
			w.Write(pcmBytes(c.in))
		}))
		ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
		if err != nil {
			t.Fatalf("%s: %v", c.ct, err)
		}
		got, err := drain(t, ch)
		srv.Close()
		if err != nil || len(got) != c.want {
			t.Fatalf("%s: %d samples (err %v), want %d", c.ct, len(got), err, c.want)
		}
		if c.ct == "audio/pcm;rate=24000" && (got[0] != 5 || got[3] != 11) {
			t.Fatalf("24 kHz audio changed: %v", got)
		}
		if strings.Contains(c.ct, "channels=2") && (got[0] != 20 || got[1] != -20 || got[2] != 5) {
			t.Fatalf("stereo mix %v", got)
		}
	}
}

func TestZonos3RefusesEncodedAudio(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "audio/mpeg")
		w.Write([]byte("ID3"))
	}))
	defer srv.Close()
	if _, err := zonos(srv.URL).Speak(context.Background(), "hi", "en"); err == nil || !strings.Contains(err.Error(), "not raw PCM") {
		t.Fatalf("err %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("%d requests, want 1", calls.Load())
	}
}

func TestZonos3RetriesOnceWhenHeadersAreLate(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body) // so the server sees the client hang up
		if calls.Add(1) == 1 {
			select { // stuck: no headers
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
			return
		}
		w.Write(pcmBytes(make([]int16, 4410)))
	}))
	defer srv.Close()
	ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	got, err := drain(t, ch)
	if err != nil || len(got) != 2400 || calls.Load() != 2 {
		t.Fatalf("%d samples, err %v, %d requests", len(got), err, calls.Load())
	}
}

func TestZonos3GivesUpAfterOneRetry(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	}))
	defer srv.Close()
	_, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
	if !errors.Is(err, ErrHeaderTimeout) || calls.Load() != 2 {
		t.Fatalf("err %v after %d requests", err, calls.Load())
	}
}

func TestZonos3RetriesServerErrorsButNotRefusals(t *testing.T) {
	for _, c := range []struct {
		first, calls int
		ok           bool
	}{{503, 2, true}, {429, 2, true}, {400, 1, false}} {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if calls.Add(1) == 1 {
				http.Error(w, "the text", c.first)
				return
			}
			w.Write(pcmBytes(make([]int16, 441)))
		}))
		ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
		if c.ok {
			if err != nil {
				t.Fatalf("%d: %v", c.first, err)
			}
			if _, err := drain(t, ch); err != nil {
				t.Fatalf("%d: %v", c.first, err)
			}
		} else if err == nil || err.Error() != "tts: status 400" {
			t.Fatalf("%d: err %v", c.first, err)
		}
		srv.Close()
		if int(calls.Load()) != c.calls {
			t.Fatalf("%d: %d requests, want %d", c.first, calls.Load(), c.calls)
		}
	}
}

func TestZonos3RetriesAStreamThatBreaksBeforeAudio(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.WriteHeader(http.StatusOK)
			w.(http.Flusher).Flush()
			panic(http.ErrAbortHandler) // headers sent, then the connection drops
		}
		w.Write(pcmBytes(make([]int16, 4410)))
	}))
	defer srv.Close()
	ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	got, err := drain(t, ch)
	if err != nil || len(got) != 2400 || calls.Load() != 2 {
		t.Fatalf("%d samples, err %v, %d requests", len(got), err, calls.Load())
	}
}

func TestZonos3NeverRetriesAfterAudioStarted(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Write(pcmBytes(make([]int16, 4410)))
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}))
	defer srv.Close()
	ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	got, err := drain(t, ch)
	if err == nil || len(got) == 0 || calls.Load() != 1 {
		t.Fatalf("%d samples, err %v, %d requests", len(got), err, calls.Load())
	}
}

func TestZonos3StopsWhenTheCallerGoesAway(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		chunk := pcmBytes(make([]int16, 4410))
		for r.Context().Err() == nil {
			if _, err := w.Write(chunk); err != nil {
				return
			}
			w.(http.Flusher).Flush()
		}
	}))
	defer srv.Close()
	ctx, cancel := context.WithCancel(context.Background())
	ch, err := zonos(srv.URL).Speak(ctx, "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	<-ch
	cancel() // and stop reading: the stream must still end
	time.Sleep(100 * time.Millisecond)
	done := make(chan struct{})
	go func() {
		for range ch {
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("stream did not end after cancel")
	}
}
