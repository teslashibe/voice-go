package deepgram_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/deepgram"
	"github.com/teslashibe/voice-go/deepgram/dgtest"
	"github.com/teslashibe/voice-go/tts"
)

func newVoice(t *testing.T) (*dgtest.Server, *deepgram.Voice) {
	t.Helper()
	srv := dgtest.New(testKey)
	t.Cleanup(srv.Close)
	return srv, &deepgram.Voice{APIKey: testKey, BaseURL: srv.URL(), Voices: map[string]string{"en": "flux-sienna-en", "es": "flux-ysabel-es"}}
}

// collect reads a Speak stream to its end.
func collect(t *testing.T, ch <-chan tts.Chunk) (pcm []int16, pieces int, err error) {
	t.Helper()
	for c := range ch {
		if c.Err != nil {
			return pcm, pieces, c.Err
		}
		pieces++
		pcm = append(pcm, c.PCM...)
	}
	return pcm, pieces, nil
}

func TestVoiceStreamsTheAudioItIsSent(t *testing.T) {
	srv, v := newVoice(t)
	srv.Speak(dgtest.SpeakReply{Audio: 800 * time.Millisecond, Chunks: 5, Odd: true})
	ch, err := v.Speak(context.Background(), "Your appointment is on Tuesday.", "en")
	if err != nil {
		t.Fatal(err)
	}
	pcm, _, err := collect(t, ch)
	if err != nil {
		t.Fatal(err)
	}
	// Sample for sample what was sent, though the pieces arrived split on odd bytes.
	if want := dgtest.Tone(tts.SampleRate, 800*time.Millisecond); !reflect.DeepEqual(pcm, want) {
		t.Fatalf("%d samples, want %d", len(pcm), len(want))
	}
	reqs := srv.SpeakRequests()
	if len(reqs) != 1 || reqs[0].Text != "Your appointment is on Tuesday." {
		t.Fatalf("requests %+v", reqs)
	}
	q := reqs[0].Query
	for k, want := range map[string]string{"model": "flux-sienna-en", "encoding": "linear16", "sample_rate": "24000",
		"container": "none", "mip_opt_out": "true"} {
		if q.Get(k) != want {
			t.Errorf("%s=%q, want %q", k, q.Get(k), want)
		}
	}
	// Speech takes no redact_usage, and Deepgram refuses parameters it does not know.
	if len(q) != 5 {
		t.Errorf("query %v", q)
	}
	if srv.WrongKeys() != 0 {
		t.Fatal("the key was not sent as given")
	}
}

// The first audio is passed on while the rest of the sentence is still
// being made.
func TestVoiceYieldsTheFirstAudioBeforeTheClipIsComplete(t *testing.T) {
	srv, v := newVoice(t)
	srv.Speak(dgtest.SpeakReply{Audio: time.Second, Chunks: 4, ChunkGap: 300 * time.Millisecond})
	start := time.Now()
	ch, err := v.Speak(context.Background(), "One moment while I check that for you.", "en")
	if err != nil {
		t.Fatal(err)
	}
	c := <-ch
	first := time.Since(start)
	if c.Err != nil || len(c.PCM) == 0 {
		t.Fatalf("first chunk %+v", c)
	}
	pcm, _, err := collect(t, ch)
	if err != nil {
		t.Fatal(err)
	}
	total := time.Since(start)
	if first > 250*time.Millisecond || total < 850*time.Millisecond {
		t.Fatalf("first audio after %s of %s", first, total)
	}
	if got := len(c.PCM) + len(pcm); got != tts.SampleRate {
		t.Fatalf("%d samples", got)
	}
}

func TestVoicePicksTheModelForTheLanguage(t *testing.T) {
	srv, v := newVoice(t)
	v.Model, v.Speed = "flux-jordan-en", 1.1
	for _, lang := range []string{"es", "fr"} {
		ch, err := v.Speak(context.Background(), "Hola.", lang)
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := collect(t, ch); err != nil {
			t.Fatal(err)
		}
	}
	reqs := srv.SpeakRequests()
	if reqs[0].Query.Get("model") != "flux-ysabel-es" || reqs[1].Query.Get("model") != "flux-jordan-en" || reqs[0].Query.Get("speed") != "1.1" {
		t.Fatalf("models %q %q, speed %q", reqs[0].Query.Get("model"), reqs[1].Query.Get("model"), reqs[0].Query.Get("speed"))
	}
	v.Model = ""
	if _, err := v.Speak(context.Background(), "Bonjour.", "fr"); err == nil {
		t.Fatal("spoke a language with no voice")
	}
}

// Braces and backslashes are how Deepgram's inline controls are written; a
// reply that holds them is sent without them.
func TestVoiceSendsNoInlineControls(t *testing.T) {
	srv, v := newVoice(t)
	ch, err := v.Speak(context.Background(), `Take one \{pause:500ms\} tablet {daily}.`, "en")
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := collect(t, ch); err != nil {
		t.Fatal(err)
	}
	if got := srv.SpeakRequests()[0].Text; strings.ContainsAny(got, `{}\`) || !strings.Contains(got, "tablet") {
		t.Fatalf("sent %q", got)
	}
}

func TestVoiceErrorKeepsNothingFromTheRequestOrTheResponse(t *testing.T) {
	srv, v := newVoice(t)
	srv.Speak(dgtest.SpeakReply{Status: http.StatusTooManyRequests})
	_, err := v.Speak(context.Background(), "Mrs. Alvarez, your results are in.", "en")
	var se *deepgram.StatusError
	if !errors.As(err, &se) || se.Code != http.StatusTooManyRequests {
		t.Fatalf("err %v", err)
	}
	for _, leak := range []string{"reply's words", "Alvarez", testKey, "SCRIPTED"} {
		if strings.Contains(err.Error(), leak) {
			t.Fatalf("the error holds %q: %v", leak, err)
		}
	}
	v.APIKey = "dg-some-other-key"
	_, err = v.Speak(context.Background(), "Hello.", "en")
	if !errors.As(err, &se) || se.Code != http.StatusUnauthorized || strings.Contains(err.Error(), "dg-some-other-key") {
		t.Fatalf("err %v", err)
	}
	v.APIKey = ""
	if _, err := v.Speak(context.Background(), "Hello.", "en"); !errors.Is(err, deepgram.ErrNoKey) {
		t.Fatalf("err %v", err)
	}
}

func TestVoiceReportsAStreamCutMidSentence(t *testing.T) {
	srv, v := newVoice(t)
	srv.Speak(dgtest.SpeakReply{Audio: time.Second, Chunks: 5, CutAfter: 2, ChunkGap: 20 * time.Millisecond})
	ch, err := v.Speak(context.Background(), "This sentence does not finish.", "en")
	if err != nil {
		t.Fatal(err)
	}
	pcm, _, err := collect(t, ch)
	if err == nil {
		t.Fatalf("a cut stream ended cleanly after %d samples", len(pcm))
	}
	if len(pcm) == 0 || len(pcm) >= tts.SampleRate {
		t.Fatalf("%d samples before the cut", len(pcm))
	}
	if strings.Contains(err.Error(), "sentence") || strings.Contains(err.Error(), "http") {
		t.Fatalf("err %v", err)
	}
}

func TestVoiceGivesUpWhenTheFirstAudioIsLate(t *testing.T) {
	srv, v := newVoice(t)
	v.FirstAudioTimeout = 150 * time.Millisecond
	srv.Speak(dgtest.SpeakReply{FirstByte: 2 * time.Second})
	start := time.Now()
	ch, err := v.Speak(context.Background(), "Late.", "en")
	if err == nil {
		_, _, err = collect(t, ch)
	}
	if !errors.Is(err, tts.ErrFirstAudioTimeout) {
		t.Fatalf("err %v", err)
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("gave up after %s", took)
	}
	// Audio that starts in time is not cut off by the limit later.
	srv.Speak(dgtest.SpeakReply{Audio: 600 * time.Millisecond, Chunks: 3, ChunkGap: 150 * time.Millisecond})
	ch, err = v.Speak(context.Background(), "On time.", "en")
	if err != nil {
		t.Fatal(err)
	}
	if pcm, _, err := collect(t, ch); err != nil || len(pcm) != tts.SampleRate*6/10 {
		t.Fatalf("%d samples, %v", len(pcm), err)
	}
}

func TestVoiceStopsWhenTheTurnIsCancelled(t *testing.T) {
	srv, v := newVoice(t)
	srv.Speak(dgtest.SpeakReply{Audio: 2 * time.Second, Chunks: 10, ChunkGap: 100 * time.Millisecond})
	ctx, cancel := context.WithCancel(context.Background())
	ch, err := v.Speak(ctx, "The caller speaks over this.", "en")
	if err != nil {
		t.Fatal(err)
	}
	<-ch
	cancel()
	done := make(chan struct{})
	go func() {
		for range ch {
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("the stream did not end after the cancel")
	}
}

func TestVoiceValidate(t *testing.T) {
	v := &deepgram.Voice{APIKey: testKey, Model: "flux-sienna-en"}
	if err := v.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string]*deepgram.Voice{
		"no key":       {Model: "flux-sienna-en"},
		"no model":     {APIKey: testKey},
		"not flux":     {APIKey: testKey, Voices: map[string]string{"en": "aura-2-thalia-en"}},
		"speed":        {APIKey: testKey, Model: "flux-sienna-en", Speed: 2},
		"bad base URL": {APIKey: testKey, Model: "flux-sienna-en", BaseURL: "ftp://example.invalid"},
	} {
		if err := bad.Validate(); err == nil {
			t.Errorf("%s passed", name)
		}
	}
}

// Printing or logging the client does not print its key.
// A redirect is not followed: the text and the key stay with the host the
// request was addressed to.
func TestVoiceFollowsNoRedirect(t *testing.T) {
	var elsewhere atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { elsewhere.Add(1) }))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	v := &deepgram.Voice{APIKey: "dg-test-key", BaseURL: srv.URL, Voices: map[string]string{"en": "flux-sienna-en"}}
	ch, err := v.Speak(context.Background(), "Hello there.", "en")
	if err == nil {
		for c := range ch {
			if c.Err != nil {
				err = c.Err
			}
		}
	}
	var se *deepgram.StatusError
	if !errors.As(err, &se) || se.Code != http.StatusTemporaryRedirect {
		t.Fatalf("redirect: %v", err)
	}
	if n := elsewhere.Load(); n != 0 {
		t.Fatalf("the redirect was followed %d times", n)
	}
}

func TestVoiceNeverPrintsItsKey(t *testing.T) {
	for _, holder := range []any{&deepgram.Voice{APIKey: testKey, Model: "flux-sienna-en"}, *&deepgram.Voice{APIKey: testKey, Model: "flux-sienna-en"}} {
		for _, out := range printed(t, testKey, holder) {
			if strings.Contains(out, testKey) {
				t.Fatalf("the key was printed: %s", out)
			}
		}
	}
}
