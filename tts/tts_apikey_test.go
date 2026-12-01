package tts

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
)

func TestKokoroSendsModelAndAPIKey(t *testing.T) {
	var auth, model string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		model, _ = body["model"].(string)
		w.Write(make([]byte, 480))
	}))
	defer srv.Close()
	k := &Kokoro{BaseURL: srv.URL, Voices: map[string]string{"en": "v"}, Model: "hexgrad/kokoro-82m", APIKey: "k2"}
	ch, err := k.Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	for c := range ch {
		if c.Err != nil {
			t.Fatal(c.Err)
		}
	}
	if auth != "Bearer k2" || model != "hexgrad/kokoro-82m" {
		t.Fatalf("auth %q model %q", auth, model)
	}
}

func TestZonos3SendsAPIKeyOnEveryRequest(t *testing.T) {
	var calls atomic.Int32
	var mu sync.Mutex
	var auths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		auths = append(auths, r.Header.Get("Authorization"))
		mu.Unlock()
		if calls.Add(1) == 1 {
			http.Error(w, "busy", http.StatusServiceUnavailable)
			return
		}
		w.Write(pcmBytes(make([]int16, 441)))
	}))
	defer srv.Close()
	z := zonos(srv.URL)
	z.APIKey = "k3"
	ch, err := z.Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := drain(t, ch); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(auths) != 2 || auths[0] != "Bearer k3" || auths[1] != "Bearer k3" {
		t.Fatalf("Authorization on each request: %q", auths)
	}
}

func TestZonos3SendsNoAuthorizationWithoutAPIKey(t *testing.T) {
	auth := "unset"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		w.Write(pcmBytes(make([]int16, 441)))
	}))
	defer srv.Close()
	ch, err := zonos(srv.URL).Speak(context.Background(), "hi", "en")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := drain(t, ch); err != nil {
		t.Fatal(err)
	}
	if auth != "" {
		t.Fatalf("Authorization %q with no APIKey", auth)
	}
}
