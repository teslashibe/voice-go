package tts

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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
