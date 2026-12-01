package stt

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestAPIKeyIsSentAsBearer(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"text":"hello"}`))
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL, Model: "m", APIKey: "k1"}
	if _, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil {
		t.Fatal(err)
	}
	if got != "Bearer k1" {
		t.Fatalf("Authorization = %q", got)
	}
}
