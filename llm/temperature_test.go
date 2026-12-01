package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestTemperatureIsOmittedWhenUnset(t *testing.T) {
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		json.NewDecoder(r.Body).Decode(&b)
		bodies = append(bodies, b)
		w.Header().Set("Content-Type", "text/event-stream")
		w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL, Model: "m"}
	half := 0.5
	for _, req := range []Request{{Messages: []Message{{Role: "user", Content: "hi"}}}, {Messages: []Message{{Role: "user", Content: "hi"}}, Temperature: &half}} {
		ch, err := c.Stream(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		for range ch {
		}
	}
	if _, ok := bodies[0]["temperature"]; ok {
		t.Fatalf("unset temperature was sent: %v", bodies[0]["temperature"])
	}
	if bodies[1]["temperature"] != 0.5 {
		t.Fatalf("temperature = %v", bodies[1]["temperature"])
	}
}
