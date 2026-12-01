package tts

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSpeakStreamsPCMAcrossOddReads(t *testing.T) {
	samples := []int16{1, -2, 300, -32768, 32767}
	raw := make([]byte, len(samples)*2)
	for i, s := range samples {
		binary.LittleEndian.PutUint16(raw[i*2:], uint16(s))
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var b map[string]any
		json.NewDecoder(r.Body).Decode(&b)
		if b["voice"] != "ef_dora" || b["response_format"] != "pcm" {
			t.Errorf("body %v", b)
		}
		// Split mid-sample to exercise the carried byte.
		w.Write(raw[:3])
		w.(http.Flusher).Flush()
		w.Write(raw[3:])
	}))
	defer srv.Close()
	k := &Kokoro{BaseURL: srv.URL + "/v1", Voices: map[string]string{"es": "ef_dora"}}
	ch, err := k.Speak(context.Background(), "hola", "es")
	if err != nil {
		t.Fatal(err)
	}
	var got []int16
	for c := range ch {
		if c.Err != nil {
			t.Fatal(c.Err)
		}
		got = append(got, c.PCM...)
	}
	if len(got) != len(samples) {
		t.Fatalf("got %v", got)
	}
	for i := range samples {
		if got[i] != samples[i] {
			t.Fatalf("got %v want %v", got, samples)
		}
	}
}

func TestUnknownLanguageFails(t *testing.T) {
	k := &Kokoro{Voices: map[string]string{"en": "af_heart"}}
	if _, err := k.Speak(context.Background(), "x", "fr"); err == nil {
		t.Fatal("no error for a language without a voice")
	}
}

func TestZonos3ResamplesTo24k(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		if body["stream"] != true || body["references"] == nil {
			t.Errorf("request %v", body)
		}
		pcm := make([]byte, 2*44100) // one second of 44.1 kHz silence
		w.Write(pcm)
	}))
	defer srv.Close()
	z := &Zonos3{BaseURL: srv.URL, Voices: map[string]string{"en": "/clip.mp3"}}
	ch, err := z.Speak(context.Background(), "hello", "en")
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for c := range ch {
		if c.Err != nil {
			t.Fatal(c.Err)
		}
		n += len(c.PCM)
	}
	if n < 23000 || n > 25000 {
		t.Fatalf("got %d samples, want about 24000", n)
	}
}
