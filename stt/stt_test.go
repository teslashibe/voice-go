package stt

import (
	"context"
	"encoding/binary"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestTranscribeSendsAWavAndReadsText(t *testing.T) {
	var gotModel, gotLang string
	var gotSamples int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions" {
			t.Errorf("path %s", r.URL.Path)
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Fatal(err)
		}
		gotModel, gotLang = r.FormValue("model"), r.FormValue("language")
		f, _, _ := r.FormFile("file")
		raw, _ := io.ReadAll(f)
		if string(raw[:4]) != "RIFF" || binary.LittleEndian.Uint32(raw[24:28]) != 16000 {
			t.Errorf("not a 16 kHz WAV")
		}
		gotSamples = (len(raw) - 44) / 2
		w.Write([]byte(`{"text":"hello there"}`))
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr"}
	tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "en")
	if err != nil {
		t.Fatal(err)
	}
	if tr.Text != "hello there" || gotModel != "asr" || gotLang != "en" || gotSamples != 1600 {
		t.Fatalf("text %q model %q lang %q samples %d", tr.Text, gotModel, gotLang, gotSamples)
	}
}

func TestTranscribeReportsStatusOnly(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "some echoed text", http.StatusBadRequest)
	}))
	defer srv.Close()
	_, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr"}).Transcribe(context.Background(), make([]int16, 10), "")
	if err == nil || err.Error() != "stt: status 400" {
		t.Fatalf("err %v", err)
	}
}
