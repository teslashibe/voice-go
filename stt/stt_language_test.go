package stt

import (
	"context"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

// formatServer records the response_format each request asked for and
// answers with body.
func formatServer(t *testing.T, body string) (*httptest.Server, *string) {
	t.Helper()
	format := "unset"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Error(err)
		}
		_, asked := r.MultipartForm.Value["response_format"]
		format = r.FormValue("response_format")
		if !asked {
			format = "unset"
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv, &format
}

func TestVerboseJSONReadsTheLanguage(t *testing.T) {
	srv, format := formatServer(t, `{"task":"transcribe","language":"english","duration":0.1,"text":"hello","segments":[]}`)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", VerboseJSON: true}
	tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "")
	if err != nil {
		t.Fatal(err)
	}
	if *format != "verbose_json" || tr.Text != "hello" || tr.Language != "english" {
		t.Fatalf("format %q, text %q, language %q", *format, tr.Text, tr.Language)
	}
}

func TestVerboseJSONIgnoredByTheServerLeavesLanguageEmpty(t *testing.T) {
	srv, format := formatServer(t, `{"text":"hello"}`)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", VerboseJSON: true}
	tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "")
	if err != nil {
		t.Fatal(err)
	}
	if *format != "verbose_json" || tr.Text != "hello" || tr.Language != "" {
		t.Fatalf("format %q, text %q, language %q", *format, tr.Text, tr.Language)
	}
}

func TestNoResponseFormatUnlessAsked(t *testing.T) {
	srv, format := formatServer(t, `{"text":"hola","language":"es"}`)
	tr, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr"}).Transcribe(context.Background(), make([]int16, 1600), "")
	if err != nil {
		t.Fatal(err)
	}
	// The field is not sent, but a plain answer that names its language
	// still fills Language.
	if *format != "unset" || tr.Text != "hola" || tr.Language != "es" {
		t.Fatalf("format %q, text %q, language %q", *format, tr.Text, tr.Language)
	}
}

func TestVerboseJSONSegmentsGiveConfidenceAndNoSpeechProb(t *testing.T) {
	// Two segments, 3 s and 1 s long.
	srv, _ := formatServer(t, `{"task":"transcribe","language":"english","duration":4,"text":"hello there",
		"segments":[
			{"id":0,"start":0,"end":3,"text":"hello","avg_logprob":-0.1,"no_speech_prob":0.02,"compression_ratio":1.1},
			{"id":1,"start":3,"end":4,"text":" there","avg_logprob":-0.5,"no_speech_prob":0.1,"compression_ratio":1.0}
		]}`)
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", VerboseJSON: true}
	tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "")
	if err != nil {
		t.Fatal(err)
	}
	if tr.Confidence == nil || tr.NoSpeechProb == nil {
		t.Fatalf("confidence %v, no-speech %v", tr.Confidence, tr.NoSpeechProb)
	}
	wantConf := math.Exp((3*-0.1 + 1*-0.5) / 4)
	wantNoSpeech := (3*0.02 + 1*0.1) / 4
	if math.Abs(*tr.Confidence-wantConf) > 1e-12 || math.Abs(*tr.NoSpeechProb-wantNoSpeech) > 1e-12 {
		t.Fatalf("confidence %v want %v, no-speech %v want %v", *tr.Confidence, wantConf, *tr.NoSpeechProb, wantNoSpeech)
	}
}

func TestScoresAreNilWhenTheAnswerHasNone(t *testing.T) {
	for _, body := range []string{
		`{"text":"hello"}`,
		`{"text":"hello","language":"english","segments":[]}`,
		`{"text":"hello","segments":[{"start":0,"end":1,"text":"hello"}]}`,
	} {
		srv, _ := formatServer(t, body)
		tr, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", VerboseJSON: true}).Transcribe(context.Background(), make([]int16, 1600), "")
		if err != nil {
			t.Fatal(err)
		}
		if tr.Confidence != nil || tr.NoSpeechProb != nil {
			t.Fatalf("%s: confidence %v, no-speech %v", body, tr.Confidence, tr.NoSpeechProb)
		}
	}
}

func TestScoresWithoutSegmentTimesArePlainAverages(t *testing.T) {
	segs := []segment{{AvgLogprob: ptr(-0.2)}, {AvgLogprob: ptr(-0.4), NoSpeechProb: ptr(0.3)}}
	if m, ok := weightedMean(segs, func(s segment) *float64 { return s.AvgLogprob }); !ok || math.Abs(m+0.3) > 1e-12 {
		t.Fatalf("avg_logprob mean %v %v", m, ok)
	}
	// Only the segment that has the value counts.
	if m, ok := weightedMean(segs, func(s segment) *float64 { return s.NoSpeechProb }); !ok || m != 0.3 {
		t.Fatalf("no_speech_prob mean %v %v", m, ok)
	}
}

func ptr(v float64) *float64 { return &v }

func TestLanguageDetectedOnlyWhenTheRequestNamedNone(t *testing.T) {
	for _, tc := range []struct {
		name, body, lang string
		want             bool
	}{
		{"detected", `{"text":"hola","language":"spanish"}`, "", true},
		{"echoed", `{"text":"hello","language":"english"}`, "en", false},
		{"not given", `{"text":"hello"}`, "", false},
		{"asked, not given", `{"text":"hello"}`, "en", false},
	} {
		srv, _ := formatServer(t, tc.body)
		tr, err := (&OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", VerboseJSON: true}).Transcribe(context.Background(), make([]int16, 1600), tc.lang)
		if err != nil {
			t.Fatal(err)
		}
		if tr.LanguageDetected != tc.want {
			t.Fatalf("%s: language %q, detected %v, want %v", tc.name, tr.Language, tr.LanguageDetected, tc.want)
		}
	}
}
