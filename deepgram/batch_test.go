package deepgram_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/deepgram"
	"github.com/teslashibe/voice-go/deepgram/dgtest"
	"github.com/teslashibe/voice-go/stt"
)

func newBatch(t *testing.T) (*dgtest.Server, *deepgram.Batch) {
	t.Helper()
	srv := dgtest.New(testKey)
	t.Cleanup(srv.Close)
	return srv, &deepgram.Batch{APIKey: testKey, BaseURL: srv.URL()}
}

func TestBatchTranscribesAnUtterance(t *testing.T) {
	srv, b := newBatch(t)
	b.KeyTerms = []string{"Dr. Okafor", "Lakeside", " dr. okafor "}
	srv.Batch(dgtest.BatchReply{Text: " I need to see Dr. Okafor on Tuesday. ", Confidence: 0.97})
	pcm := dgtest.Tone(16000, 500*time.Millisecond)
	tr, err := b.Transcribe(context.Background(), pcm, "en")
	if err != nil {
		t.Fatal(err)
	}
	if tr.Text != "I need to see Dr. Okafor on Tuesday." || tr.Source != "deepgram-nova-3" || tr.Backup {
		t.Fatalf("%+v", tr)
	}
	if tr.Confidence == nil || *tr.Confidence != 0.97 || tr.Language != "en" || tr.LanguageDetected {
		t.Fatalf("%+v", tr)
	}
	reqs := srv.BatchRequests()
	if len(reqs) != 1 {
		t.Fatalf("%d requests", len(reqs))
	}
	q := reqs[0].Query
	for k, want := range map[string]string{"model": "nova-3", "language": "en", "smart_format": "true",
		"mip_opt_out": "true", "redact_usage": "true"} {
		if q.Get(k) != want {
			t.Errorf("%s=%q, want %q", k, q.Get(k), want)
		}
	}
	if got := q["keyterm"]; len(got) != 2 || got[0] != "Dr. Okafor" || got[1] != "Lakeside" {
		t.Errorf("key terms %q", got)
	}
	// The body is the utterance as a 16 kHz mono 16-bit WAV, sample for sample.
	body := reqs[0].Body
	if reqs[0].ContentType != "audio/wav" || len(body) != 44+2*len(pcm) || string(body[:4]) != "RIFF" ||
		binary.LittleEndian.Uint32(body[24:28]) != 16000 || binary.LittleEndian.Uint16(body[22:24]) != 1 {
		t.Fatalf("content type %q, %d bytes", reqs[0].ContentType, len(body))
	}
	var want bytes.Buffer
	_ = binary.Write(&want, binary.LittleEndian, pcm)
	if !bytes.Equal(body[44:], want.Bytes()) {
		t.Fatal("the audio sent is not the audio given")
	}
	if srv.WrongKeys() != 0 {
		t.Fatal("the key was not sent as given")
	}
}

func TestBatchDetectsTheLanguageWhenNoneIsNamed(t *testing.T) {
	srv, b := newBatch(t)
	b.Model, b.Plain = deepgram.Nova3Medical, true
	srv.Batch(dgtest.BatchReply{Text: "necesito una cita", Language: "es", Confidence: 0.9})
	tr, err := b.Transcribe(context.Background(), dgtest.Tone(16000, 200*time.Millisecond), "")
	if err != nil {
		t.Fatal(err)
	}
	if tr.Language != "es" || !tr.LanguageDetected || tr.Source != "deepgram-nova-3-medical" {
		t.Fatalf("%+v", tr)
	}
	q := srv.BatchRequests()[0].Query
	if q.Get("language") != "multi" || q.Has("smart_format") || q.Get("model") != "nova-3-medical" {
		t.Fatalf("query %v", q)
	}
	// A language set on the client is used when the call names none.
	b.Language = "es"
	if _, err := b.Transcribe(context.Background(), nil, ""); err != nil {
		t.Fatal(err)
	}
	if got := srv.BatchRequests()[1].Query.Get("language"); got != "es" {
		t.Fatalf("language %q", got)
	}
}

func TestBatchSilenceIsAnEmptyTranscript(t *testing.T) {
	srv, b := newBatch(t)
	srv.Batch(dgtest.BatchReply{Text: "", Confidence: 0}, dgtest.BatchReply{Body: `{"results":{"channels":[]}}`})
	for range 2 {
		tr, err := b.Transcribe(context.Background(), make([]int16, 8000), "en")
		if err != nil || tr.Text != "" || tr.Confidence != nil || tr.Source != "deepgram-nova-3" {
			t.Fatalf("%+v %v", tr, err)
		}
	}
}

// An error from the batch API: the status is reported, and neither the
// response body nor the key nor the key terms are in the error.
func TestBatchErrorKeepsNothingFromTheResponse(t *testing.T) {
	srv, b := newBatch(t)
	b.KeyTerms = []string{"Okafor"}
	srv.Batch(dgtest.BatchReply{Status: http.StatusServiceUnavailable})
	_, err := b.Transcribe(context.Background(), make([]int16, 8000), "en")
	var se *deepgram.StatusError
	if !errors.As(err, &se) || se.Code != http.StatusServiceUnavailable {
		t.Fatalf("err %v", err)
	}
	for _, leak := range []string{"caller's words", testKey, "Okafor", "SCRIPTED"} {
		if strings.Contains(err.Error(), leak) {
			t.Fatalf("the error holds %q: %v", leak, err)
		}
	}
	srv.Batch(dgtest.BatchReply{Body: `{"results": not json`})
	if _, err := b.Transcribe(context.Background(), nil, "en"); err == nil || strings.Contains(err.Error(), "not json") {
		t.Fatalf("err %v", err)
	}
}

func TestBatchWithAWrongKeyIsRefused(t *testing.T) {
	srv, b := newBatch(t)
	b.APIKey = "dg-some-other-key"
	_, err := b.Transcribe(context.Background(), nil, "en")
	var se *deepgram.StatusError
	if !errors.As(err, &se) || se.Code != http.StatusUnauthorized || strings.Contains(err.Error(), "dg-some-other-key") {
		t.Fatalf("err %v", err)
	}
	if srv.WrongKeys() != 1 {
		t.Fatalf("%d wrong keys seen", srv.WrongKeys())
	}
	b.APIKey = ""
	if _, err := b.Transcribe(context.Background(), nil, "en"); !errors.Is(err, deepgram.ErrNoKey) {
		t.Fatalf("err %v", err)
	}
	if err := b.Validate(); !errors.Is(err, deepgram.ErrNoKey) {
		t.Fatalf("Validate %v", err)
	}
}

// A slow answer is given up at the timeout, and the error says so without
// spelling out the request's URL (which holds the key terms).
func TestBatchTimesOutOnASlowAnswer(t *testing.T) {
	srv, b := newBatch(t)
	b.Timeout, b.KeyTerms = 150*time.Millisecond, []string{"Okafor"}
	srv.Batch(dgtest.BatchReply{Text: "too late", Delay: 2 * time.Second})
	start := time.Now()
	_, err := b.Transcribe(context.Background(), make([]int16, 8000), "en")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("gave up after %s", took)
	}
	if strings.Contains(err.Error(), "Okafor") || strings.Contains(err.Error(), "http") {
		t.Fatalf("the error spells out the request: %v", err)
	}
}

// The ordered pair: the local recognizer first, Deepgram's batch API when it
// fails, and the other way round when Deepgram is the one that fails.
func TestBatchAsTheBackupOfAPair(t *testing.T) {
	srv, b := newBatch(t)
	srv.Batch(dgtest.BatchReply{Text: "from deepgram", Confidence: 0.9})
	local := stt.Streamed{} // answers from the context, as a stand-in for a local recognizer
	failing := failSTT{errors.New("speech host down")}
	pair := &stt.Fallback{Primary: failing, Backup: b}
	tr, err := pair.Transcribe(context.Background(), make([]int16, 8000), "en")
	if err != nil || tr.Text != "from deepgram" || !tr.Backup || tr.Source != "deepgram-nova-3" {
		t.Fatalf("%+v %v", tr, err)
	}

	srv.Batch(dgtest.BatchReply{Status: http.StatusBadGateway})
	pair = &stt.Fallback{Primary: b, Backup: local}
	ctx := stt.WithStreamed(context.Background(), stt.Transcript{Text: "from the local recognizer", Source: "qwen3-asr"})
	tr, err = pair.Transcribe(ctx, make([]int16, 8000), "en")
	if err != nil || tr.Text != "from the local recognizer" || !tr.Backup || tr.Source != "qwen3-asr" {
		t.Fatalf("%+v %v", tr, err)
	}

	// Deepgram stalls: the pair still answers inside the deadline around it.
	srv.Batch(dgtest.BatchReply{Text: "too late", Delay: 5 * time.Second})
	dctx, cancel := context.WithTimeout(ctx, 600*time.Millisecond)
	defer cancel()
	start := time.Now()
	tr, err = pair.Transcribe(dctx, make([]int16, 8000), "en")
	if err != nil || !tr.Backup || tr.Text != "from the local recognizer" {
		t.Fatalf("%+v %v", tr, err)
	}
	if took := time.Since(start); took > 550*time.Millisecond || took < 250*time.Millisecond {
		t.Fatalf("the pair answered after %s of a 600 ms deadline", took)
	}
}

type failSTT struct{ err error }

func (f failSTT) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	return stt.Transcript{}, f.err
}

func TestBatchValidate(t *testing.T) {
	b := &deepgram.Batch{APIKey: testKey}
	if err := b.Validate(); err != nil {
		t.Fatal(err)
	}
	b.KeyTerms = make([]string, deepgram.MaxKeyTerms+1)
	for i := range b.KeyTerms {
		b.KeyTerms[i] = "term" + strings.Repeat("x", i)
	}
	if err := b.Validate(); err == nil {
		t.Fatal("too many key terms passed")
	}
	b.KeyTerms, b.BaseURL = nil, "ftp://example.invalid"
	if err := b.Validate(); err == nil {
		t.Fatal("a bad base URL passed")
	}
}

// Printing or logging the client does not print its key.
// A redirect is not followed: the audio and the key stay with the host the
// request was addressed to, and the redirect is an error like any status.
func TestBatchFollowsNoRedirect(t *testing.T) {
	var elsewhere atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { elsewhere.Add(1) }))
	defer other.Close()
	for _, code := range []int{http.StatusTemporaryRedirect, http.StatusPermanentRedirect, http.StatusFound} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, other.URL+r.URL.Path, code)
		}))
		b := &deepgram.Batch{APIKey: "dg-test-key", BaseURL: srv.URL}
		_, err := b.Transcribe(context.Background(), make([]int16, 1600), "en")
		srv.Close()
		var se *deepgram.StatusError
		if !errors.As(err, &se) || se.Code != code {
			t.Fatalf("redirect %d: %v", code, err)
		}
	}
	if n := elsewhere.Load(); n != 0 {
		t.Fatalf("the redirect was followed %d times", n)
	}
}

func TestBatchNeverPrintsItsKey(t *testing.T) {
	for _, holder := range []any{&deepgram.Batch{APIKey: testKey}, *&deepgram.Batch{APIKey: testKey}} {
		for _, out := range printed(t, testKey, holder) {
			if strings.Contains(out, testKey) {
				t.Fatalf("the key was printed: %s", out)
			}
		}
	}
}
