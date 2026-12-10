package deepgram

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/stt"
)

// Pre-recorded models. Nova-3 is Deepgram's current general model; the
// medical option is tuned for medical vocabulary.
const (
	Nova3        = "nova-3"
	Nova3Medical = "nova-3-medical"
)

// Multilingual is the language that has Nova-3 transcribe speech in any of
// its languages, and report which it heard.
const Multilingual = "multi"

// DefaultBatchTimeout bounds one pre-recorded request when Batch.Timeout is zero.
const DefaultBatchTimeout = 5 * time.Second

// Batch transcribes one finished utterance with Deepgram's pre-recorded
// API (POST /v1/listen). It is an stt.Transcriber, so it can be a line's
// only recognizer or the backup of an stt.Fallback.
//
// The audio is sent as a 16 kHz mono WAV in the request body. Every request
// carries mip_opt_out=true and redact_usage=true.
type Batch struct {
	// APIKey is the Deepgram key. It is sent only as the Authorization
	// header and appears in no error.
	APIKey Key
	// BaseURL is DefaultBaseURL when empty.
	BaseURL string
	// Model is Nova3 when empty.
	Model string
	// Language is used when Transcribe is given no language. When both are
	// empty the request asks for Multilingual and the transcript's Language
	// is what Deepgram heard.
	Language string
	// KeyTerms are words and phrases to favour (names, drugs, places): at
	// most MaxKeyTerms. Nova-3 takes them in every language.
	KeyTerms []string
	// Plain turns off smart formatting (punctuation, capitals, numbers and
	// dates written as digits), which is on otherwise.
	Plain bool
	// Timeout bounds one request; DefaultBatchTimeout when zero. The
	// context's own deadline applies as well.
	Timeout time.Duration
	// HTTP, when nil, is a client that follows no redirect. One given here
	// should follow none either: a redirect would carry the audio and the
	// key to another host.
	HTTP *http.Client
}

var _ stt.Transcriber = (*Batch)(nil)

func (b *Batch) model() string {
	if b.Model == "" {
		return Nova3
	}
	return b.Model
}

// Source is the name Batch's transcripts carry: "deepgram-" and the model.
func (b *Batch) Source() string { return "deepgram-" + b.model() }

// Validate reports a setting Deepgram would refuse.
func (b *Batch) Validate() error {
	if b.APIKey == "" {
		return ErrNoKey
	}
	_, err := b.listenURL("en")
	return err
}

func (b *Batch) listenURL(lang string) (string, error) {
	u, err := baseURL(b.BaseURL, "https")
	if err != nil {
		return "", err
	}
	terms, err := keyTerms(b.KeyTerms)
	if err != nil {
		return "", err
	}
	if b.Timeout < 0 {
		return "", errors.New("deepgram: negative batch timeout")
	}
	u.Path += "/v1/listen"
	q := u.Query()
	q.Set("model", b.model())
	q.Set("language", lang)
	if !b.Plain {
		q.Set("smart_format", "true")
	}
	for _, t := range terms {
		q.Add("keyterm", t)
	}
	listenPrivacy(q)
	u.RawQuery = q.Encode()
	return u.String(), nil
}

type batchAnswer struct {
	Results struct {
		Channels []struct {
			DetectedLanguage string `json:"detected_language"`
			Alternatives     []struct {
				Transcript string     `json:"transcript"`
				Confidence *flexFloat `json:"confidence"`
				Languages  []string   `json:"languages"`
			} `json:"alternatives"`
		} `json:"channels"`
	} `json:"results"`
}

// Transcribe sends the utterance and returns Deepgram's transcript. An
// error never holds the response body or the key.
func (b *Batch) Transcribe(ctx context.Context, pcm16k []int16, lang string) (stt.Transcript, error) {
	if b.APIKey == "" {
		return stt.Transcript{}, ErrNoKey
	}
	named := lang != "" || b.Language != ""
	if lang == "" {
		lang = b.Language
	}
	if lang == "" {
		lang = Multilingual
	}
	target, err := b.listenURL(lang)
	if err != nil {
		return stt.Transcript{}, err
	}
	timeout := b.Timeout
	if timeout == 0 {
		timeout = DefaultBatchTimeout
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var body bytes.Buffer
	body.Grow(44 + 2*len(pcm16k))
	if err := stt.WriteWAV(&body, pcm16k, 16000); err != nil {
		return stt.Transcript{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, &body)
	if err != nil {
		return stt.Transcript{}, errors.New("deepgram: bad request")
	}
	authorize(req.Header, b.APIKey)
	req.Header.Set("Content-Type", "audio/wav")
	client := b.HTTP
	if client == nil {
		client = direct
	}
	resp, err := client.Do(req)
	if err != nil {
		return stt.Transcript{}, requestError("pre-recorded", ctx, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		return stt.Transcript{}, &StatusError{Code: resp.StatusCode}
	}
	var ans batchAnswer
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&ans); err != nil {
		if ctx.Err() != nil {
			return stt.Transcript{}, requestError("pre-recorded", ctx, err)
		}
		return stt.Transcript{}, errors.New("deepgram: unreadable pre-recorded answer")
	}
	tr := stt.Transcript{Source: b.Source()}
	if len(ans.Results.Channels) == 0 || len(ans.Results.Channels[0].Alternatives) == 0 {
		return tr, nil // Deepgram heard nothing
	}
	ch := ans.Results.Channels[0]
	alt := ch.Alternatives[0]
	tr.Text = strings.TrimSpace(alt.Transcript)
	if alt.Confidence != nil && tr.Text != "" {
		c := float64(*alt.Confidence)
		tr.Confidence = &c
	}
	switch {
	case len(alt.Languages) > 0:
		tr.Language = alt.Languages[0]
	case ch.DetectedLanguage != "":
		tr.Language = ch.DetectedLanguage
	case named:
		tr.Language = lang
	}
	tr.LanguageDetected = !named && tr.Language != ""
	return tr, nil
}

// requestError describes a failed request without the URL, which
// net/http's own error would spell out with the key terms in it.
func requestError(what string, ctx context.Context, err error) error {
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded):
		return fmt.Errorf("deepgram: %s request timed out: %w", what, context.DeadlineExceeded)
	case errors.Is(ctx.Err(), context.Canceled) || errors.Is(err, context.Canceled):
		return fmt.Errorf("deepgram: %s request cancelled: %w", what, context.Canceled)
	}
	return fmt.Errorf("deepgram: %s request failed", what)
}
