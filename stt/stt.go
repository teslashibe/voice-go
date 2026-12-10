// Package stt turns one caller utterance into text.
package stt

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"strconv"
	"sync"
	"time"
)

// Transcript is the text of one utterance.
type Transcript struct {
	// RecoveryHint is an optional application label for an unintelligible or
	// discarded utterance. It is never added to conversation history.
	RecoveryHint string `json:"-"`
	Text         string
	// Language is the language the server says the speech was in, as it
	// wrote it: OpenAI's verbose_json gives a name such as "english", other
	// servers a code such as "en". It is empty when the answer did not say,
	// which is usual unless OpenAI.VerboseJSON is set.
	Language string
	// LanguageDetected is true when the request named no language and the
	// server returned one, so Language is what the server detected. It is
	// false when Language is empty or only echoes the language the request
	// named.
	LanguageDetected bool
	// Confidence is how sure the model was of the text, from 0 to 1: e
	// raised to the segments' average log probability (avg_logprob),
	// weighted by each segment's length. It is nil when the answer carried
	// no segment scores, which is usual unless OpenAI.VerboseJSON is set.
	Confidence *float64
	// NoSpeechProb is the model's probability, from 0 to 1, that the audio
	// held no speech: the segments' no_speech_prob, weighted by each
	// segment's length. It is nil when the answer carried none.
	NoSpeechProb *float64
	// Source names the recognizer that gave the text, such as
	// "deepgram-flux" or an OpenAI client's Name. It is empty when the
	// recognizer has no name.
	Source string `json:",omitempty"`
	// Backup is true when the recognizer first asked failed or ran out of
	// time and a backup gave the text (see Fallback).
	Backup bool `json:",omitempty"`
}

// Transcriber turns 16 kHz PCM into text.
type Transcriber interface {
	Transcribe(ctx context.Context, pcm16k []int16, lang string) (Transcript, error)
}

// MaxTokens is the output cap for an utterance of n 16 kHz samples.
func MaxTokens(n int) int { return 24 + 16*n/16000 }

// DefaultTimeout is how long one transcription request may take for its
// whole answer (connecting, sending the audio and reading the text), before
// DefaultTimeoutPerAudioSecond is added for each second of audio. A few
// seconds of speech normally transcribe in about a second, with the slowest
// normal answers near 3.6 s; now and then a request stalls for 9 to 16 s.
// 4 s lets the normal ones through and gives up a stalled one soon enough
// for its retry to answer within about 5 s.
const DefaultTimeout = 4 * time.Second

// DefaultTimeoutPerAudioSecond is how much longer a request may take for
// each second of audio, since a longer utterance takes longer to send and
// to transcribe: 0.5 s more for 5 s of speech, 3 s more for 30 s.
const DefaultTimeoutPerAudioSecond = 100 * time.Millisecond

// DefaultRetries is how many times a request is sent again after it timed
// out, could not connect, or was answered 429 or 5xx.
const DefaultRetries = 1

// ErrTimeout means a request was given up because its answer had not come
// within the request timeout, or a whole Transcribe call because it had not
// finished within OpenAI.TotalTimeout. Test with errors.Is.
var ErrTimeout = errors.New("stt: no answer in time")

// errTotalTimeout is why a call's context ended when TotalTimeout ran out.
var errTotalTimeout = errors.New("stt: whole call timeout")

// OpenAI calls an OpenAI-style /audio/transcriptions endpoint, as served by
// vLLM for Qwen3-ASR.
//
// Each request is given up when its whole answer takes longer than Timeout
// plus TimeoutPerAudioSecond for each second of audio, and a request that
// timed out, could not connect, or was answered 429 or 5xx is sent again,
// Retries times. The zero values give DefaultTimeout,
// DefaultTimeoutPerAudioSecond and DefaultRetries. TotalTimeout bounds the
// whole call, every retry included.
type OpenAI struct {
	BaseURL string // ends in /v1
	Model   string
	// Name, when set, is reported as Transcript.Source, so a call record
	// can say which recognizer answered.
	Name string
	// APIKey, when set, is sent as a bearer token, for hosted servers.
	APIKey string
	HTTP   *http.Client
	// Timeout is the base time one request may take. Zero uses
	// DefaultTimeout; a negative value sets no limit beyond ctx.
	Timeout time.Duration
	// TimeoutPerAudioSecond is added to Timeout for each second of audio.
	// Zero uses DefaultTimeoutPerAudioSecond; a negative value adds nothing.
	TimeoutPerAudioSecond time.Duration
	// Retries is how many more times a failed request worth retrying is
	// sent. Zero uses DefaultRetries; a negative value sends no retry.
	Retries int
	// TotalTimeout is how long one Transcribe call may take in all, every
	// retry included, plus TimeoutPerAudioSecond for each second of audio
	// as for Timeout. When it runs out the request in progress is given up,
	// no other is sent, and the call fails with ErrTimeout. Zero or less
	// sets no limit beyond each request's own timeout and ctx.
	TotalTimeout time.Duration
	// Prompt, when set, is sent as the request's prompt field: words that
	// steer the model toward names and terms it would otherwise mishear, on
	// servers that take one. If the server refuses a request that carries
	// it (400, 413 or 422, as vLLM answers a field it does not take), the
	// same request is sent again at once without it, which does not count
	// toward Retries. When that one is answered, the prompt was what the
	// server refused, and no client in this process sends one to that
	// BaseURL and Model again (PromptRefused says so): a server that takes
	// no prompt never costs a caller's words.
	Prompt string
	// VerboseJSON asks for response_format=verbose_json, OpenAI's longer
	// answer that also names the detected language and scores each segment,
	// read into Transcript.Language, Confidence and NoSpeechProb. Leave it off for servers that refuse that
	// format. A server that ignores it and sends the plain answer still
	// works; Language is then empty unless that answer carries one.
	VerboseJSON bool
}

var _ Transcriber = (*OpenAI)(nil)

// Transcribe sends the utterance as a 16 kHz mono WAV.
func (c *OpenAI) Transcribe(ctx context.Context, pcm16k []int16, lang string) (Transcript, error) {
	prompt := c.Prompt
	if c.PromptRefused() {
		prompt = ""
	}
	body, contentType, err := c.form(pcm16k, lang, prompt)
	if err != nil {
		return Transcript{}, err
	}
	retries := c.Retries
	switch {
	case retries == 0:
		retries = DefaultRetries
	case retries < 0:
		retries = 0
	}
	wait := c.wait(len(pcm16k))
	// cctx is the whole call's context: ctx, ended when TotalTimeout runs out.
	cctx, total := ctx, c.total(len(pcm16k))
	if total > 0 {
		var cancel context.CancelFunc
		cctx, cancel = context.WithTimeoutCause(ctx, total, errTotalTimeout)
		defer cancel()
	}
	for attempt := 0; ; attempt++ {
		tr, err := c.send(cctx, body, contentType, wait)
		if prompt != "" && refusesPrompt(err) {
			// The server would not take the request as sent. The same
			// request goes again at once without the prompt, and when that
			// one is answered the prompt was what it refused.
			prompt = ""
			if body, contentType, err = c.form(pcm16k, lang, ""); err != nil {
				return Transcript{}, err
			}
			if tr, err = c.send(cctx, body, contentType, wait); err == nil {
				promptRefused.Store(promptKey{c.BaseURL, c.Model}, struct{}{})
			}
		}
		if err == nil {
			tr.LanguageDetected = lang == "" && tr.Language != ""
			return tr, nil
		}
		if total > 0 && ctx.Err() == nil && context.Cause(cctx) == errTotalTimeout {
			return Transcript{}, fmt.Errorf("%w (%s for the whole call)", ErrTimeout, total)
		}
		if attempt >= retries || ctx.Err() != nil || !retryable(err) {
			return tr, err
		}
	}
}

// form is the request's multipart body and its content type. An empty
// prompt sends no prompt field.
func (c *OpenAI) form(pcm16k []int16, lang, prompt string) (body []byte, contentType string, err error) {
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	_ = w.WriteField("model", c.Model)
	if lang != "" {
		_ = w.WriteField("language", lang)
	}
	if prompt != "" {
		_ = w.WriteField("prompt", prompt)
	}
	// Greedy decoding, and an output cap well above speech (about 6 tokens a
	// second): on windows with long silence Qwen3-ASR sometimes loops, and
	// one runaway transcript fills the agent's context.
	_ = w.WriteField("temperature", "0")
	_ = w.WriteField("max_completion_tokens", strconv.Itoa(MaxTokens(len(pcm16k))))
	if c.VerboseJSON {
		_ = w.WriteField("response_format", "verbose_json")
	}
	part, err := w.CreateFormFile("file", "utterance.wav")
	if err != nil {
		return nil, "", err
	}
	if err := WriteWAV(part, pcm16k, 16000); err != nil {
		return nil, "", err
	}
	if err := w.Close(); err != nil {
		return nil, "", err
	}
	return buf.Bytes(), w.FormDataContentType(), nil
}

// promptRefused holds, for the life of the process, each server and model
// that refused a request with a prompt and then answered it without one.
var promptRefused sync.Map // promptKey to struct{}

type promptKey struct{ baseURL, model string }

// PromptRefused reports whether the server at BaseURL refused Prompt for
// Model, so that no client in this process sends it a prompt any more.
func (c *OpenAI) PromptRefused() bool {
	_, refused := promptRefused.Load(promptKey{c.BaseURL, c.Model})
	return refused
}

// refusesPrompt reports whether err is a status that says the server would
// not take the request as it was sent, rather than that it failed to answer.
func refusesPrompt(err error) bool {
	var se *statusError
	if !errors.As(err, &se) {
		return false
	}
	return se.code == http.StatusBadRequest || se.code == http.StatusRequestEntityTooLarge || se.code == http.StatusUnprocessableEntity
}

// total is how long the whole call for n samples of 16 kHz audio may take,
// or 0 for no limit.
func (c *OpenAI) total(n int) time.Duration {
	if c.TotalTimeout <= 0 {
		return 0
	}
	per := c.TimeoutPerAudioSecond
	switch {
	case per == 0:
		per = DefaultTimeoutPerAudioSecond
	case per < 0:
		per = 0
	}
	return c.TotalTimeout + time.Duration(int64(per)*int64(n)/16000)
}

// wait is how long the request for n samples of 16 kHz audio may take, or
// 0 for no limit.
func (c *OpenAI) wait(n int) time.Duration {
	base := c.Timeout
	switch {
	case base == 0:
		base = DefaultTimeout
	case base < 0:
		return 0
	}
	per := c.TimeoutPerAudioSecond
	switch {
	case per == 0:
		per = DefaultTimeoutPerAudioSecond
	case per < 0:
		per = 0
	}
	return base + time.Duration(int64(per)*int64(n)/16000)
}

// send makes one request, given up after wait (no limit when wait is 0).
func (c *OpenAI) send(ctx context.Context, body []byte, contentType string, wait time.Duration) (Transcript, error) {
	rctx := ctx
	if wait > 0 {
		var cancel context.CancelFunc
		rctx, cancel = context.WithTimeoutCause(ctx, wait, ErrTimeout)
		defer cancel()
	}
	timedOut := func(err error) error {
		if wait > 0 && ctx.Err() == nil && context.Cause(rctx) == ErrTimeout {
			return fmt.Errorf("%w (%s)", ErrTimeout, wait)
		}
		return err
	}
	req, err := http.NewRequestWithContext(rctx, http.MethodPost, c.BaseURL+"/audio/transcriptions", bytes.NewReader(body))
	if err != nil {
		return Transcript{}, err
	}
	req.Header.Set("Content-Type", contentType)
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	resp, err := c.client().Do(req)
	if err != nil {
		return Transcript{}, timedOut(&connError{err: err})
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return Transcript{}, timedOut(&connError{err: fmt.Errorf("read: %w", err)})
	}
	if resp.StatusCode != http.StatusOK {
		// The body can echo audio-derived text, so only the status is reported.
		return Transcript{}, &statusError{code: resp.StatusCode}
	}
	// The plain and verbose answers both carry text; language and segment
	// scores are read when they are there, whichever format the server
	// chose to send.
	var out struct {
		Text     string    `json:"text"`
		Language string    `json:"language"`
		Segments []segment `json:"segments"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return Transcript{}, fmt.Errorf("stt: decode response")
	}
	tr := Transcript{Text: out.Text, Language: out.Language, Source: c.Name}
	if m, ok := weightedMean(out.Segments, func(s segment) *float64 { return s.AvgLogprob }); ok {
		conf := math.Exp(m)
		tr.Confidence = &conf
	}
	if m, ok := weightedMean(out.Segments, func(s segment) *float64 { return s.NoSpeechProb }); ok {
		tr.NoSpeechProb = &m
	}
	return tr, nil
}

// segment is the part of a verbose_json segment the scores come from.
type segment struct {
	Start        float64  `json:"start"`
	End          float64  `json:"end"`
	AvgLogprob   *float64 `json:"avg_logprob"`
	NoSpeechProb *float64 `json:"no_speech_prob"`
}

// weightedMean averages the value field picks from each segment that has
// one, weighted by the segment's length. When those segments have no
// length to go by, it is the plain average. ok is false when no segment has
// the value.
func weightedMean(segs []segment, field func(segment) *float64) (mean float64, ok bool) {
	var sum, weight, plain float64
	n := 0
	for _, s := range segs {
		v := field(s)
		if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
			continue
		}
		n++
		plain += *v
		if d := s.End - s.Start; d > 0 {
			sum += d * *v
			weight += d
		}
	}
	switch {
	case n == 0:
		return 0, false
	case weight > 0:
		return sum / weight, true
	}
	return plain / float64(n), true
}

// statusError is an answer other than 200 OK.
type statusError struct{ code int }

func (e *statusError) Error() string { return fmt.Sprintf("stt: status %d", e.code) }

// connError is a request whose connection failed before the whole answer
// came.
type connError struct{ err error }

func (e *connError) Error() string { return "stt: " + e.err.Error() }
func (e *connError) Unwrap() error { return e.err }

// retryable reports whether a failed request is worth sending again: it
// timed out, could not connect, or was answered 429 or 5xx. Other statuses
// and an unreadable answer are not. The caller checks its own context
// first: net/http's own timeouts also read as context.DeadlineExceeded.
func retryable(err error) bool {
	var se *statusError
	var ce *connError
	switch {
	case errors.Is(err, ErrTimeout):
		return true
	case errors.As(err, &se):
		return se.code == http.StatusTooManyRequests || se.code >= 500
	case errors.As(err, &ce):
		return true
	}
	return false
}

func (c *OpenAI) client() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return http.DefaultClient
}

// WriteWAV writes 16-bit mono PCM with a WAV header.
func WriteWAV(w io.Writer, pcm []int16, rate int) error {
	dataLen := uint32(len(pcm) * 2)
	hdr := []any{
		[4]byte{'R', 'I', 'F', 'F'}, 36 + dataLen, [4]byte{'W', 'A', 'V', 'E'},
		[4]byte{'f', 'm', 't', ' '}, uint32(16), uint16(1), uint16(1), uint32(rate), uint32(rate * 2), uint16(2), uint16(16),
		[4]byte{'d', 'a', 't', 'a'}, dataLen,
	}
	for _, v := range hdr {
		if err := binary.Write(w, binary.LittleEndian, v); err != nil {
			return err
		}
	}
	return binary.Write(w, binary.LittleEndian, pcm)
}
