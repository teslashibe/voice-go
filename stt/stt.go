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
	"mime/multipart"
	"net/http"
	"strconv"
	"time"
)

// Transcript is the text of one utterance.
type Transcript struct {
	Text string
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
// within the request timeout. Test with errors.Is.
var ErrTimeout = errors.New("stt: no answer in time")

// OpenAI calls an OpenAI-style /audio/transcriptions endpoint, as served by
// vLLM for Qwen3-ASR.
//
// Each request is given up when its whole answer takes longer than Timeout
// plus TimeoutPerAudioSecond for each second of audio, and a request that
// timed out, could not connect, or was answered 429 or 5xx is sent again,
// Retries times. The zero values give DefaultTimeout,
// DefaultTimeoutPerAudioSecond and DefaultRetries.
type OpenAI struct {
	BaseURL string // ends in /v1
	Model   string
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
}

var _ Transcriber = (*OpenAI)(nil)

// Transcribe sends the utterance as a 16 kHz mono WAV.
func (c *OpenAI) Transcribe(ctx context.Context, pcm16k []int16, lang string) (Transcript, error) {
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	_ = w.WriteField("model", c.Model)
	if lang != "" {
		_ = w.WriteField("language", lang)
	}
	// Greedy decoding, and an output cap well above speech (about 6 tokens a
	// second): on windows with long silence Qwen3-ASR sometimes loops, and
	// one runaway transcript fills the agent's context.
	_ = w.WriteField("temperature", "0")
	_ = w.WriteField("max_completion_tokens", strconv.Itoa(MaxTokens(len(pcm16k))))
	part, err := w.CreateFormFile("file", "utterance.wav")
	if err != nil {
		return Transcript{}, err
	}
	if err := WriteWAV(part, pcm16k, 16000); err != nil {
		return Transcript{}, err
	}
	if err := w.Close(); err != nil {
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
	for attempt := 0; ; attempt++ {
		tr, err := c.send(ctx, body.Bytes(), w.FormDataContentType(), wait)
		if err == nil || attempt >= retries || ctx.Err() != nil || !retryable(err) {
			return tr, err
		}
	}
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
	var out struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return Transcript{}, fmt.Errorf("stt: decode response")
	}
	return Transcript{Text: out.Text}, nil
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
