package tts

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/audio"
)

// DefaultHeaderTimeout is how long a Zonos3 request waits for the server to
// start answering, connecting included, unless Zonos3.HeaderTimeout says
// otherwise. A healthy server starts streaming well inside a second; one
// that hasn't in 3 s is usually stuck, and a second request answers sooner
// than waiting on.
const DefaultHeaderTimeout = 3 * time.Second

// ErrHeaderTimeout means a request was given up because the server had not
// started answering within the header timeout. Test with errors.Is.
var ErrHeaderTimeout = errors.New("tts: no response headers in time")

// zonosAttempts is how many requests one Speak may make: one retry, and
// only while none of the answer's audio has arrived.
const zonosAttempts = 2

// zonosRate is the rate ZONOS3-Mini streams at when the response's
// Content-Type does not say.
const zonosRate = 44100

// Zonos3 calls ZONOS3-Mini served by SGLang-Omni: /v1/audio/speech with a
// reference voice clip, streaming 16-bit PCM (44.1 kHz unless the
// response's Content-Type names another rate), resampled here to 24 kHz.
//
// A request whose answer has not started within HeaderTimeout, whose
// connection fails, which is answered 429 or 5xx, or whose stream breaks
// before any audio has arrived is sent once more. Once audio has started it
// is never sent again, so the caller never hears a sentence twice.
type Zonos3 struct {
	BaseURL string            // ends in /v1
	Voices  map[string]string // language code to a reference clip path on the server
	HTTP    *http.Client
	// APIKey, when set, is sent as a bearer token on every request, the
	// retry included, for hosted servers.
	APIKey string
	// HeaderTimeout is how long each request waits for the response
	// headers, from when it is sent. Once they arrive the wait is over, so a
	// long sentence still streams; bound the whole call with ctx. Zero uses
	// DefaultHeaderTimeout; a negative value waits as long as ctx allows.
	HeaderTimeout time.Duration
	// FirstAudioTimeout is how long one Speak call may take to yield its
	// first audio, from when Speak is called: connecting, the wait for
	// headers and the retry all count. A call that misses it is cancelled,
	// is not sent again, and fails with ErrFirstAudioTimeout, as Speak's
	// error when no answer had started and as the stream's error Chunk
	// otherwise. It does not bound the audio after the first. Zero or less
	// sets no limit beyond ctx.
	FirstAudioTimeout time.Duration
}

var _ Voice = (*Zonos3)(nil)

// Speak requests streamed PCM and yields 24 kHz chunks as they arrive. The
// first request, and its retry if it needs one, are made before Speak
// returns, so a refusal is Speak's error; a failure after that ends the
// channel with an error Chunk.
func (z *Zonos3) Speak(ctx context.Context, text, lang string) (<-chan Chunk, error) {
	clip, ok := z.Voices[lang]
	if !ok {
		return nil, fmt.Errorf("tts: no voice for language %q", lang)
	}
	body, _ := json.Marshal(map[string]any{
		"input": text, "references": []map[string]string{{"audio_path": clip}},
		"stream": true, "response_format": "pcm",
	})
	fa := awaitFirstAudio(ctx, z.FirstAudioTimeout)
	tries := 0
	resp, format, err := z.open(fa.ctx, body, &tries)
	if err != nil {
		if late := fa.expired(); late != nil && ctx.Err() == nil {
			err = late
		}
		fa.stop()
		return nil, err
	}
	out := make(chan Chunk, 8)
	go func() {
		defer close(out)
		defer fa.stop()
		send := func(c Chunk) bool {
			if len(c.PCM) > 0 && !fa.arrived() {
				return false // too late: the call ends with ErrFirstAudioTimeout
			}
			select {
			case out <- c:
				return true
			case <-ctx.Done():
				return false
			}
		}
		for {
			heard, err := readPCM(resp.Body, format, send)
			if err != nil && !heard && tries < zonosAttempts && fa.ctx.Err() == nil {
				// The stream broke before any audio: one more request.
				if resp, format, err = z.open(fa.ctx, body, &tries); err == nil {
					continue
				}
			}
			if late := fa.expired(); late != nil {
				err = late
			}
			if err != nil && ctx.Err() == nil {
				send(Chunk{Err: err})
			}
			return
		}
	}()
	return out, nil
}

// open sends the request, and sends it again while it fails in a way worth
// a retry and the attempts allow. tries counts the requests made.
func (z *Zonos3) open(ctx context.Context, body []byte, tries *int) (*http.Response, pcmFormat, error) {
	for {
		*tries++
		resp, f, err := z.request(ctx, body)
		if err == nil {
			return resp, f, nil
		}
		if *tries >= zonosAttempts || ctx.Err() != nil || !retryable(err) {
			return nil, pcmFormat{}, err
		}
	}
}

func (z *Zonos3) request(ctx context.Context, body []byte) (*http.Response, pcmFormat, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, z.BaseURL+"/audio/speech", bytes.NewReader(body))
	if err != nil {
		return nil, pcmFormat{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if z.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+z.APIKey)
	}
	hc := z.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	wait := z.HeaderTimeout
	if wait == 0 {
		wait = DefaultHeaderTimeout
	}
	resp, err := sendWithin(hc, req, wait)
	if err != nil {
		return nil, pcmFormat{}, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, pcmFormat{}, &statusError{code: resp.StatusCode}
	}
	f, err := answerFormat(resp.Header.Get("Content-Type"), pcmFormat{rate: zonosRate, channels: 1})
	if err != nil {
		resp.Body.Close()
		return nil, pcmFormat{}, err
	}
	return resp, f, nil
}

// sendWithin sends req and gives it up when the response headers have not
// come within wait (no limit when wait <= 0). The wait is a timer on the
// request's own context, stopped once the headers are in, so the body may
// take as long as the caller's context allows. It works with any client
// passed in, unlike http.Transport.ResponseHeaderTimeout.
func sendWithin(hc *http.Client, req *http.Request, wait time.Duration) (*http.Response, error) {
	if wait <= 0 {
		resp, err := hc.Do(req)
		if err != nil {
			return nil, fmt.Errorf("tts: %w", err)
		}
		return resp, nil
	}
	ctx, cancel := context.WithCancelCause(req.Context())
	timer := time.AfterFunc(wait, func() { cancel(ErrHeaderTimeout) })
	resp, err := hc.Do(req.WithContext(ctx))
	stopped := timer.Stop()
	if err != nil {
		timedOut := context.Cause(ctx) == ErrHeaderTimeout
		cancel(nil)
		if timedOut {
			return nil, fmt.Errorf("%w (%s)", ErrHeaderTimeout, wait)
		}
		return nil, fmt.Errorf("tts: %w", err)
	}
	if !stopped && context.Cause(ctx) == ErrHeaderTimeout {
		// The timer fired just as the headers came: the body is cut off.
		resp.Body.Close()
		cancel(nil)
		return nil, fmt.Errorf("%w (%s)", ErrHeaderTimeout, wait)
	}
	resp.Body = cancelOnClose{ReadCloser: resp.Body, cancel: cancel}
	return resp, nil
}

// cancelOnClose ends the request's context when its body is closed.
type cancelOnClose struct {
	io.ReadCloser
	cancel context.CancelCauseFunc
}

func (b cancelOnClose) Close() error {
	err := b.ReadCloser.Close()
	b.cancel(nil)
	return err
}

// statusError is an answer other than 200 OK. Only the status is kept: the
// body can echo the text.
type statusError struct{ code int }

func (e *statusError) Error() string { return fmt.Sprintf("tts: status %d", e.code) }

// formatError is an answer that is not raw PCM.
type formatError struct{ msg string }

func (e *formatError) Error() string { return "tts: " + e.msg }

// retryable reports whether a failed request is worth one more try: no
// headers in time, a failed connection or broken stream, or 429 or 5xx. A
// refusal and an answer in another format are not. The caller checks its
// own context first: net/http's own timeouts also read as
// context.DeadlineExceeded.
func retryable(err error) bool {
	var se *statusError
	var fe *formatError
	switch {
	case errors.Is(err, ErrHeaderTimeout):
		return true
	case errors.As(err, &se):
		return se.code == http.StatusTooManyRequests || se.code >= 500
	case errors.As(err, &fe):
		return false
	}
	return true
}

// pcmFormat is the shape of the raw 16-bit little-endian PCM in an answer.
type pcmFormat struct {
	rate, channels int
}

// answerFormat reads the PCM format a Content-Type names. audio/pcm may
// carry rate and channels parameters (audio/pcm;rate=24000;channels=1);
// whatever it leaves out, and a missing or generic type such as
// application/octet-stream, keeps fallback. Any other audio type is
// encoded sound, not raw PCM, and is refused.
func answerFormat(contentType string, fallback pcmFormat) (pcmFormat, error) {
	if contentType == "" {
		return fallback, nil
	}
	mt, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return fallback, nil
	}
	if mt != "audio/pcm" {
		if strings.HasPrefix(mt, "audio/") {
			return pcmFormat{}, &formatError{msg: fmt.Sprintf("server sent %s, not raw PCM", mt)}
		}
		return fallback, nil
	}
	f := fallback
	for name, into := range map[string]*int{"rate": &f.rate, "channels": &f.channels} {
		v, ok := params[name]
		if !ok {
			continue
		}
		n, err := strconv.Atoi(v)
		if err != nil || n <= 0 {
			return pcmFormat{}, &formatError{msg: fmt.Sprintf("unreadable %s %q in Content-Type", name, v)}
		}
		*into = n
	}
	return f, nil
}

// readPCM reads body to its end, mixes it to mono, resamples it to
// SampleRate with one Resampler for the whole answer, and passes it to send
// in pieces as it arrives. heard reports whether any audio arrived. It
// closes body.
func readPCM(body io.ReadCloser, f pcmFormat, send func(Chunk) bool) (heard bool, err error) {
	defer body.Close()
	rs := audio.NewResampler(f.rate, SampleRate)
	frame := 2 * f.channels
	buf := make([]byte, max(f.rate/5, 1)*frame) // 200 ms
	var carry []byte                            // part of a frame left between reads
	for {
		n, rerr := body.Read(buf)
		if n > 0 {
			heard = true
			data := append(carry, buf[:n]...)
			whole := len(data) - len(data)%frame
			pcm := decodeMono(data[:whole], f.channels)
			carry = append([]byte(nil), data[whole:]...)
			if out := rs.Process(pcm); len(out) > 0 && !send(Chunk{PCM: out}) {
				return heard, context.Canceled
			}
		}
		if rerr == io.EOF {
			if out := rs.Flush(); len(out) > 0 && !send(Chunk{PCM: out}) {
				return heard, context.Canceled
			}
			return heard, nil
		}
		if rerr != nil {
			return heard, fmt.Errorf("tts: read: %w", rerr)
		}
	}
}

// decodeMono turns little-endian 16-bit frames of the given channel count
// into mono samples, averaging the channels.
func decodeMono(b []byte, channels int) []int16 {
	n := len(b) / (2 * channels)
	out := make([]int16, n)
	for i := range out {
		var sum int
		for c := 0; c < channels; c++ {
			sum += int(int16(binary.LittleEndian.Uint16(b[(i*channels+c)*2:])))
		}
		out[i] = int16(sum / channels)
	}
	return out
}
