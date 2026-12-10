// Package tts turns the agent's text into audio, streamed as it is made.
package tts

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// SampleRate is the rate of the PCM a Voice yields.
const SampleRate = 24000

// Chunk is one piece of audio, or the error that ended the stream.
type Chunk struct {
	PCM []int16 // 24 kHz mono
	Err error
}

// Voice streams speech for one piece of text.
type Voice interface {
	Speak(ctx context.Context, text, lang string) (<-chan Chunk, error)
}

// Kokoro calls Kokoro-FastAPI's OpenAI-style /audio/speech with raw PCM out.
type Kokoro struct {
	BaseURL string            // ends in /v1
	Voices  map[string]string // language code to Kokoro voice, e.g. "en": "af_heart"
	// Model is the model name sent to the server; empty means "kokoro". A
	// hosted OpenAI-style server takes its own name, such as
	// "hexgrad/kokoro-82m".
	Model string
	// APIKey, when set, is sent as a bearer token, for hosted servers.
	APIKey string
	HTTP   *http.Client
	// HeaderTimeout is how long the request waits for the response headers,
	// connecting included, whichever client HTTP is. Once they arrive the
	// wait is over, so a long sentence still streams. A request that misses
	// it is given up and Speak returns ErrHeaderTimeout. Zero uses
	// DefaultKokoroHeaderTimeout; a negative value waits as long as ctx
	// allows.
	HeaderTimeout time.Duration
	// FirstAudioTimeout is how long one Speak call may take to yield its
	// first audio, from when Speak is called: connecting and the wait for
	// headers count. A call that misses it is cancelled and fails with
	// ErrFirstAudioTimeout, as Speak's error when the answer had not
	// started and as the stream's error Chunk otherwise. It does not bound
	// the audio after the first. Zero or less sets no limit beyond ctx.
	FirstAudioTimeout time.Duration
}

// DefaultKokoroHeaderTimeout is how long a Kokoro request waits for the
// server to start answering, connecting included, unless
// Kokoro.HeaderTimeout says otherwise. Kokoro makes one request and never
// sends it again, and some OpenAI-style servers send their headers only once
// the audio is ready, so this is not a cue to try again, as
// DefaultHeaderTimeout is for Zonos3: it ends a request to a server that has
// stopped answering, and is well above what a working server takes.
const DefaultKokoroHeaderTimeout = 10 * time.Second

var _ Voice = (*Kokoro)(nil)

// headerWait is how long the request waits for the response headers, or 0
// for no limit.
func (k *Kokoro) headerWait() time.Duration {
	switch {
	case k.HeaderTimeout == 0:
		return DefaultKokoroHeaderTimeout
	case k.HeaderTimeout < 0:
		return 0
	}
	return k.HeaderTimeout
}

// Speak requests streamed 16-bit PCM and yields it in chunks as it arrives.
func (k *Kokoro) Speak(ctx context.Context, text, lang string) (<-chan Chunk, error) {
	voice, ok := k.Voices[lang]
	if !ok {
		return nil, fmt.Errorf("tts: no voice for language %q", lang)
	}
	model := k.Model
	if model == "" {
		model = "kokoro"
	}
	body, _ := json.Marshal(map[string]any{
		"model": model, "input": text, "voice": voice,
		"response_format": "pcm", "stream": true,
	})
	fa := awaitFirstAudio(ctx, k.FirstAudioTimeout)
	req, err := http.NewRequestWithContext(fa.ctx, http.MethodPost, k.BaseURL+"/audio/speech", bytes.NewReader(body))
	if err != nil {
		fa.stop()
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if k.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+k.APIKey)
	}
	hc := k.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	resp, err := sendWithin(hc, req, k.headerWait())
	if err != nil {
		if late := fa.expired(); late != nil && ctx.Err() == nil {
			err = late
		}
		fa.stop()
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		fa.stop()
		return nil, fmt.Errorf("tts: status %d", resp.StatusCode)
	}
	out := make(chan Chunk, 8)
	go func() {
		defer close(out)
		defer fa.stop()
		defer resp.Body.Close()
		fail := func(err error) {
			if ctx.Err() != nil {
				return
			}
			select {
			case out <- Chunk{Err: err}:
			case <-ctx.Done():
			}
		}
		buf := make([]byte, 9600) // 200 ms at 24 kHz
		var carry []byte          // an odd byte left between reads
		for {
			n, err := resp.Body.Read(buf)
			if n > 0 {
				data := append(carry, buf[:n]...)
				even := len(data) &^ 1
				pcm := make([]int16, even/2)
				binary.Read(bytes.NewReader(data[:even]), binary.LittleEndian, pcm)
				carry = append([]byte(nil), data[even:]...)
				if len(pcm) > 0 && !fa.arrived() {
					if late := fa.expired(); late != nil {
						fail(late)
					}
					return
				}
				select {
				case out <- Chunk{PCM: pcm}:
				case <-ctx.Done():
					return
				}
			}
			if err == io.EOF {
				return
			}
			if err != nil {
				if late := fa.expired(); late != nil {
					fail(late)
				} else {
					fail(fmt.Errorf("tts: read: %w", err))
				}
				return
			}
		}
	}()
	return out, nil
}
