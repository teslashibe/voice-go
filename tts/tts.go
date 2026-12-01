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
}

var _ Voice = (*Kokoro)(nil)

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
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, k.BaseURL+"/audio/speech", bytes.NewReader(body))
	if err != nil {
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
	resp, err := hc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("tts: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("tts: status %d", resp.StatusCode)
	}
	out := make(chan Chunk, 8)
	go func() {
		defer close(out)
		defer resp.Body.Close()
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
				if ctx.Err() == nil {
					select {
					case out <- Chunk{Err: fmt.Errorf("tts: read: %w", err)}:
					case <-ctx.Done():
					}
				}
				return
			}
		}
	}()
	return out, nil
}
