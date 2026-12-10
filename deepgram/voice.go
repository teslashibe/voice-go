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
	"sync"
	"time"

	"github.com/teslashibe/voice-go/tts"
)

// Voice speaks with Deepgram's Flux text to speech (POST /v2/speak). It is
// a tts.Voice: one request per piece of text, with the audio read from the
// response as Deepgram makes it, so the first audio is passed on before
// the sentence is finished.
//
// These are Deepgram's stock voices. The audio is asked for as raw 24 kHz
// 16-bit PCM, the rate a tts.Voice yields, and every request carries
// mip_opt_out=true.
type Voice struct {
	// APIKey is the Deepgram key. It is sent only as the Authorization
	// header and appears in no error.
	APIKey Key
	// BaseURL is DefaultBaseURL when empty.
	BaseURL string
	// Voices maps a language code to a Flux voice model, such as "en" to
	// "flux-sienna-en". A voice speaks one language.
	Voices map[string]string
	// Model is the voice for a language Voices does not name. With neither,
	// Speak fails for that language.
	Model string
	// Speed is the speaking rate, 0.5 to 1.5; zero leaves Deepgram's own (1).
	Speed float64
	// FirstAudioTimeout is how long one Speak call may take to yield its
	// first audio, connecting included. A call that misses it is cancelled
	// and fails with tts.ErrFirstAudioTimeout. Zero or less sets no limit
	// beyond the context.
	FirstAudioTimeout time.Duration
	// HTTP, when nil, is a client that follows no redirect. One given here
	// should follow none either: a redirect would carry the text and the
	// key to another host.
	HTTP *http.Client
}

var _ tts.Voice = (*Voice)(nil)

func (v *Voice) model(lang string) string {
	if m := v.Voices[lang]; m != "" {
		return m
	}
	return v.Model
}

// Validate reports a setting Deepgram would refuse.
func (v *Voice) Validate() error {
	if v.APIKey == "" {
		return ErrNoKey
	}
	if v.Model == "" && len(v.Voices) == 0 {
		return errors.New("deepgram: no voice model")
	}
	for _, m := range append([]string{v.Model}, values(v.Voices)...) {
		if m != "" && !strings.HasPrefix(m, "flux-") {
			return fmt.Errorf("deepgram: %q is not a Flux voice", m)
		}
	}
	_, err := v.speakURL("flux-x-en")
	return err
}

func values(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for _, v := range m {
		out = append(out, v)
	}
	return out
}

func (v *Voice) speakURL(model string) (string, error) {
	u, err := baseURL(v.BaseURL, "https")
	if err != nil {
		return "", err
	}
	if v.Speed != 0 && (v.Speed < 0.5 || v.Speed > 1.5) {
		return "", errors.New("deepgram: voice speed outside 0.5 to 1.5")
	}
	u.Path += "/v2/speak"
	q := u.Query()
	q.Set("model", model)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", "24000")
	q.Set("container", "none")
	if v.Speed != 0 && v.Speed != 1 {
		q.Set("speed", formatFloat(v.Speed))
	}
	optOut(q)
	u.RawQuery = q.Encode()
	return u.String(), nil
}

// plainText takes out the characters Deepgram reads as inline controls
// (a pause or a pronunciation written in braces), so that a reply which
// happens to hold them is spoken, not refused.
func plainText(text string) string {
	return strings.TrimSpace(strings.Map(func(r rune) rune {
		switch r {
		case '{', '}', '\\':
			return ' '
		}
		return r
	}, text))
}

// Speak asks for the text as speech and yields the audio as it arrives. An
// error never holds the text, the response body or the key.
func (v *Voice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	if v.APIKey == "" {
		return nil, ErrNoKey
	}
	model := v.model(lang)
	if model == "" {
		return nil, fmt.Errorf("deepgram: no voice for language %q", lang)
	}
	target, err := v.speakURL(model)
	if err != nil {
		return nil, err
	}
	body, _ := json.Marshal(map[string]string{"text": plainText(text)})

	rctx, cancel := context.WithCancel(ctx)
	var (
		mu      sync.Mutex
		arrived bool
		late    bool
	)
	var timer *time.Timer
	if v.FirstAudioTimeout > 0 {
		timer = time.AfterFunc(v.FirstAudioTimeout, func() {
			mu.Lock()
			if !arrived {
				late = true
				cancel()
			}
			mu.Unlock()
		})
	}
	stop := func() {
		if timer != nil {
			timer.Stop()
		}
		cancel()
	}
	// firstAudio marks the first audio as here; false if the limit already passed.
	firstAudio := func() bool {
		mu.Lock()
		defer mu.Unlock()
		if late {
			return false
		}
		arrived = true
		return true
	}
	wasLate := func() bool {
		mu.Lock()
		defer mu.Unlock()
		return late
	}

	req, err := http.NewRequestWithContext(rctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		stop()
		return nil, errors.New("deepgram: bad request")
	}
	authorize(req.Header, v.APIKey)
	req.Header.Set("Content-Type", "application/json")
	client := v.HTTP
	if client == nil {
		client = direct
	}
	resp, err := client.Do(req)
	if err != nil {
		stop()
		if wasLate() && ctx.Err() == nil {
			return nil, tts.ErrFirstAudioTimeout
		}
		return nil, requestError("speech", ctx, err)
	}
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
		resp.Body.Close()
		stop()
		return nil, &StatusError{Code: resp.StatusCode}
	}
	out := make(chan tts.Chunk, 8)
	go func() {
		defer close(out)
		defer stop()
		defer resp.Body.Close()
		fail := func(err error) {
			if ctx.Err() != nil {
				return
			}
			select {
			case out <- tts.Chunk{Err: err}:
			case <-ctx.Done():
			}
		}
		buf := make([]byte, 4800) // 100 ms at 24 kHz
		var carry []byte          // an odd byte left between reads
		first := true
		for {
			n, err := resp.Body.Read(buf)
			if n > 0 {
				data := append(carry, buf[:n]...)
				even := len(data) &^ 1
				pcm := make([]int16, even/2)
				for i := range pcm {
					pcm[i] = int16(uint16(data[2*i]) | uint16(data[2*i+1])<<8)
				}
				carry = append([]byte(nil), data[even:]...)
				if len(pcm) > 0 {
					if first && !firstAudio() {
						fail(tts.ErrFirstAudioTimeout)
						return
					}
					first = false
					select {
					case out <- tts.Chunk{PCM: pcm}:
					case <-ctx.Done():
						return
					}
				}
			}
			if err == io.EOF {
				return
			}
			if err != nil {
				if wasLate() {
					fail(tts.ErrFirstAudioTimeout)
				} else {
					fail(errors.New("deepgram: speech cut off"))
				}
				return
			}
		}
	}()
	return out, nil
}
