package session

import (
	"context"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
)

// LineCache is a tts.Voice for fixed lines: each text is synthesized once
// per language and replayed from memory after that. It is safe for
// concurrent use and can be shared by every call on the same Voice.
type LineCache struct {
	voice tts.Voice

	mu    sync.Mutex
	lines map[cacheKey][][]int16
}

type cacheKey struct{ text, lang string }

var _ tts.Voice = (*LineCache)(nil)

// NewLineCache returns an empty cache in front of voice.
func NewLineCache(voice tts.Voice) *LineCache {
	return &LineCache{voice: voice, lines: map[cacheKey][][]int16{}}
}

func (c *LineCache) wraps(v tts.Voice) bool {
	defer func() { recover() }() // voices that aren't comparable can't be checked
	return c.voice == v
}

// Store seeds a fixed sentence with verified mono PCM at tts.SampleRate.
// Copy it into short chunks so playback remains interruptible.
func (c *LineCache) Store(text, lang string, pcm []int16) {
	if text == "" || len(pcm) == 0 {
		return
	}
	samples := append([]int16(nil), pcm...)
	var chunks [][]int16
	for len(samples) > 0 {
		n := min(len(samples), tts.SampleRate/25)
		chunks = append(chunks, samples[:n:n])
		samples = samples[n:]
	}
	c.mu.Lock()
	c.lines[cacheKey{text, lang}] = chunks
	c.mu.Unlock()
}

// Has reports whether text is cached for lang.
func (c *LineCache) Has(text, lang string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	_, ok := c.lines[cacheKey{text, lang}]
	return ok
}

// Duration reports how long text's cached audio for lang plays, and false
// when it isn't cached.
func (c *LineCache) Duration(text, lang string) (time.Duration, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	chunks, ok := c.lines[cacheKey{text, lang}]
	if !ok {
		return 0, false
	}
	n := 0
	for _, pcm := range chunks {
		n += len(pcm)
	}
	return time.Duration(n) * time.Second / tts.SampleRate, true
}

// Speak replays text from memory, or synthesizes it, streaming the audio as
// it comes and keeping it once the voice finishes cleanly.
func (c *LineCache) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	key := cacheKey{text, lang}
	c.mu.Lock()
	chunks, ok := c.lines[key]
	c.mu.Unlock()
	if ok {
		out := make(chan tts.Chunk, len(chunks))
		for _, pcm := range chunks {
			out <- tts.Chunk{PCM: pcm}
		}
		close(out)
		return out, nil
	}
	in, err := c.voice.Speak(ctx, text, lang)
	if err != nil {
		return nil, err
	}
	out := make(chan tts.Chunk, 8)
	go func() {
		defer close(out)
		var got [][]int16
		clean := true
		for ch := range in {
			if ch.Err != nil {
				clean = false
			} else if len(ch.PCM) > 0 {
				got = append(got, append([]int16(nil), ch.PCM...))
			}
			select {
			case out <- ch:
			case <-ctx.Done():
				clean = false
				for range in {
				}
				return
			}
		}
		if clean && ctx.Err() == nil && len(got) > 0 {
			c.mu.Lock()
			c.lines[key] = got
			c.mu.Unlock()
		}
	}()
	return out, nil
}

// Warm synthesizes every sentence of lines that isn't cached yet. Lines are
// split into sentences the way the session speaks them.
func (c *LineCache) Warm(ctx context.Context, lang string, lines ...string) error {
	for _, l := range lines {
		for _, s := range turn.SplitSentences(l) {
			if c.Has(s, lang) {
				continue
			}
			ch, err := c.Speak(ctx, s, lang)
			if err != nil {
				return err
			}
			for chunk := range ch {
				if chunk.Err != nil {
					err = chunk.Err
				}
			}
			if err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}
