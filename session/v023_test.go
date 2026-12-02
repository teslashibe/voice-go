package session_test

import (
	"context"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/session/testline"
	"github.com/teslashibe/voice-go/stt"
)

// slowSTT answers after d on the session's clock, like a real transcriber.
type slowSTT struct {
	inner stt.Transcriber
	clock *testline.Clock
	d     time.Duration
}

func (s *slowSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	if s.d > 0 {
		done := make(chan struct{})
		s.clock.AfterFunc(s.d, func() { close(done) })
		select {
		case <-done:
		case <-ctx.Done():
			return stt.Transcript{}, ctx.Err()
		}
	}
	return s.inner.Transcribe(ctx, pcm, lang)
}

// TestTurnCheckAskedAtIsWhenThePauseWasMeasured checks that AskedAt marks the
// instant Pause was measured, so AskedAt - Pause is the end of speech however
// long transcription takes, while the hook's own clock has moved on by then.
func TestTurnCheckAskedAtIsWhenThePauseWasMeasured(t *testing.T) {
	type seen struct {
		speechEnd time.Time     // AskedAt - Pause
		lag       time.Duration // hook's clock - AskedAt
	}
	run := func(t *testing.T, delay time.Duration) seen {
		var got seen
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
			r.cfg.STT = &slowSTT{inner: r.cfg.STT, clock: r.clock, d: delay}
			r.cfg.EndOfTurnCheckPause = 200 * time.Millisecond
			var mu sync.Mutex
			asked := false
			r.cfg.EndOfTurnCheck = func(_ context.Context, c session.TurnCheck) session.TurnDecision {
				mu.Lock()
				defer mu.Unlock()
				if !asked {
					asked = true
					if c.AskedAt.IsZero() {
						t.Error("AskedAt is zero")
					}
					got = seen{c.AskedAt.Add(-c.Pause), r.clock.Now().Sub(c.AskedAt)}
				}
				return session.TurnWait
			}
			r.run()
			r.say(lvlChange, time.Second)
			r.hush(2 * time.Second)
			mu.Lock()
			if !asked {
				t.Error("the check was never asked")
			}
			mu.Unlock()
			r.line.Close()
			r.end()
		})
		return got
	}
	fast := run(t, 0)
	slow := run(t, 75*time.Millisecond)
	if fast.lag != 0 {
		t.Fatalf("with an instant transcriber the hook ran %v after AskedAt, want 0", fast.lag)
	}
	if slow.lag < 75*time.Millisecond {
		t.Fatalf("with a 75 ms transcriber the hook ran %v after AskedAt, want at least 75 ms", slow.lag)
	}
	if d := slow.speechEnd.Sub(fast.speechEnd); d < -20*time.Millisecond || d > 20*time.Millisecond {
		t.Fatalf("AskedAt - Pause moved by %v when transcription took 75 ms; it should mark the same end of speech", d)
	}
}
