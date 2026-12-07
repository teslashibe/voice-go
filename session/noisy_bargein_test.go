package session_test

import (
	"context"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
)

func TestDynamicWordGateRejectsBackgroundAndAllowsCaller(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text(longReply) })
		var gated atomic.Bool
		gated.Store(true)
		r.cfg.BargeIn.MinWords = 0
		r.cfg.BargeIn.RequireWords = gated.Load
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
		r.say(lvlNoise, 600*time.Millisecond)
		r.hush(time.Second)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("unrecognized background cleared playback %d times", n)
		}
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(time.Second)
		if n := len(r.line.Clears()); n != 1 {
			t.Fatalf("recognized caller did not interrupt, clears=%d", n)
		}
		r.line.Close()
		r.end()
	})
}

func TestDynamicWordGateRestoresVoiceOnlyInterruption(t *testing.T) {
	for _, gated := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text(longReply) })
			var require atomic.Bool
			require.Store(gated)
			r.cfg.BargeIn.MinWords = 0
			r.cfg.BargeIn.RequireWords = require.Load
			r.run()
			r.say(lvlChange, time.Second)
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
			// A successful speaker lock disables the check without rebuilding a call.
			require.Store(false)
			before := r.clock.Now()
			r.say(lvlNoise, 600*time.Millisecond)
			if n := len(r.line.Clears()); n != 1 {
				t.Fatalf("quiet/enrolled VAD path did not interrupt: %d", n)
			}
			if latency := r.line.Clears()[0].Sub(before); latency > session.DefaultMinVoice+100*time.Millisecond {
				t.Fatalf("VAD path slowed to %s", latency)
			}
			r.line.Close()
			r.end()
		})
	}
}

func TestApprovedFinalHintWarnsWithoutModelOrProtectedWelcomeCut(t *testing.T) {
	for _, tc := range []struct {
		name, hint          string
		protected, approved bool
	}{
		{"urgent over reply", "unverified_urgent", false, true},
		{"mixed urgent over reply", "mixed_urgent", false, true},
		{"generic overlap", "overlap", false, false},
		{"protected introduction", "unverified_urgent", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r := newRig(t, true, func(int, llm.Request) []llm.Event { return text(longReply) })
				r.cfg.BargeIn.MinWords = 0
				r.cfg.BargeIn.RequireWords = func() bool { return true }
				r.cfg.BargeIn.FixedReplyHints = []string{"unverified_urgent", "mixed_urgent"}
				r.cfg.STT = recoverySTT(func(ctx context.Context, p []int16, l string) (stt.Transcript, error) {
					tr, err := r.stt.Transcribe(ctx, p, l)
					if tr.Text == phrases[lvlStop] {
						return stt.Transcript{RecoveryHint: tc.hint}, nil
					}
					return tr, err
				})
				const warning = "If this is a medical emergency, call emergency services."
				r.cfg.FixedReply = func(tr stt.Transcript) string {
					if tr.RecoveryHint != "" {
						return warning
					}
					return ""
				}
				if tc.protected {
					r.cfg.FirstMessage = longReply
					r.cfg.FirstMessageInterruptible = false
				}
				r.run()
				if !tc.protected {
					r.say(lvlChange, time.Second)
					r.hush(800 * time.Millisecond)
				} else {
					r.hush(800 * time.Millisecond)
				}
				r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
				r.say(lvlStop, 600*time.Millisecond)
				r.hush(1500 * time.Millisecond)
				want := 0
				if tc.approved && !tc.protected {
					want = 1
				}
				if n := len(r.line.Clears()); n != want {
					t.Fatalf("clears=%d want%d", n, want)
				}
				if n := len(r.model.requests()); n != map[bool]int{true: 0, false: 1}[tc.protected] {
					t.Fatalf("hint reached model, calls=%d", n)
				}
				found := false
				for _, entry := range r.entries(session.EntryResume) {
					if entry.Text == warning {
						found = true
					}
				}
				// Playback marks are deliberately unacknowledged, so check queued audio too.
				if want == 1 && len(r.line.Queued()) <= 6 && !found {
					t.Fatal("approved warning was never queued")
				}
				if want == 1 {
					queued := r.line.Queued()
					if !r.line.Ack(queued[len(queued)-1]) {
						t.Fatal("warning playback could not be acknowledged")
					}
					synctest.Wait()
					heard := false
					for _, entry := range r.entries(session.EntryResume) {
						if entry.Heard && entry.Text == warning {
							heard = true
						}
					}
					if !heard {
						t.Fatal("approved warning was lost after the older job completed")
					}
				}
				r.line.Close()
				r.end()
			})
		})
	}
}
