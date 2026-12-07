package session_test

import (
	"context"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
)

type recoverySTT func(context.Context, []int16, string) (stt.Transcript, error)

func (f recoverySTT) Transcribe(ctx context.Context, a []int16, l string) (stt.Transcript, error) {
	return f(ctx, a, l)
}

func TestOpeningSuffixWaitsForConfirmedPrefix(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { t.Fatal("unexpected model call"); return nil })
		r.cfg.FirstMessage = "First. Second."
		chosen := 0
		r.cfg.FirstMessageSuffix = func() string { chosen++; return "Ready?" }
		r.run()
		r.hush(time.Second)
		r.waitFor("prefix queued", func() bool { return len(r.line.Queued()) == 2 })
		q := r.line.Queued()
		r.line.Ack(q[0])
		synctest.Wait()
		if chosen != 0 {
			t.Fatal("chose suffix early")
		}
		r.line.Ack(q[1])
		synctest.Wait()
		if chosen != 1 || len(r.line.Queued()) != 3 {
			t.Fatalf("suffix choices %d, marks %v", chosen, r.line.Queued())
		}
		r.line.Ack(r.line.Queued()[2])
		synctest.Wait()
		got := r.entries(session.EntryFirst)
		if len(got) != 3 || !got[2].Heard || got[2].Text != "Ready?" {
			t.Fatalf("heard %v", got)
		}
		r.line.Close()
		r.end()
	})
}

func TestFixedRecoveryNoModelAndCallerCanInterrupt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("Answer.") })
		r.cfg.STT = recoverySTT(func(ctx context.Context, p []int16, l string) (stt.Transcript, error) {
			tr, err := r.stt.Transcribe(ctx, p, l)
			if tr.Text == phrases[lvlChange] {
				return stt.Transcript{RecoveryHint: "unclear"}, nil
			}
			return tr, err
		})
		r.cfg.FixedReply = func(tr stt.Transcript) string {
			if tr.RecoveryHint != "" {
				return "Please repeat. Take your time."
			}
			return ""
		}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(850 * time.Millisecond)
		r.waitFor("recovery playback", func() bool { return len(r.line.Queued()) == 2 })
		if len(r.model.requests()) != 0 {
			t.Fatal("discard reached model")
		}
		r.line.Ack(r.line.Queued()[0])
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(time.Second)
		r.waitFor("real reply", func() bool { return len(r.model.requests()) == 1 })
		if len(r.line.Clears()) != 1 {
			t.Fatal("caller could not interrupt")
		}
		for _, m := range r.model.requests()[0].Messages {
			if m.Role == "user" && m.Content == phrases[lvlChange] {
				t.Fatal("discard in history")
			}
		}
		r.line.Close()
		r.end()
	})
}

func TestContinuousSpeechProbeDoesNotNeedSilence(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Answer.") })
		r.cfg.LongSpeechAfter = time.Second
		r.cfg.LongSpeechProbe = func(context.Context, []int16) stt.Transcript { return stt.Transcript{RecoveryHint: "overlap"} }
		r.cfg.FixedReply = func(tr stt.Transcript) string {
			if tr.RecoveryHint == "overlap" {
				return "Could you repeat?"
			}
			return ""
		}
		r.run()
		r.say(lvlChange, 1250*time.Millisecond)
		r.waitFor("prompt during continuous speech", func() bool { return r.voice.count() > 0 })
		if len(r.model.requests()) != 0 {
			t.Fatal("speculative audio reached model")
		}
		r.line.Close()
		r.end()
	})
}

func TestStoredLineKeepsIndependentShortChunks(t *testing.T) {
	cache := session.NewLineCache(&fakeVoice{})
	pcm := make([]int16, 2400)
	pcm[0] = 713
	cache.Store("Ready?", "en", pcm)
	pcm[0] = 0
	if d, ok := cache.Duration("Ready?", "en"); !ok || d != 100*time.Millisecond {
		t.Fatalf("duration %v", d)
	}
	ch, err := cache.Speak(context.Background(), "Ready?", "en")
	if err != nil {
		t.Fatal(err)
	}
	first := <-ch
	if first.PCM[0] != 713 || len(first.PCM) > 960 {
		t.Fatalf("first chunk length %d", len(first.PCM))
	}
}
