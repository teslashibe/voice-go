package vad

import (
	"testing"
	"time"
)

func frames(d time.Duration) int { return int(d / FrameDuration) }

func run(e *Endpointer, probs []float32) []Event {
	var out []Event
	for _, p := range probs {
		if ev := e.Push(p); ev.Kind != None {
			out = append(out, ev)
		}
	}
	return out
}

func seq(parts ...struct {
	p float32
	d time.Duration
}) []float32 {
	var out []float32
	for _, part := range parts {
		for i := 0; i < frames(part.d); i++ {
			out = append(out, part.p)
		}
	}
	return out
}

type span = struct {
	p float32
	d time.Duration
}

var cfg = EndpointerConfig{Threshold: 0.5, MinSpeech: 256 * time.Millisecond, Silence: 512 * time.Millisecond}

func TestOneTurn(t *testing.T) {
	probs := seq(span{0.05, 320 * time.Millisecond}, span{0.9, 960 * time.Millisecond}, span{0.05, 800 * time.Millisecond})
	evs := run(NewEndpointer(cfg), probs)
	if len(evs) != 2 || evs[0].Kind != SpeechStart || evs[1].Kind != TurnEnd {
		t.Fatalf("events %+v", evs)
	}
	if evs[0].At != 320*time.Millisecond {
		t.Fatalf("speech started at %v, want 320ms", evs[0].At)
	}
	if evs[1].SpeechEnd != 1280*time.Millisecond {
		t.Fatalf("speech ended at %v, want 1.28s", evs[1].SpeechEnd)
	}
	if got := evs[1].At - evs[1].SpeechEnd; got != 512*time.Millisecond {
		t.Fatalf("turn ended %v after speech, want 512ms", got)
	}
}

func TestShortBurstIsNotATurn(t *testing.T) {
	probs := seq(span{0.9, 128 * time.Millisecond}, span{0.05, time.Second})
	if evs := run(NewEndpointer(cfg), probs); len(evs) != 0 {
		t.Fatalf("a 128ms burst produced %+v", evs)
	}
}

func TestPauseShorterThanSilenceKeepsTheTurn(t *testing.T) {
	probs := seq(span{0.9, 640 * time.Millisecond}, span{0.05, 320 * time.Millisecond}, span{0.9, 640 * time.Millisecond}, span{0.05, 640 * time.Millisecond})
	evs := run(NewEndpointer(cfg), probs)
	if len(evs) != 2 || evs[1].Kind != TurnEnd || evs[1].SpeechEnd != 1600*time.Millisecond {
		t.Fatalf("events %+v", evs)
	}
}

func TestUncertainFramesKeepTheCurrentState(t *testing.T) {
	// 0.4 sits between the thresholds (0.35 and 0.5), so it continues speech.
	probs := seq(span{0.9, 320 * time.Millisecond}, span{0.4, 640 * time.Millisecond}, span{0.05, 640 * time.Millisecond})
	evs := run(NewEndpointer(cfg), probs)
	if len(evs) != 2 || evs[1].SpeechEnd != 960*time.Millisecond {
		t.Fatalf("events %+v", evs)
	}
}

func TestTwoTurns(t *testing.T) {
	probs := seq(span{0.9, 320 * time.Millisecond}, span{0.05, 640 * time.Millisecond}, span{0.9, 320 * time.Millisecond}, span{0.05, 640 * time.Millisecond})
	evs := run(NewEndpointer(cfg), probs)
	if len(evs) != 4 || evs[2].Kind != SpeechStart || evs[3].Kind != TurnEnd {
		t.Fatalf("events %+v", evs)
	}
}
