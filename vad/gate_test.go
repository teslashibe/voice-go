package vad

import (
	"errors"
	"testing"
)

// fixedDetector scores every frame with prob and counts what it was asked.
type fixedDetector struct {
	prob          float32
	err           error
	calls, resets int
	closed        bool
}

func (d *fixedDetector) Prob([]float32) (float32, error) { d.calls++; return d.prob, d.err }
func (d *fixedDetector) Reset()                          { d.resets++ }
func (d *fixedDetector) Close() error                    { d.closed = true; return nil }

// level is a frame whose RMS is v: a square wave of height v.
func level(v float32) []float32 {
	f := make([]float32, FrameSamples)
	for i := range f {
		f[i] = v
		if i%2 == 1 {
			f[i] = -v
		}
	}
	return f
}

func TestLoudnessGateZerosQuietFrames(t *testing.T) {
	inner := &fixedDetector{prob: 0.9}
	g := NewLoudnessGate(inner, 0.01)
	for _, c := range []struct {
		rms  float32
		want float32
	}{{0, 0}, {0.005, 0}, {0.0099, 0}, {0.0101, 0.9}, {0.2, 0.9}} {
		p, err := g.Prob(level(c.rms))
		if err != nil || p != c.want {
			t.Fatalf("rms %v: score %v err %v, want %v", c.rms, p, err, c.want)
		}
	}
	// Quiet frames still reach the inner detector, so its state stays whole.
	if inner.calls != 5 {
		t.Fatalf("inner detector saw %d frames, want 5", inner.calls)
	}
}

func TestLoudnessGateZeroLevelPassesEverything(t *testing.T) {
	inner := &fixedDetector{prob: 0.7}
	g := &LoudnessGate{Detector: inner}
	if p, err := g.Prob(level(0)); err != nil || p != 0.7 {
		t.Fatalf("score %v err %v with no gate", p, err)
	}
}

func TestLoudnessGatePassesErrorsResetAndClose(t *testing.T) {
	boom := errors.New("boom")
	inner := &fixedDetector{err: boom}
	g := NewLoudnessGate(inner, 0.01)
	if _, err := g.Prob(level(0)); !errors.Is(err, boom) {
		t.Fatalf("err %v", err)
	}
	g.Reset()
	if err := g.Close(); err != nil || inner.resets != 1 || !inner.closed {
		t.Fatalf("close err %v, resets %d, closed %v", err, inner.resets, inner.closed)
	}
}
