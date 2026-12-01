package vad

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

// noise is white noise with the given RMS level.
func noise(rng *rand.Rand, level float64, d time.Duration) []float32 {
	out := make([]float32, int(d.Seconds()*16000))
	for i := range out {
		out[i] = float32(level * rng.NormFloat64())
	}
	return out
}

// toneOver is a 220 Hz tone with the given RMS level, added to bed.
func toneOver(bed []float32, level float64) []float32 {
	out := make([]float32, len(bed))
	for i := range out {
		out[i] = bed[i] + float32(level*math.Sqrt2*math.Sin(2*math.Pi*220*float64(i)/16000))
	}
	return out
}

func scores(t *testing.T, d Detector, pcm []float32) []float32 {
	t.Helper()
	var out []float32
	for i := 0; i+FrameSamples <= len(pcm); i += FrameSamples {
		p, err := d.Prob(pcm[i : i+FrameSamples])
		if err != nil {
			t.Fatal(err)
		}
		if p < 0 || p > 1 {
			t.Fatalf("score %v outside [0, 1]", p)
		}
		out = append(out, p)
	}
	return out
}

func TestRMSFindsToneBurstsInNoise(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	var pcm []float32
	pcm = append(pcm, noise(rng, 0.003, time.Second)...)
	pcm = append(pcm, toneOver(noise(rng, 0.003, 960*time.Millisecond), 0.08)...)
	pcm = append(pcm, noise(rng, 0.003, time.Second)...)
	pcm = append(pcm, toneOver(noise(rng, 0.003, 640*time.Millisecond), 0.05)...)
	pcm = append(pcm, noise(rng, 0.003, time.Second)...)

	r := NewRMS()
	e := NewEndpointer(EndpointerConfig{Threshold: 0.5, MinSpeech: 256 * time.Millisecond, Silence: 512 * time.Millisecond})
	var evs []Event
	for _, p := range scores(t, r, pcm) {
		if ev := e.Push(p); ev.Kind != None {
			evs = append(evs, ev)
		}
	}
	if len(evs) != 4 || evs[0].Kind != SpeechStart || evs[1].Kind != TurnEnd || evs[2].Kind != SpeechStart || evs[3].Kind != TurnEnd {
		t.Fatalf("events %+v", evs)
	}
	near := func(got, want time.Duration) bool { return got >= want-2*FrameDuration && got <= want+2*FrameDuration }
	if !near(evs[0].At, time.Second) || !near(evs[1].SpeechEnd, 1960*time.Millisecond) || !near(evs[2].At, 2960*time.Millisecond) {
		t.Fatalf("speech at %v to %v, then from %v", evs[0].At, evs[1].SpeechEnd, evs[2].At)
	}
}

func TestRMSNoiseAloneIsNotSpeech(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, level := range []float64{0, 0.001, 0.003, 0.008} {
		r := NewRMS()
		for i, p := range scores(t, r, noise(rng, level, 3*time.Second)) {
			if p >= 0.5 {
				t.Fatalf("noise at %.3f scored %.2f at frame %d", level, p, i)
			}
		}
	}
}

func TestRMSFloorFollowsTheLine(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	quiet, noisy := NewRMS(), NewRMS()
	scores(t, quiet, noise(rng, 0.001, 2*time.Second))
	scores(t, noisy, noise(rng, 0.009, 2*time.Second))
	if quiet.Bar() != DefaultRMSMinLevel {
		t.Fatalf("quiet line bar %.4f, want the minimum %.3f", quiet.Bar(), DefaultRMSMinLevel)
	}
	if bar := noisy.Bar(); bar < 0.024 || bar > 0.03 {
		t.Fatalf("noisy line bar %.4f, want about 3 x 0.009", bar)
	}
	// A soft voice carries on the quiet line but not over the noisy one.
	soft := toneOver(noise(rng, 0.001, 320*time.Millisecond), 0.018)
	if p := scores(t, quiet, soft); p[len(p)-1] < 0.5 {
		t.Fatalf("soft speech on a quiet line scored %.2f", p[len(p)-1])
	}
	if p := scores(t, noisy, soft); p[len(p)-1] >= 0.5 {
		t.Fatalf("soft speech under the noise scored %.2f", p[len(p)-1])
	}
	// Speech does not drag the floor up; Reset keeps it.
	bar := quiet.Bar()
	scores(t, quiet, toneOver(noise(rng, 0.001, 2*time.Second), 0.1))
	quiet.Reset()
	if quiet.Bar() != bar {
		t.Fatalf("bar moved from %.4f to %.4f", bar, quiet.Bar())
	}
}

func TestRMSSettingsAndEdgeCases(t *testing.T) {
	r := &RMS{MinLevel: 0.05, Ratio: 5}
	if r.Bar() != 0.05 {
		t.Fatalf("bar %v", r.Bar())
	}
	if p, err := r.Prob(nil); p != 0 || err != nil {
		t.Fatalf("empty frame: %v %v", p, err)
	}
	loud := make([]float32, FrameSamples)
	for i := range loud {
		loud[i] = 0.9
	}
	if p, _ := r.Prob(loud); p != 1 {
		t.Fatalf("loud frame scored %v", p)
	}
	if r.Close() != nil {
		t.Fatal("close")
	}
}
