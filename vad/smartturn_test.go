package vad

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

type smartFixture struct {
	Samples  int         `json:"samples"`
	FeatRows [][]float64 `json:"feat_rows"`
	FeatLast []float64   `json:"feat_last_frames"`
	MelSums  []float64   `json:"mel_sums"`
	Prob     float64     `json:"prob"`
}

func fixtureAudio(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		t := float64(i) / 16000
		x[i] = float32(0.3*math.Sin(2*math.Pi*220*t) + 0.1*math.Sin(2*math.Pi*1375*t)*math.Sin(2*math.Pi*3*t))
	}
	return x
}

func loadSmartFixture(t *testing.T) smartFixture {
	b, err := os.ReadFile("testdata/smartturn.json")
	if err != nil {
		t.Fatal(err)
	}
	var f smartFixture
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	return f
}

// The fixture came from transformers' WhisperFeatureExtractor on the same
// synthetic tones, after pipecat's padding.
func TestWhisperFeaturesMatchTransformers(t *testing.T) {
	f := loadSmartFixture(t)
	for m, want := range f.MelSums {
		var got float64
		for k := range melFilters {
			got += melFilters[k][m]
		}
		if math.Abs(got-want) > 1e-6 {
			t.Fatalf("mel filter %d sum %.7f, want %.7f", m, got, want)
		}
	}
	feat := WhisperFeatures(fixtureAudio(f.Samples))
	worst := 0.0
	for ri, r := range []int{0, 10, 40, 79} {
		for j, want := range f.FeatRows[ri] {
			worst = max(worst, math.Abs(float64(feat[r*melFrames+j*40])-want))
		}
	}
	for m, want := range f.FeatLast {
		worst = max(worst, math.Abs(float64(feat[m*melFrames+melFrames-1])-want))
	}
	if worst > 2e-4 {
		t.Fatalf("largest feature difference %.6f", worst)
	}
}
