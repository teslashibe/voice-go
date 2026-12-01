package audio

import (
	"math"
	"math/rand"
	"testing"
)

// speechLike is a few tones with noise, so every part of the filter matters.
func speechLike(rate int, seconds float64, seed int64) []int16 {
	rng := rand.New(rand.NewSource(seed))
	n := int(float64(rate) * seconds)
	out := make([]int16, n)
	for i := range out {
		t := float64(i) / float64(rate)
		v := 6000*math.Sin(2*math.Pi*220*t) + 3000*math.Sin(2*math.Pi*1375*t) + 1500*math.Sin(2*math.Pi*3100*t) + 800*rng.NormFloat64()
		out[i] = int16(v)
	}
	return out
}

// streamed resamples in by chunks of the given sizes, cycling through them.
func streamed(in []int16, from, to int, sizes []int) []int16 {
	r := NewResampler(from, to)
	var out []int16
	for i, s := 0, 0; i < len(in); s++ {
		n := min(sizes[s%len(sizes)], len(in)-i)
		out = append(out, r.Process(in[i:i+n])...)
		i += n
	}
	return append(out, r.Flush()...)
}

func TestResamplerMatchesWholeBuffer(t *testing.T) {
	rates := []struct{ from, to int }{
		{44100, 24000}, {24000, 8000}, {8000, 16000}, {16000, 8000}, {24000, 16000}, {16000, 24000},
	}
	chunkings := [][]int{{1}, {7, 1, 300}, {160}, {441, 882, 13}, {17640}, {1 << 20}}
	for _, c := range rates {
		in := speechLike(c.from, 0.7, int64(c.from+c.to))
		want := Resample(in, c.from, c.to)
		for _, sizes := range chunkings {
			got := streamed(in, c.from, c.to, sizes)
			if len(got) != len(want) {
				t.Fatalf("%d->%d chunks %v: %d samples, want %d", c.from, c.to, sizes, len(got), len(want))
			}
			for i := range want {
				if d := int(got[i]) - int(want[i]); d < -1 || d > 1 {
					t.Fatalf("%d->%d chunks %v: sample %d is %d, whole-buffer %d", c.from, c.to, sizes, i, got[i], want[i])
				}
			}
		}
	}
}

func TestResamplerHasNoClicksAtChunkEdges(t *testing.T) {
	// 200 ms chunks of a 437 Hz tone at 44.1 kHz, as a TTS server streams it.
	// (440 Hz would cross zero at every chunk edge and hide the clicks.)
	in := tone(437, 44100, 1, 10000)
	whole := Resample(in, 44100, 24000)
	got := streamed(in, 44100, 24000, []int{8820})
	if d := maxDiff(whole, got); d > 1 {
		t.Fatalf("streamed output is off by up to %d from the whole-buffer output", d)
	}
	// Resampling each chunk on its own, the old way, jumps at every edge.
	var naive []int16
	for i := 0; i < len(in); i += 8820 {
		naive = append(naive, Resample(in[i:min(i+8820, len(in))], 44100, 24000)...)
	}
	if d := maxDiff(whole, naive); d < 1000 {
		t.Fatalf("expected per-chunk resampling to click, worst error only %d", d)
	}
}

func maxDiff(a, b []int16) int {
	worst := 0
	for i := range min(len(a), len(b)) {
		worst = max(worst, abs(int(a[i])-int(b[i])))
	}
	return worst
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func TestResamplerSameRatePassesThrough(t *testing.T) {
	r := NewResampler(16000, 16000)
	in := []int16{1, -2, 3}
	if got := r.Process(in); len(got) != 3 || got[1] != -2 {
		t.Fatalf("got %v", got)
	}
	if got := r.Flush(); len(got) != 0 {
		t.Fatalf("flush %v", got)
	}
}

func TestResamplerIsReusableAfterFlush(t *testing.T) {
	in := speechLike(24000, 0.3, 1)
	want := Resample(in, 24000, 8000)
	r := NewResampler(24000, 8000)
	for range 2 {
		got := append(r.Process(in[:1000]), r.Process(in[1000:])...)
		got = append(got, r.Flush()...)
		if len(got) != len(want) || got[len(got)/2] != want[len(want)/2] {
			t.Fatalf("second stream differs: %d samples, want %d", len(got), len(want))
		}
	}
}

func TestResamplerLongStreamStaysExact(t *testing.T) {
	// Long enough for the internal counters to wrap many times.
	in := speechLike(8000, 5, 3)
	want := Resample(in, 8000, 16000)
	got := streamed(in, 8000, 16000, []int{160})
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sample %d is %d, want %d", i, got[i], want[i])
		}
	}
}
