package audio

import "math"

// Resample converts a whole buffer between sample rates whose ratio is
// rational (8, 16 and 24 kHz in this pipeline). It upsamples by L, applies a
// windowed-sinc low-pass and keeps every M-th sample. The filter is centred,
// so the output is not shifted in time.
func Resample(in []int16, fromHz, toHz int) []int16 {
	if fromHz <= 0 || toHz <= 0 {
		panic("audio: sample rates must be positive")
	}
	if fromHz == toHz || len(in) == 0 {
		out := make([]int16, len(in))
		copy(out, in)
		return out
	}
	g := gcd(fromHz, toHz)
	up, down := toHz/g, fromHz/g
	h := lowpass(up, down)
	centre := len(h) / 2
	n := len(in) * up / down
	out := make([]int16, n)
	for k := range out {
		pos := k*down + centre // position in the upsampled signal, filter centred
		var acc float64
		// Only taps that land on a real (non-inserted) input sample contribute.
		first := pos % up
		for j := first; j < len(h); j += up {
			idx := (pos - j) / up
			if idx < 0 {
				break
			}
			if idx < len(in) {
				acc += h[j] * float64(in[idx])
			}
		}
		out[k] = clip16(acc)
	}
	return out
}

// lowpass designs a Blackman-windowed sinc filter for upsampling by up and
// downsampling by down, with gain up to make up for the inserted zeros.
func lowpass(up, down int) []float64 {
	m := up
	if down > m {
		m = down
	}
	cutoff := 0.5 / float64(m) * 0.92 // cycles per upsampled sample, a little under Nyquist
	taps := 24*m + 1
	h := make([]float64, taps)
	c := float64(taps-1) / 2
	for i := range h {
		x := float64(i) - c
		var sinc float64
		if x == 0 {
			sinc = 2 * cutoff
		} else {
			sinc = math.Sin(2*math.Pi*cutoff*x) / (math.Pi * x)
		}
		w := 0.42 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(taps-1)) + 0.08*math.Cos(4*math.Pi*float64(i)/float64(taps-1))
		h[i] = sinc * w * float64(up)
	}
	return h
}

func clip16(v float64) int16 {
	if v > 32767 {
		return 32767
	}
	if v < -32768 {
		return -32768
	}
	return int16(math.Round(v))
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// PhonePath sends 16 kHz PCM through what a phone line does to it: down to
// 8 kHz, μ-law encoded and decoded, and back up to 16 kHz.
func PhonePath(pcm16k []int16) []int16 {
	narrow := Resample(pcm16k, 16000, 8000)
	return Resample(MuLawDecode(MuLawEncode(narrow)), 8000, 16000)
}

// ToFloat32 scales 16-bit PCM to [-1, 1) for models that take floats.
func ToFloat32(pcm []int16) []float32 {
	out := make([]float32, len(pcm))
	for i, s := range pcm {
		out[i] = float32(s) / 32768
	}
	return out
}
