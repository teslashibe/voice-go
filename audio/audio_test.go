package audio

import (
	"math"
	"testing"
)

func tone(hz, rate int, seconds float64, amp float64) []int16 {
	n := int(float64(rate) * seconds)
	out := make([]int16, n)
	for i := range out {
		out[i] = int16(amp * math.Sin(2*math.Pi*float64(hz)*float64(i)/float64(rate)))
	}
	return out
}

func rms(x []int16) float64 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return math.Sqrt(s / float64(len(x)))
}

func snrDB(ref, got []int16) float64 {
	var sig, noise float64
	for i := range ref {
		d := float64(ref[i]) - float64(got[i])
		sig += float64(ref[i]) * float64(ref[i])
		noise += d * d
	}
	return 10 * math.Log10(sig/noise)
}

func TestMuLawRoundTripKeepsSpeechQuality(t *testing.T) {
	in := tone(440, 8000, 1, 12000)
	out := MuLawDecode(MuLawEncode(in))
	if got := snrDB(in, out); got < 30 {
		t.Fatalf("μ-law round trip SNR %.1f dB, want at least 30", got)
	}
}

func TestMuLawExtremes(t *testing.T) {
	for _, s := range []int16{0, 1, -1, 32767, -32768} {
		d := muLawDecodeSample(muLawEncodeSample(s))
		if math.Abs(float64(d)-float64(s)) > 1100 {
			t.Fatalf("sample %d decoded as %d", s, d)
		}
	}
}

func TestResampleLengthsAndToneLevel(t *testing.T) {
	cases := []struct{ from, to int }{{16000, 8000}, {8000, 16000}, {24000, 8000}, {24000, 16000}}
	for _, c := range cases {
		in := tone(440, c.from, 1, 10000)
		out := Resample(in, c.from, c.to)
		if want := len(in) * c.to / c.from; len(out) != want {
			t.Fatalf("%d->%d: %d samples, want %d", c.from, c.to, len(out), want)
		}
		// Skip the filter's edges, then compare loudness.
		edge := c.to / 50
		ratio := rms(out[edge:len(out)-edge]) / rms(in)
		if ratio < 0.95 || ratio > 1.05 {
			t.Fatalf("%d->%d: 440 Hz level changed by %.3f", c.from, c.to, ratio)
		}
	}
}

func TestResampleRemovesWhatTheNewRateCannotCarry(t *testing.T) {
	in := tone(6000, 16000, 1, 10000) // above 4 kHz, the Nyquist limit at 8 kHz
	out := Resample(in, 16000, 8000)
	if ratio := rms(out[200:len(out)-200]) / rms(in); ratio > 0.05 {
		t.Fatalf("6 kHz tone kept %.3f of its level at 8 kHz", ratio)
	}
}

func TestPhonePathKeepsTiming(t *testing.T) {
	in := tone(300, 16000, 0.5, 8000)
	out := PhonePath(in)
	if len(out) != len(in) {
		t.Fatalf("phone path changed length %d -> %d", len(in), len(out))
	}
	if got := snrDB(in[400:len(in)-400], out[400:len(out)-400]); got < 20 {
		t.Fatalf("phone path SNR %.1f dB on a 300 Hz tone, want at least 20", got)
	}
}
