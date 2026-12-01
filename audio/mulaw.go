// Package audio converts between the formats on a phone call: G.711 μ-law at
// 8 kHz on the line, 16 kHz PCM for speech-to-text and VAD, 24 kHz from the voice.
package audio

const (
	muBias = 0x84
	muClip = 32635
)

// MuLawEncode encodes 16-bit linear PCM as G.711 μ-law, one byte per sample.
func MuLawEncode(pcm []int16) []byte {
	out := make([]byte, len(pcm))
	for i, s := range pcm {
		out[i] = muLawEncodeSample(s)
	}
	return out
}

// MuLawDecode decodes G.711 μ-law bytes to 16-bit linear PCM.
func MuLawDecode(b []byte) []int16 {
	out := make([]int16, len(b))
	for i, u := range b {
		out[i] = muLawDecodeSample(u)
	}
	return out
}

func muLawEncodeSample(s int16) byte {
	v := int32(s)
	var sign int32
	if v < 0 {
		v = -v
		sign = 0x80
	}
	if v > muClip {
		v = muClip
	}
	v += muBias
	exp := int32(7)
	for mask := int32(0x4000); v&mask == 0 && exp > 0; mask >>= 1 {
		exp--
	}
	mant := (v >> (exp + 3)) & 0x0F
	return ^byte(sign | exp<<4 | mant)
}

func muLawDecodeSample(u byte) int16 {
	u = ^u
	sign := u & 0x80
	exp := int32((u >> 4) & 0x07)
	mant := int32(u & 0x0F)
	v := ((mant << 3) + muBias) << exp
	v -= muBias
	if sign != 0 {
		return int16(-v)
	}
	return int16(v)
}
