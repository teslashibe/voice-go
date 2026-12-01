package session

import (
	"math"
	"testing"

	"github.com/teslashibe/voice-go/audio"
)

// Converting a stream in small blocks matches converting it in one piece.
func TestStreamResamplerMatchesWholeBuffer(t *testing.T) {
	for _, rates := range [][2]int{{8000, 16000}, {24000, 8000}, {24000, 16000}, {48000, 16000}, {16000, 16000}} {
		from, to := rates[0], rates[1]
		in := make([]int16, from/2) // 500 ms
		for i := range in {
			in[i] = int16(8000 * math.Sin(2*math.Pi*300*float64(i)/float64(from)))
		}
		want := audio.Resample(in, from, to)
		r := newStreamResampler(from, to)
		var got []int16
		for i := 0; i < len(in); i += 160 {
			got = append(got, r.push(in[i:min(i+160, len(in))])...)
		}
		got = append(got, r.flush()...)
		if len(got) != len(want) {
			t.Fatalf("%d->%d: %d samples, want %d", from, to, len(got), len(want))
		}
		for i := range want {
			if d := int(got[i]) - int(want[i]); d > 1 || d < -1 {
				t.Fatalf("%d->%d: sample %d is %d, want %d", from, to, i, got[i], want[i])
			}
		}
	}
}

func TestBackchannelWords(t *testing.T) {
	c := &call{cfg: &Config{BargeIn: BargeIn{MinWords: 2, AckPhrases: DefaultAckPhrases}}}
	for text, want := range map[string]bool{
		"Mm-hmm.": false, "okay, got it": false, "yeah yeah": false,
		"okay book it": true, "wait": false, "no wait": true,
	} {
		if got := c.qualifies(text); got != want {
			t.Errorf("qualifies(%q) = %v", text, got)
		}
	}
	if c.meaningful("uh huh") || !c.meaningful("wait") {
		t.Error("meaningful")
	}
}
