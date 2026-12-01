package vad

import "math"

// LoudnessGate is a Detector that scores a frame 0 when its RMS level is
// under MinLevel, whatever the detector it wraps says, so quiet line noise
// never starts a turn. Louder frames get the wrapped detector's score.
//
// Every frame still goes to the wrapped detector, so a model that carries
// state from frame to frame, such as Silero, keeps hearing the whole stream.
// Like the detector it wraps, it is not safe for concurrent use.
type LoudnessGate struct {
	// Detector scores the frames loud enough to pass.
	Detector Detector
	// MinLevel is the quietest RMS level, for audio scaled to [-1, 1), that
	// can count as speech. DefaultRMSMinLevel, 0.012, is a reasonable start.
	// Zero or less passes every frame through, as if there were no gate.
	MinLevel float64
}

var _ Detector = (*LoudnessGate)(nil)

// NewLoudnessGate wraps d so that frames quieter than minLevel score 0.
func NewLoudnessGate(d Detector, minLevel float64) *LoudnessGate {
	return &LoudnessGate{Detector: d, MinLevel: minLevel}
}

// Prob scores the frame with the wrapped detector, then returns 0 when the
// frame's RMS level is under MinLevel. An error from the wrapped detector is
// returned as it is.
func (g *LoudnessGate) Prob(frame []float32) (float32, error) {
	p, err := g.Detector.Prob(frame)
	if err != nil || g.MinLevel <= 0 {
		return p, err
	}
	if rmsLevel(frame) < g.MinLevel {
		return 0, nil
	}
	return p, nil
}

// Reset resets the wrapped detector.
func (g *LoudnessGate) Reset() { g.Detector.Reset() }

// Close closes the wrapped detector.
func (g *LoudnessGate) Close() error { return g.Detector.Close() }

// rmsLevel is the root mean square of frame, 0 for an empty frame.
func rmsLevel(frame []float32) float64 {
	if len(frame) == 0 {
		return 0
	}
	var sum float64
	for _, v := range frame {
		sum += float64(v) * float64(v)
	}
	return math.Sqrt(sum / float64(len(frame)))
}
