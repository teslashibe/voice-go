package vad

import "math"

// RMS defaults, for 16 kHz audio scaled to [-1, 1).
const (
	// DefaultRMSMinLevel is the quietest RMS level counted as speech, however
	// quiet the line is.
	DefaultRMSMinLevel = 0.012
	// DefaultRMSRatio is how many times louder than the noise floor speech
	// must be.
	DefaultRMSRatio = 3.0
	// rmsStartFloor is the noise floor assumed before any audio is heard.
	rmsStartFloor = 0.002
	// rmsAdapt is the share of each 20 ms of non-speech the floor moves
	// toward that audio's level, so it follows the line's noise over about
	// 0.4 s without being dragged up by speech.
	rmsAdapt = 0.05
)

// RMS is a Detector that needs no model: a frame is speech when its RMS
// level is above both MinLevel and Ratio times the line's noise floor. The
// floor starts low and follows the level of the frames that are not speech,
// so steady background noise raises the bar for speech. It runs anywhere
// Go does, without the ONNX runtime, at some cost in accuracy against
// Silero: it hears any loud sound as speech, and noise that is louder than
// MinLevel from the start is never learned as the floor.
//
// Prob returns a score in [0, 1] that is 0.5 exactly at the speech bar and
// grows with the level (1 at twice the bar), so use it with an Endpointer
// whose Threshold is 0.5. The default NegThreshold, 0.35, then counts a
// frame below 0.7 times the bar as silence.
//
// The zero value is ready to use. One RMS per call: it holds that line's
// noise floor. It is not safe for concurrent use.
type RMS struct {
	// MinLevel is the quietest RMS counted as speech. Zero uses
	// DefaultRMSMinLevel.
	MinLevel float64
	// Ratio is how many times the noise floor speech must reach. Zero uses
	// DefaultRMSRatio.
	Ratio float64

	floor   float64
	started bool
}

var _ Detector = (*RMS)(nil)

// NewRMS returns an RMS detector with the default settings.
func NewRMS() *RMS { return &RMS{} }

// Prob scores one frame of 16 kHz audio scaled to [-1, 1). Frames of any
// length work; the noise floor adapts in proportion to the frame's length.
// An empty frame scores 0.
func (r *RMS) Prob(frame []float32) (float32, error) {
	if len(frame) == 0 {
		return 0, nil
	}
	if !r.started {
		r.floor, r.started = rmsStartFloor, true
	}
	var sum float64
	for _, v := range frame {
		sum += float64(v) * float64(v)
	}
	level := math.Sqrt(sum / float64(len(frame)))
	bar := r.Bar()
	if level <= bar {
		// Not speech: follow the line's noise, by as much as rmsAdapt per
		// 20 ms (320 samples) would over this frame's length.
		a := 1 - math.Pow(1-rmsAdapt, float64(len(frame))/320)
		r.floor += a * (level - r.floor)
	}
	return float32(min(level/(2*bar), 1)), nil
}

// Bar is the RMS level a frame must exceed to count as speech now.
func (r *RMS) Bar() float64 {
	minLevel, ratio := r.MinLevel, r.Ratio
	if minLevel <= 0 {
		minLevel = DefaultRMSMinLevel
	}
	if ratio <= 0 {
		ratio = DefaultRMSRatio
	}
	floor := r.floor
	if !r.started {
		floor = rmsStartFloor
	}
	return max(minLevel, ratio*floor)
}

// Reset keeps the noise floor: it describes the line, not the turn, and
// relearning it would count the next turn's first noise as speech. Use a new
// RMS for a new call.
func (r *RMS) Reset() {}

// Close does nothing; RMS holds no resources.
func (r *RMS) Close() error { return nil }
