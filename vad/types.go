// Package vad decides when a caller starts and stops speaking. A Detector
// scores fixed frames; an Endpointer turns those scores into turn events.
package vad

import "time"

// FrameSamples is the frame Silero VAD v5 takes at 16 kHz: 512 samples, 32 ms.
const FrameSamples = 512

// FrameDuration is the length of one frame at 16 kHz.
const FrameDuration = 32 * time.Millisecond

// Detector scores one frame of 16 kHz audio with a speech probability.
type Detector interface {
	// Prob returns the probability that the frame holds speech. The frame must
	// hold FrameSamples samples scaled to [-1, 1).
	Prob(frame []float32) (float32, error)
	// Reset clears the model's state between calls or turns.
	Reset()
	Close() error
}

// EventKind says what happened at a frame.
type EventKind int

const (
	// None means nothing changed at this frame.
	None EventKind = iota
	// SpeechStart is the first frame of speech that lasted MinSpeech.
	SpeechStart
	// TurnEnd fires once Silence has passed after the last speech frame.
	TurnEnd
)

// Event is what the Endpointer reports for a frame.
type Event struct {
	Kind EventKind
	// At is the offset from the start of the stream of the event's frame.
	At time.Duration
	// SpeechEnd, on TurnEnd, is the offset where speech actually stopped.
	SpeechEnd time.Duration
}
