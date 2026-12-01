package vad

import "time"

// EndpointerConfig sets how speech and silence are read from frame scores.
type EndpointerConfig struct {
	Threshold    float64       // a frame at or above this is speech
	NegThreshold float64       // a frame below this is silence; between the two keeps the current state
	MinSpeech    time.Duration // speech shorter than this is ignored as noise
	Silence      time.Duration // silence after speech that ends the turn
}

// Endpointer turns per-frame speech probabilities into SpeechStart and
// TurnEnd events. It holds no audio and is not safe for concurrent use.
type Endpointer struct {
	cfg        EndpointerConfig
	frame      int
	inSpeech   bool
	speechRun  time.Duration // consecutive speech before SpeechStart is reported
	started    bool          // SpeechStart reported for the current turn
	lastSpeech time.Duration // end of the last speech frame
}

// NewEndpointer returns an Endpointer. A zero NegThreshold becomes Threshold - 0.15.
func NewEndpointer(cfg EndpointerConfig) *Endpointer {
	if cfg.NegThreshold == 0 {
		cfg.NegThreshold = cfg.Threshold - 0.15
	}
	return &Endpointer{cfg: cfg}
}

// Push takes the next frame's probability and reports what changed.
func (e *Endpointer) Push(prob float32) Event {
	at := time.Duration(e.frame) * FrameDuration
	end := at + FrameDuration
	e.frame++
	p := float64(prob)

	switch {
	case p >= e.cfg.Threshold:
		e.inSpeech = true
	case p < e.cfg.NegThreshold:
		e.inSpeech = false
	}

	if e.inSpeech {
		e.lastSpeech = end
		if !e.started {
			e.speechRun += FrameDuration
			if e.speechRun >= e.cfg.MinSpeech {
				e.started = true
				return Event{Kind: SpeechStart, At: end - e.speechRun}
			}
		}
		return Event{}
	}

	if !e.started {
		e.speechRun = 0 // a burst too short to count
		return Event{}
	}
	if end-e.lastSpeech >= e.cfg.Silence {
		e.started = false
		e.speechRun = 0
		return Event{Kind: TurnEnd, At: end, SpeechEnd: e.lastSpeech}
	}
	return Event{}
}

// Speaking reports whether a turn is under way: speech started and not ended.
func (e *Endpointer) Speaking() bool { return e.started }
