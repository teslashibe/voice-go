package session

import (
	"strings"
	"time"

	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/vad"
)

// streamTail is how much audio a call with a streaming recognizer keeps
// while nobody is speaking, for a turn the recognizer hears and the
// detector does not.
const streamTail = 2 * time.Second

// streamEv carries one of the streaming recognizer's events into the loop.
type streamEv struct{ e stt.StreamEvent }

// streamState is what the loop knows of the call's streaming recognizer.
type streamState struct {
	up        bool
	upAt      time.Duration // where in the call's audio it last came up
	open      bool          // a recognizer turn is under way
	turn      int           // that turn, or the last one
	ended     bool          // turn has ended: anything more about it is late
	turnStart time.Duration // where it began
	// batchUntil: audio before this offset was answered by the silence rule
	// and STT. A recognizer turn that began in it is not answered again.
	batchUntil time.Duration
}

// openStream starts the call's streaming recognizer, if it has one. A
// recognizer that cannot be opened is reported and the call goes on
// without it.
func (c *call) openStream() {
	if c.cfg.Streaming == nil {
		return
	}
	s, err := c.cfg.Streaming.OpenStream(c.ctx, stt.StreamConfig{SampleRate: c.rate, Language: c.cfg.Language})
	if err != nil {
		c.observe(StreamState{Err: err, Final: true})
		return
	}
	c.stream = s
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		for e := range s.Events() {
			c.send(streamEv{e}) // after the call ends this only drains
		}
	}()
}

// streamFollows reports whether the recognizer is up, heard u from its
// start, and has a turn under way that the silence rule has not already
// answered: then its end-of-turn event ends u.
func (c *call) streamFollows(u *utterance) bool {
	st := &c.st
	return c.stream != nil && st.up && st.open && !u.noStream && st.turnStart >= st.batchUntil
}

func (c *call) onStream(e stt.StreamEvent) {
	st := &c.st
	switch e.Kind {
	case stt.StreamUp:
		st.up, st.upAt, st.open = true, c.pos, false
		c.observe(StreamState{At: c.since(c.clock.Now()), Up: true})
	case stt.StreamDown:
		st.up, st.open = false, false
		c.observe(StreamState{At: c.since(c.clock.Now()), Err: e.Err, Final: e.Final})
		if u := c.utt; u != nil {
			// The recognizer missed part of this turn: the silence rule ends
			// it and STT transcribes all of it.
			u.noStream = true
			if u.streamWait {
				c.finishUtterance(u) // the silence rule had already fired
			}
		}
	case stt.StreamStartOfTurn, stt.StreamPartial, stt.StreamEarlyEndOfTurn, stt.StreamTurnResumed:
		if !st.up || e.Turn < st.turn || e.Turn == st.turn && st.ended {
			// Down, or a late word about a turn that is over (a batch
			// recognizer's partial can outlast its turn): nothing to act on.
			return
		}
		if !st.open || st.turn != e.Turn {
			st.open, st.turn, st.ended, st.turnStart = true, e.Turn, false, e.Start
		}
	case stt.StreamEndOfTurn:
		if !st.up || e.Turn < st.turn || e.Turn == st.turn && st.ended {
			return // down, or a turn that already ended
		}
		st.open, st.turn, st.ended = false, e.Turn, true
		c.onStreamEnd(e)
	}
}

// onStreamEnd acts on the recognizer's end of turn.
func (c *call) onStreamEnd(e stt.StreamEvent) {
	text := strings.TrimSpace(e.Text)
	answered := e.Start < c.st.batchUntil // the silence rule already answered this audio
	u := c.utt
	switch {
	case u != nil && (u.noStream || answered):
		// The silence rule ends this turn, and STT transcribes all of it:
		// some of its words went with the transcript discarded here, so a
		// later recognizer turn must not end it with only its own.
		u.noStream = true
		return
	case u != nil && (e.Err != nil || text == ""):
		// The recognizer ended the turn with no words: STT gets the audio,
		// now if the silence rule has fired and when it does otherwise.
		u.noStream = true
		if u.streamWait {
			c.finishUtterance(u)
		}
		return
	case u == nil && (answered || text == "" || e.Err != nil || c.ending != ""):
		return
	case u == nil:
		// The recognizer heard a turn where the detector heard no speech.
		at := min(max(e.Start, c.recStart+preroll), c.pos)
		u = &utterance{start: at, startAt: c.clockAt(at), lastCheck: at}
		if c.agentActive() {
			u.mode = uttOver
		}
		c.dropIdleGen()
		c.activity = true
		if !c.cfg.Idle.KeepCount {
			c.idleCount = 0
		}
	}
	c.endByStream(u, e)
}

// endByStream ends a caller turn on the recognizer's word, with its
// transcript.
func (c *call) endByStream(u *utterance, e stt.StreamEvent) {
	if u.pausing {
		u.pausing, u.streamWait, u.awaitCheck = false, false, false
		c.disarm(timerPause)
	}
	u.voiceAt = c.clock.Now()
	if c.lastVoice > u.start {
		u.voiceAt = c.clockAt(c.lastVoice)
	}
	// The endpointer may still count this speech; start it afresh so the
	// caller's next words begin a new utterance.
	c.ep = vad.NewEndpointer(c.cfg.Endpointer)
	c.epBase = c.pos
	c.speaking.Store(false)
	u.end, u.endAt, u.endedBy = c.pos, c.clock.Now(), TurnEndedByStream
	c.utt = nil
	c.det.Reset()
	tr := e.Transcript()
	pcm := c.audioBetween(u.start-preroll, u.end)
	switch {
	case c.ending != "":
	case u.bargedIn, u.mode == uttQuiet && !c.agentActive():
		c.startTurn(pendingTurn{audio: pcm, utt: u, streamed: &tr})
	default:
		c.transcribeWith(u, pcm, true, &tr)
	}
}

// stamp adds to a caller turn what ended it and how long its words took.
func (c *call) stamp(ct *CallerTurn, u *utterance, final time.Time) {
	if u == nil {
		return
	}
	ct.EndedBy = u.endedBy
	if !u.voiceAt.IsZero() && final.After(u.voiceAt) {
		ct.FinalAfter = final.Sub(u.voiceAt)
	}
	if c.cfg.Streaming != nil && u.endedBy != TurnEndedByStream {
		ct.Backup = true
	}
}
