package session

import (
	"strings"
	"time"

	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

// earlyTurn is a turn begun on the recognizer's early end of turn. The
// model's provider has been asked, and nothing else happens until the final
// end of turn confirms it or something withdraws it.
type earlyTurn struct {
	job  *job
	mark *turn.Early
	utt  *utterance
	text string
	at   time.Time
	seq  int // the call's job count when it began: any job since makes it stale
}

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
		c.withdrawEarly("down")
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
			c.onOutboundSpeechStart()
		}
		switch e.Kind {
		case stt.StreamEarlyEndOfTurn:
			c.onEarlyEnd(e)
		case stt.StreamTurnResumed:
			c.withdrawEarly("resumed")
		default:
			c.streamBargeIn(e)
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
	if et := c.early; et != nil {
		c.early = nil
		switch {
		case et.utt != u || et.text != strings.TrimSpace(e.Text):
			c.dropEarly(et, "changed")
		case et.job.over.Load():
			// The turn begun early is already over: it cannot be the one
			// that answers. A fresh turn does.
			c.dropEarly(et, "failed")
		case c.ending != "" || c.held || u.bargedIn || u.mode != uttQuiet || c.agentActive() ||
			c.next != nil || len(c.queued) > 0 || c.resume != nil || c.jobSeq != et.seq:
			c.dropEarly(et, "busy")
		default:
			// The final end of turn has the early one's words exactly: the
			// turn that was begun on them goes ahead.
			u.early = true
			c.job = et.job
			c.observe(EarlyTurn{At: c.since(et.at), Text: et.text, Used: true, Lead: c.clock.Now().Sub(et.at)})
			et.mark.Confirm(c.audioBetween(u.start-preroll, u.end))
			return
		}
	}
	pcm := c.audioBetween(u.start-preroll, u.end)
	switch {
	case c.ending != "":
	case c.outboundActive():
		c.transcribeWith(u, pcm, true, &tr)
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
	ct.EndedBy, ct.Early = u.endedBy, u.early
	if !u.voiceAt.IsZero() && final.After(u.voiceAt) {
		ct.FinalAfter = final.Sub(u.voiceAt)
	}
	if c.cfg.Streaming != nil && u.endedBy != TurnEndedByStream {
		ct.Backup = true
	}
}

// partialsHeld reports whether the application has asked that partial words
// not interrupt for now.
func (c *call) partialsHeld() bool {
	hold := c.cfg.BargeIn.HoldPartialWords
	return hold != nil && hold()
}

// streamBargeIn checks the recognizer's words so far against the
// interruption rules while the caller is still talking over the agent.
func (c *call) streamBargeIn(e stt.StreamEvent) {
	u := c.utt
	if u == nil || u.mode != uttOver || u.bargedIn || !c.streamFollows(u) || !c.canBargeIn() {
		return
	}
	if c.pos-u.start < c.cfg.BargeIn.MinVoice {
		return // the next partial, or the end of turn, checks again
	}
	if c.partialsHeld() {
		return // checked through STT instead (maybeCheck, and at its end)
	}
	if text := strings.TrimSpace(e.Text); c.qualifies(text) {
		c.bargeIn(u, text)
	}
}

// onEarlyEnd begins a turn on the recognizer's early end of turn, which
// waits for the final end of turn to confirm it.
func (c *call) onEarlyEnd(e stt.StreamEvent) {
	c.withdrawEarly("changed") // a second early end replaces the first
	text := strings.TrimSpace(e.Text)
	u := c.utt
	if !c.cfg.EarlyEndOfTurn || c.cfg.EarlyModel == nil || text == "" || u == nil || !c.streamFollows(u) {
		return
	}
	if u.mode != uttQuiet || u.bargedIn || c.agentActive() || c.ending != "" || c.held || c.outboundActive() || c.job != nil ||
		c.next != nil || len(c.queued) > 0 || c.sttPending > 0 || c.ijReq != nil || c.resume != nil {
		return // only a plain turn into quiet is begun early
	}
	c.commitHistory()
	j := c.newJob(EntryReply, true, true)
	j.utt = u
	tr := e.Transcript()
	mark := turn.NewEarly()
	j.ctx = turn.WithEarly(stt.WithStreamed(j.ctx, tr), mark)
	c.early = &earlyTurn{job: j, mark: mark, utt: u, text: text, at: c.clock.Now(), seq: c.jobSeq}
	in := c.turnInput(j)
	in.Utterance = c.audioBetween(u.start-preroll, c.pos)
	c.runTurn(j, c.turnDeps(j, pendingTurn{audio: in.Utterance, utt: u, streamed: &tr}, in), in)
}

// withdrawEarly cancels the early turn, if there is one.
func (c *call) withdrawEarly(reason string) {
	if et := c.early; et != nil {
		c.early = nil
		c.dropEarly(et, reason)
	}
}

// dropEarly cancels an early turn before it was confirmed. Its turn has
// asked nothing but the model's provider, and its result is dropped when it
// comes.
func (c *call) dropEarly(et *earlyTurn, reason string) {
	et.job.withdrawn = true
	et.job.cancel()
	c.observe(EarlyTurn{At: c.since(et.at), Text: et.text, Reason: reason})
}
