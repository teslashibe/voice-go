package session

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/stt"
)

// Defaults for OutboundConfig fields left at zero.
const (
	DefaultSilentPickupAfter    = 3500 * time.Millisecond
	DefaultSilentVoicemailAfter = 3000 * time.Millisecond
	DefaultBeepWait             = 1000 * time.Millisecond
	DefaultScreenerWait         = 25 * time.Second
	// outboundPoll is how soon a call-start timer looks again when the
	// line is busy as it fires: callee speech under way or not yet
	// transcribed, or the agent speaking. It looks for at most one more
	// of its own duration (a burst of noise must not hold the call up for
	// ever) and then acts.
	outboundPoll = 200 * time.Millisecond
)

// OutboundTurnKind classifies a callee's opening turn(s) on an outbound call.
type OutboundTurnKind int

const (
	OutboundHuman OutboundTurnKind = iota
	OutboundVoicemail
	OutboundScreener
	// OutboundUnreachable is a recording saying the callee cannot be
	// reached at all: a carrier's intercept ("Your call cannot be
	// completed as dialed", "The number you have dialed is not in
	// service", "All circuits are busy"). Nothing is waiting for a beep
	// and there is no mailbox, so the call hangs up at once with
	// EndUnreachable and says nothing.
	OutboundUnreachable
)

// OutboundConfig configures in-process call-start handling for outbound calls.
type OutboundConfig struct {
	// WaitForCallee waits for the callee to speak before saying FirstMessage
	// (replaces Vapi's assistant-waits-for-user).
	WaitForCallee bool
	// SilentPickupAfter is how long WaitForCallee waits with no callee speech
	// before speaking FirstMessage anyway (default 3500ms when WaitForCallee is
	// true). It counts from the call connecting. Only words count as callee
	// speech: a noise that transcribes to nothing, an IgnoreText or under
	// MinConfidence is reported as an ignored turn and neither ends the wait
	// nor restarts it. Speech still under way as the wait runs out is given
	// until it ends to be classified.
	SilentPickupAfter time.Duration
	// SilentVoicemailAfter is how long after FirstMessage is heard with no callee
	// speech before VoicemailMessage is spoken and the call ends with EndVoicemail
	// (default 3000ms when VoicemailMessage is non-empty). It counts
	// from the moment the first message has been heard in full, and noise
	// (see SilentPickupAfter) does not start it over or cancel it.
	SilentVoicemailAfter time.Duration
	// BeepWait is how long to wait in silence after a voicemail greeting turn
	// before speaking VoicemailMessage (default 1000ms). Each further burst of
	// callee audio before it runs out starts the wait again from when that
	// burst's turn is over.
	BeepWait time.Duration
	// VoicemailMessage is spoken unbargeably when voicemail is detected or
	// SilentVoicemailAfter fires, then the call hangs up with EndVoicemail.
	// Empty hangs up with EndVoicemail as soon as voicemail is known, without
	// waiting for a beep and without speaking.
	VoicemailMessage string
	// ScreenerLine is spoken when ClassifyTurn returns OutboundScreener.
	// Empty speaks FirstMessage (or the model's greeting) in
	// outboundScreenerReply instead, then waits ScreenerWait in silence
	// (with idle reprompts suppressed) for a human or voicemail before
	// hanging up with EndSilenceTimeout.
	ScreenerLine string
	// ScreenerFollowup is spoken when a human answers after ScreenerLine,
	// before normal conversation resumes.
	ScreenerFollowup string
	// ScreenerWait bounds how long to wait after ScreenerLine for a human or
	// voicemail before hanging up (default 25s).
	ScreenerWait time.Duration
	// ClassifyTurn classifies a callee's opening turn(s) during call-start.
	// If nil, DefaultClassifyOutboundTurn is used.
	ClassifyTurn func(text string) OutboundTurnKind
}

func (o *OutboundConfig) defaults() {
	if o.WaitForCallee && o.SilentPickupAfter == 0 {
		o.SilentPickupAfter = DefaultSilentPickupAfter
	}
	if o.SilentVoicemailAfter == 0 && strings.TrimSpace(o.VoicemailMessage) != "" {
		o.SilentVoicemailAfter = DefaultSilentVoicemailAfter
	}
	if o.BeepWait == 0 {
		o.BeepWait = DefaultBeepWait
	}
	if o.ScreenerWait == 0 {
		o.ScreenerWait = DefaultScreenerWait
	}
	if o.ClassifyTurn == nil {
		o.ClassifyTurn = DefaultClassifyOutboundTurn
	}
}

func (o *OutboundConfig) validate() error {
	var errs []error
	for name, d := range map[string]time.Duration{
		"Outbound.SilentPickupAfter":    o.SilentPickupAfter,
		"Outbound.SilentVoicemailAfter": o.SilentVoicemailAfter,
		"Outbound.BeepWait":             o.BeepWait,
		"Outbound.ScreenerWait":         o.ScreenerWait,
	} {
		if d < 0 {
			errs = append(errs, fmt.Errorf("%s is negative", name))
		}
	}
	return errors.Join(errs...)
}

// The default classifier's tables, matched in this order on the caller's
// words (lower case, no punctuation). A host with its own phrases
// supplies ClassifyTurn.
//
// A voicemail service's beep cues: only a machine says them, so they win
// over everything else in the turn.
var defaultBeepPhrases = []string{
	"the tone",
	"the beep",
}

// A carrier's recordings that the callee cannot be reached. There is no
// beep to wait for and no mailbox to speak into.
var defaultUnreachablePhrases = []string{
	"call cannot be completed", // "Your call cannot be completed as dialed"
	"number you have dialed",   // "... is not in service" / "... has been changed"
	"not in service",
	"no longer in service",
	"has been disconnected",
	"circuits are busy",
}

var defaultScreenerPhrases = []string{
	"state your name and reason",
	"state your name and why",
	"say your name and why",
	"record your name and reason",
	"if you record your name",
	"see if this person is available",
	"please hold while i connect",
	"hold while i try to connect",
	"google call screen",
	"screening this call",
	"live voicemail",
	"ask why you're calling",
	"ask why you are calling",
	"who's calling and why",
	"who is calling and why",
}

// What a person says when they use a screener's or voicemail's words: a
// receptionist asking why the caller is calling, offering to take a
// message, or asking how they can help. These are checked before the
// screener and voicemail phrases, after the beep cues.
var defaultHumanPhrases = []string{
	"can i ask why you're calling",
	"may i ask why you're calling",
	"would you like to leave a message",
	"like to leave a message",
	"want to leave a message",
	"take a message",
	"how can i help",
	"how may i help",
	"can i help you",
}

var defaultVoicemailPhrases = []string{
	"voicemail",
	"voice mail",
	"mailbox",
	"leave a message",
	"leave your message",
	"record your message",
	// A machine speaks of "the person you are calling"; a receptionist
	// says a name or he/she, which is a person to talk to.
	"person you are calling",
	"person you're calling",
	"person you are trying to reach",
	"person you're trying to reach",
	"party you are calling",
	"party you're calling",
	"has been forwarded to",
	// A greeting in the first person.
	"i cannot take your call",
	"i can't take your call",
	"we cannot take your call",
	"we can't take your call",
	"are unavailable to take your call",
	"i can't come to the phone",
	"i cannot come to the phone",
	"finished recording",
	"you may hang up",
	"is not available",
}

// DefaultClassifyOutboundTurn classifies a callee's opening utterance as
// OutboundUnreachable, OutboundScreener, OutboundVoicemail, or
// OutboundHuman. Empty words are a person's. A receptionist's "She can't
// take your call right now, would you like to leave a message?" is a
// person; "I can't take your call right now" and "The person you are
// calling cannot take your call" are voicemail.
func DefaultClassifyOutboundTurn(text string) OutboundTurnKind {
	norm := strings.ReplaceAll(strings.Join(words(text), " "), "’", "'")
	if norm == "" {
		return OutboundHuman
	}
	switch {
	case hasPhrase(norm, defaultBeepPhrases):
		return OutboundVoicemail
	case hasPhrase(norm, defaultUnreachablePhrases):
		return OutboundUnreachable
	case hasPhrase(norm, defaultHumanPhrases):
		return OutboundHuman
	case hasPhrase(norm, defaultScreenerPhrases):
		return OutboundScreener
	case hasPhrase(norm, defaultVoicemailPhrases):
		return OutboundVoicemail
	}
	return OutboundHuman
}

func hasPhrase(norm string, phrases []string) bool {
	for _, p := range phrases {
		if strings.Contains(norm, p) {
			return true
		}
	}
	return false
}

type outboundPhase int

const (
	outboundInactive outboundPhase = iota
	outboundWaitCallee
	outboundOpening
	outboundVoicemailBeep
	outboundScreenerReply
	outboundScreenerFollowup
)

type outboundState struct {
	phase             outboundPhase
	calleeSpoke       bool // the callee said words (not noise) before the first message was answered
	silentVMArmed     bool
	screenerWaitArmed bool
	waiting           time.Duration // the wait the timer is on in this phase
	busyFor           time.Duration // how long that wait has held the line for already
}

func (c *call) outboundActive() bool {
	return c.ob.phase != outboundInactive
}

func (c *call) outboundSuppressIdle() bool {
	switch c.ob.phase {
	case outboundWaitCallee, outboundVoicemailBeep, outboundScreenerReply, outboundScreenerFollowup:
		return true
	case outboundOpening:
		return c.cfg.Outbound != nil && c.cfg.Outbound.SilentVoicemailAfter > 0 && !c.ob.calleeSpoke
	}
	return false
}

func (c *call) startFirstMessage() {
	switch {
	case c.cfg.FirstMessageFromModel:
		c.startOpening()
	case c.cfg.FirstMessage != "":
		c.job = c.startLine(c.cfg.FirstMessage, EntryFirst, c.cfg.FirstMessageInterruptible)
		if c.cfg.FirstMessageSuffix != nil {
			c.firstPrefix = c.job
		}
	}
}

func (c *call) initOutbound() {
	ob := c.cfg.Outbound
	if ob == nil {
		c.startFirstMessage()
		return
	}
	if ob.WaitForCallee {
		c.ob.phase = outboundWaitCallee
		if ob.SilentPickupAfter > 0 {
			c.armOutbound(ob.SilentPickupAfter)
		}
		return
	}
	c.ob.phase = outboundOpening
	c.startFirstMessage()
}

// armOutbound arms the call-start timer for a wait, and forgets how long
// an earlier wait held the line for.
func (c *call) armOutbound(d time.Duration) {
	c.ob.waiting, c.ob.busyFor = d, 0
	c.arm(timerOutbound, d)
}

// outboundBusy: callee speech is under way or not yet transcribed, or
// the agent (or a host's Say) is on the line.
func (c *call) outboundBusy() bool {
	return c.utt != nil || c.ep.Speaking() || c.inVoice || c.sttPending > 0 || c.agentActive()
}

// toVoicemail stops whatever the agent was saying and leaves the message
// once the beep has had BeepWait to come; with no message, it hangs up
// now.
func (c *call) toVoicemail() {
	ob := c.cfg.Outbound
	c.stopAgentForOutbound()
	if strings.TrimSpace(ob.VoicemailMessage) == "" {
		c.ob.phase = outboundInactive
		c.end(EndVoicemail, "")
		return
	}
	c.ob.phase = outboundVoicemailBeep
	c.armOutbound(ob.BeepWait)
}

// toScreener stops whatever the agent was saying and answers the
// screener with ScreenerLine (or FirstMessage when ScreenerLine is
// empty), then waits up to ScreenerWait in outboundScreenerReply
// (suppressing idle reprompts) for a human or voicemail.
func (c *call) toScreener() {
	ob := c.cfg.Outbound
	c.stopAgentForOutbound()
	// The call-start timer (the silent-pickup wait) ends here: a screener
	// has answered, so it must not fire while the screener's question is
	// still playing and start the first message over it.
	c.disarm(timerOutbound)
	c.ob.phase = outboundScreenerReply
	c.ob.screenerWaitArmed = false
	if strings.TrimSpace(ob.ScreenerLine) == "" {
		c.startFirstMessage()
		return
	}
	c.job = c.startLine(ob.ScreenerLine, EntrySay, false)
}

func (c *call) stopAgentForOutbound() {
	c.withdrawEarly("ended")
	c.dropIdleGen()
	c.disarm(timerIdle)
	c.disarm(timerSilence)
	c.disarm(timerResume)
	c.resume = nil
	c.firstPrefix = nil
	c.next = nil
	c.queued = nil
	if c.agentActive() {
		if j := c.job; j != nil {
			j.cut = true
			j.cancel()
			c.job = nil
		}
		for _, j := range c.says {
			j.cut = true
			j.cancel()
		}
		_ = c.clearLine()
		c.drainPlayed()
		c.dropMarks()
	}
}

func (c *call) afterOutbound(idleAgent *bool) {
	if c.ending != "" || c.held || c.cfg.Outbound == nil {
		return
	}
	ob := c.cfg.Outbound
	switch c.ob.phase {
	case outboundOpening:
		if *idleAgent && c.firstPrefix == nil && !c.ob.calleeSpoke && !c.ob.silentVMArmed && !c.outboundBusy() {
			c.ob.silentVMArmed = true
			if ob.SilentVoicemailAfter > 0 {
				c.armOutbound(ob.SilentVoicemailAfter)
			}
		}
	case outboundScreenerReply:
		if *idleAgent && c.firstPrefix == nil && !c.ob.screenerWaitArmed && !c.outboundBusy() {
			c.ob.screenerWaitArmed = true
			wait := ob.ScreenerWait
			if strings.TrimSpace(ob.ScreenerLine) == "" && (c.cfg.FirstMessage != "" || c.cfg.FirstMessageFromModel) && wait > 0 && wait <= time.Second {
				wait = DefaultScreenerWait
			}
			if wait > 0 {
				c.armOutbound(wait)
			}
		}
	case outboundScreenerFollowup:
		if *idleAgent {
			c.ob.phase = outboundInactive
			if ob.ScreenerFollowup != "" {
				c.job = c.startLine(ob.ScreenerFollowup, EntrySay, false)
				*idleAgent = false
			}
		}
	}
}

// onOutboundTimer acts on the call-start timer. The timer stays armed
// through each waiting phase, so that nothing the callee's audio does
// can leave the call silent with no timer to end it: speech under way
// only holds the timer up (for at most one more of its own duration).
func (c *call) onOutboundTimer() {
	if c.ending != "" || c.cfg.Outbound == nil {
		return
	}
	ob := c.cfg.Outbound
	if c.held { // picked up again once the call is resumed
		c.armOutbound(c.ob.waiting)
		return
	}
	if c.outboundBusy() && c.ob.busyFor < c.ob.waiting {
		c.ob.busyFor += outboundPoll
		c.arm(timerOutbound, outboundPoll)
		return
	}
	switch c.ob.phase {
	case outboundWaitCallee:
		c.ob.phase = outboundOpening
		c.startFirstMessage()
	case outboundOpening:
		if c.ob.calleeSpoke {
			c.disarm(timerOutbound)
			return
		}
		c.ob.phase = outboundInactive
		c.end(EndVoicemail, ob.VoicemailMessage)
	case outboundVoicemailBeep:
		c.ob.phase = outboundInactive
		c.end(EndVoicemail, ob.VoicemailMessage)
	case outboundScreenerReply:
		c.ob.phase = outboundInactive
		c.end(EndSilenceTimeout, "")
	}
}

func (c *call) onOutboundTurn(u *utterance, ct CallerTurn, text string, tr stt.Transcript, err error) bool {
	if !c.outboundActive() || c.cfg.Outbound == nil {
		return false
	}
	ob := c.cfg.Outbound
	// Nothing the callee said (an error, no words, an IgnoreText or a
	// transcript under MinConfidence): it is reported and changes nothing
	// else. It is not callee speech, so it neither ends the wait for the
	// callee nor cancels the silent-voicemail verdict, and the timer of
	// the phase goes on. In the beep wait it is one more burst of audio
	// after which the beep is given its time again.
	if c.ending != "" || err != nil || len(words(text)) == 0 ||
		(c.held || !c.agentActive() && c.ijReq == nil) && c.ignoredText(text, tr.Confidence) {
		ct.Ignored = true
		c.observe(ct)
		if c.ob.phase == outboundVoicemailBeep && c.utt == nil && c.sttPending == 0 {
			c.armOutbound(ob.BeepWait)
		}
		return true
	}

	if c.ob.phase == outboundVoicemailBeep {
		c.observe(ct)
		if c.utt == nil && c.sttPending == 0 {
			c.armOutbound(ob.BeepWait)
		}
		return true
	}

	classify := ob.ClassifyTurn
	if classify == nil {
		classify = DefaultClassifyOutboundTurn
	}
	kind := classify(text)

	switch c.ob.phase {
	case outboundWaitCallee, outboundOpening:
		c.ob.calleeSpoke = true
		switch kind {
		case OutboundUnreachable:
			c.observe(ct)
			c.ob.phase = outboundInactive
			c.disarm(timerOutbound)
			c.end(EndUnreachable, "")
		case OutboundVoicemail:
			c.observe(ct)
			c.toVoicemail()
		case OutboundScreener:
			c.observe(ct)
			c.toScreener()
		default:
			if c.agentActive() && c.interruptibleNow() && !u.bargedIn && !c.qualifies(text) {
				ct.Ignored = true
				c.observe(ct)
				return true
			}
			c.ob.phase = outboundInactive
			c.disarm(timerOutbound)
			switch {
			case c.held:
				c.observe(ct)
				c.queued = append(c.queued, text)
			case c.inToolWait() || c.ijReq != nil:
				ct.DuringTool = true
				c.observe(ct)
				c.interject = append(c.interject, text)
			case c.agentActive() && c.interruptibleNow() && !u.bargedIn:
				c.observe(ct)
				c.bargeIn(u, text)
				c.startTurn(pendingTurn{text: text, utt: u, reported: true})
			case c.agentActive() && !u.bargedIn:
				c.observe(ct)
				c.queued = append(c.queued, text)
			default:
				c.observe(ct)
				c.startTurn(pendingTurn{text: text, utt: u, reported: true})
			}
		}
		return true

	case outboundScreenerReply:
		switch kind {
		case OutboundUnreachable:
			c.observe(ct)
			c.ob.phase = outboundInactive
			c.disarm(timerOutbound)
			c.end(EndUnreachable, "")
		case OutboundVoicemail:
			c.observe(ct)
			c.toVoicemail()
		case OutboundScreener:
			c.observe(ct)
			c.toScreener()
		default:
			c.observe(ct)
			c.disarm(timerOutbound)
			if ob.ScreenerFollowup != "" {
				c.queued = append(c.queued, text)
				if c.job == nil && c.outstanding() == 0 {
					c.ob.phase = outboundInactive
					c.job = c.startLine(ob.ScreenerFollowup, EntrySay, false)
				} else {
					c.ob.phase = outboundScreenerFollowup
				}
				return true
			}
			c.ob.phase = outboundInactive
			if c.agentActive() {
				c.queued = append(c.queued, text)
			} else {
				c.startTurn(pendingTurn{text: text, utt: u, reported: true})
			}
		}
		return true

	case outboundScreenerFollowup:
		c.observe(ct)
		c.queued = append(c.queued, text)
		return true
	}

	return false
}
