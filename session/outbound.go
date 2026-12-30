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
	DefaultSilentPickupAfter = 3500 * time.Millisecond
	DefaultBeepWait          = 1000 * time.Millisecond
	DefaultScreenerWait      = 25 * time.Second
)

// OutboundTurnKind classifies a callee's opening turn(s) on an outbound call.
type OutboundTurnKind int

const (
	OutboundHuman OutboundTurnKind = iota
	OutboundVoicemail
	OutboundScreener
)

// OutboundConfig configures in-process call-start handling for outbound calls.
type OutboundConfig struct {
	// WaitForCallee waits for the callee to speak before saying FirstMessage
	// (replaces Vapi's assistant-waits-for-user).
	WaitForCallee bool
	// SilentPickupAfter is how long WaitForCallee waits with no callee speech
	// before speaking FirstMessage anyway (default 3500ms when WaitForCallee is true).
	SilentPickupAfter time.Duration
	// SilentVoicemailAfter is how long after FirstMessage is heard with no callee
	// speech before VoicemailMessage is spoken and the call ends with EndVoicemail
	// (0 disables silent-pickup voicemail; e.g. 3000ms for Cierra).
	SilentVoicemailAfter time.Duration
	// BeepWait is how long to wait in silence after a voicemail greeting turn
	// before speaking VoicemailMessage (default 1000ms).
	BeepWait time.Duration
	// VoicemailMessage is spoken unbargeably when voicemail is detected or
	// SilentVoicemailAfter fires, then the call hangs up with EndVoicemail.
	VoicemailMessage string
	// ScreenerLine is spoken when ClassifyTurn returns OutboundScreener.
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

var defaultScreenerPhrases = []string{
	"state your name and reason",
	"say your name and why",
	"google call screen",
	"screening this call",
	"live voicemail",
	"ask why you're calling",
	"ask why you are calling",
	"who's calling and why",
	"who is calling and why",
}

var defaultVoicemailPhrases = []string{
	"leave a message",
	"leave your message",
	"at the tone",
	"after the tone",
	"at the beep",
	"after the beep",
	"voicemail",
	"voice mail",
	"mailbox is full",
	"cannot take your call",
	"can't take your call",
	"unavailable to take your call",
	"person you are trying to reach",
	"person you're trying to reach",
	"has been forwarded to",
	"is not available",
	"record your message",
}

// DefaultClassifyOutboundTurn classifies a callee's opening utterance as
// OutboundScreener, OutboundVoicemail, or OutboundHuman.
func DefaultClassifyOutboundTurn(text string) OutboundTurnKind {
	norm := strings.ReplaceAll(strings.Join(words(text), " "), "’", "'")
	if norm == "" {
		return OutboundHuman
	}
	for _, p := range defaultScreenerPhrases {
		if strings.Contains(norm, p) {
			return OutboundScreener
		}
	}
	for _, p := range defaultVoicemailPhrases {
		if strings.Contains(norm, p) {
			return OutboundVoicemail
		}
	}
	return OutboundHuman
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
	calleeSpoke       bool
	silentVMArmed     bool
	screenerWaitArmed bool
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
			c.arm(timerOutbound, ob.SilentPickupAfter)
		}
		return
	}
	c.ob.phase = outboundOpening
	c.startFirstMessage()
}

func (c *call) onOutboundSpeechStart() {
	switch c.ob.phase {
	case outboundWaitCallee, outboundOpening:
		c.ob.calleeSpoke = true
		c.disarm(timerOutbound)
	case outboundVoicemailBeep, outboundScreenerReply:
		c.disarm(timerOutbound)
	}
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
		if *idleAgent && c.firstPrefix == nil && !c.ob.calleeSpoke && !c.ob.silentVMArmed {
			c.ob.silentVMArmed = true
			if ob.SilentVoicemailAfter > 0 {
				c.arm(timerOutbound, ob.SilentVoicemailAfter)
			}
		}
	case outboundScreenerReply:
		if *idleAgent && !c.ob.screenerWaitArmed {
			c.ob.screenerWaitArmed = true
			if ob.ScreenerWait > 0 {
				c.arm(timerOutbound, ob.ScreenerWait)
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

func (c *call) onOutboundTimer() {
	if c.ending != "" || c.held || c.cfg.Outbound == nil {
		return
	}
	ob := c.cfg.Outbound
	switch c.ob.phase {
	case outboundWaitCallee:
		if c.utt != nil || c.ep.Speaking() || c.inVoice || c.sttPending > 0 {
			return
		}
		c.ob.phase = outboundOpening
		c.startFirstMessage()
	case outboundOpening:
		if c.ob.calleeSpoke || c.utt != nil || c.ep.Speaking() || c.inVoice || c.sttPending > 0 {
			return
		}
		c.ob.phase = outboundInactive
		c.end(EndVoicemail, ob.VoicemailMessage)
	case outboundVoicemailBeep:
		if c.utt != nil || c.ep.Speaking() || c.inVoice || c.sttPending > 0 {
			c.arm(timerOutbound, ob.BeepWait)
			return
		}
		c.ob.phase = outboundInactive
		c.end(EndVoicemail, ob.VoicemailMessage)
	case outboundScreenerReply:
		if c.utt != nil || c.ep.Speaking() || c.inVoice || c.sttPending > 0 {
			return
		}
		c.ob.phase = outboundInactive
		c.end(EndSilenceTimeout, "")
	}
}

func (c *call) onOutboundTurn(u *utterance, ct CallerTurn, text string, tr stt.Transcript, err error) bool {
	if !c.outboundActive() || c.cfg.Outbound == nil {
		return false
	}
	ob := c.cfg.Outbound
	if c.ending != "" || err != nil || len(words(text)) == 0 {
		ct.Ignored = true
		c.observe(ct)
		if c.ob.phase == outboundVoicemailBeep && c.utt == nil && c.sttPending == 0 {
			c.arm(timerOutbound, ob.BeepWait)
		}
		return true
	}
	if (!c.agentActive() && c.ijReq == nil || c.held) && c.ignoredText(text, tr.Confidence) {
		ct.Ignored = true
		c.observe(ct)
		if c.ob.phase == outboundVoicemailBeep && c.utt == nil && c.sttPending == 0 {
			c.arm(timerOutbound, ob.BeepWait)
		}
		return true
	}

	if c.ob.phase == outboundVoicemailBeep {
		c.observe(ct)
		if c.utt == nil && c.sttPending == 0 {
			c.arm(timerOutbound, ob.BeepWait)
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
		switch kind {
		case OutboundVoicemail:
			c.observe(ct)
			c.stopAgentForOutbound()
			c.ob.phase = outboundVoicemailBeep
			c.arm(timerOutbound, ob.BeepWait)
			return true
		case OutboundScreener:
			c.observe(ct)
			c.stopAgentForOutbound()
			c.ob.phase = outboundScreenerReply
			c.ob.screenerWaitArmed = false
			c.disarm(timerOutbound)
			if ob.ScreenerLine != "" {
				c.job = c.startLine(ob.ScreenerLine, EntrySay, false)
			} else if ob.ScreenerWait > 0 {
				c.ob.screenerWaitArmed = true
				c.arm(timerOutbound, ob.ScreenerWait)
			}
			return true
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
			return true
		}

	case outboundScreenerReply:
		switch kind {
		case OutboundVoicemail:
			c.observe(ct)
			c.stopAgentForOutbound()
			c.ob.phase = outboundVoicemailBeep
			c.arm(timerOutbound, ob.BeepWait)
			return true
		case OutboundScreener:
			c.observe(ct)
			c.stopAgentForOutbound()
			c.ob.screenerWaitArmed = false
			c.disarm(timerOutbound)
			if ob.ScreenerLine != "" {
				c.job = c.startLine(ob.ScreenerLine, EntrySay, false)
			} else if ob.ScreenerWait > 0 {
				c.ob.screenerWaitArmed = true
				c.arm(timerOutbound, ob.ScreenerWait)
			}
			return true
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
			return true
		}

	case outboundScreenerFollowup:
		c.observe(ct)
		c.queued = append(c.queued, text)
		return true
	}

	return false
}
