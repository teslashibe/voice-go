package session_test

import (
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
)

// A screener's question runs past the silent-pickup wait (a real one lasts
// several seconds against a 3.5 s wait). After the call is classed as a
// screener it must say its screener line in full, stay up for the
// screener wait when nobody takes over, and never play the first message
// over the screener or ask the model. This pins that behaviour; on the fake
// line it passes with and without the timer fix in toScreener (a report
// from a staging run saw the call end early there).
func TestOutboundScreenerQuestionOutlastsTheSilentPickupWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		reply := func(int, llm.Request) []llm.Event {
			return text("I am calling to confirm your appointment for tomorrow.")
		}
		r := newRig(t, false, reply)
		qstt := &queueSTT{}
		qstt.push("Hi, please state your name and reason for calling")
		r.cfg.STT = qstt
		// SilentPickupAfter is left at its default (3.5 s); ScreenerWait is
		// 25 s, so a call nobody takes over must stay up that long.
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee: true,
			ScreenerLine:  "This is Cierra from TriFetch Clinic calling for Maria.",
			ScreenerWait:  25 * time.Second,
		}
		r.run()

		// The screener asks its question: from 0.6 s to 3.6 s.
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(3000 * time.Millisecond)
		r.hush(800 * time.Millisecond)

		r.waitFor("screener line heard in full", func() bool {
			says := r.entries(session.EntrySay)
			return len(says) == 1 && says[0].Text == "This is Cierra from TriFetch Clinic calling for Maria." && says[0].Heard
		})

		// Ten seconds on, nobody has taken the call: it is still up, the
		// first message has not been played over the screener, and the
		// model has not been asked.
		r.hush(10 * time.Second)
		select {
		case reason := <-r.done:
			t.Fatalf("the call ended %q during the screener's wait", reason)
		default:
		}
		if first := r.entries(session.EntryFirst); len(first) != 0 {
			t.Fatalf("the first message played over the screener: %+v", first)
		}
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("model called %d times during the screener's wait", n)
		}

		// It ends when the screener wait runs out, not before.
		r.hush(20 * time.Second)
		reason := r.end()
		if reason != session.EndSilenceTimeout {
			t.Fatalf("call ended %q, want %q", reason, session.EndSilenceTimeout)
		}
	})
}
