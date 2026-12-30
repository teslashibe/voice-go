package session_test

import (
	"context"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
)

// The phrases are synthetic, in the shapes real greetings have.

const (
	// silentWait is a SilentPickupAfter short enough to move a test past.
	silentWait = 2 * time.Second
	// noiseLevel is a burst of audio the detector hears as speech; the fake
	// transcriber (queued "") gives it no words.
	noiseLevel int16 = 4000
)

// silence is the hush that ends a turn after r.say.
const silence = 740 * time.Millisecond

func noiseSTT() *queueSTT {
	q := &queueSTT{}
	q.push("") // the burst
	return q
}

func callEndedAt(r *rig) time.Duration {
	for _, e := range r.list() {
		if c, ok := e.(session.CallEnded); ok {
			return c.At
		}
	}
	return -1
}

func firstAt(r *rig, kind session.EntryKind) time.Duration {
	if es := r.entries(kind); len(es) > 0 {
		return es[0].At
	}
	return -1
}

func firstHeard(r *rig) bool {
	first := r.entries(session.EntryFirst)
	return len(first) == 1 && first[0].Heard
}

func TestDefaultClassifyOutboundTurnPhrasings(t *testing.T) {
	cases := []struct {
		kind session.OutboundTurnKind
		text []string
	}{
		{session.OutboundVoicemail, []string{
			"The person you are calling is unavailable. Please stay on the line to leave a message.",
			"The person you're calling is unavailable. Please stay on the line for further options.",
			"Hi, you've reached Maria. Please leave a message after the tone.",
			"I can't come to the phone right now. Please leave your name and number after the beep.",
			"Hi, this is John. I can't come to the phone right now, so leave a message and I'll call you back.",
			"The person you are trying to reach is not available. Please leave a message at the tone.",
			"Your call has been forwarded to an automated voice messaging system. Please record your message.",
			"If you'd like to leave a message, please wait for the beep.",
			"I'll transfer you to voicemail.",
		}},
		{session.OutboundUnreachable, []string{
			"Your call cannot be completed as dialed. Please check the number and try again.",
			"The number you have dialed is not in service. Please check the number and try again.",
			"The number you have dialed has been disconnected.",
			"We're sorry, all circuits are busy now. Please try your call again later.",
			"The number you have dialed is no longer in service.",
		}},
		{session.OutboundScreener, []string{
			"Hi, please state your name and reason for calling.",
			"Hi, the person you're calling is using a screening service from Google. State your name and why you're calling.",
			"Please say your name and why you are calling.",
		}},
		{session.OutboundHuman, []string{
			"Hello?",
			"Hello, who is this?",
			"Who is this?",
			"Yes, who is this?",
			"She can't take your call right now, would you like to leave a message?",
			"Dr. Smith is not available right now. Can I take a message?",
			"May I ask who's calling?",
			"Can I ask why you're calling?",
			"How can I help you?",
			"Please stay on the line, I'll see if she's in.",
			"",
		}},
	}
	for _, c := range cases {
		for _, text := range c.text {
			if got := session.DefaultClassifyOutboundTurn(text); got != c.kind {
				t.Errorf("DefaultClassifyOutboundTurn(%q) = %v, want %v", text, got, c.kind)
			}
		}
	}
}

// A host's own classifier replaces the tables.
func TestOutboundHostClassifier(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Model answer.") })
		q := &queueSTT{}
		q.push("Hello there, my friend.") // a person's words to the tables
		r.cfg.STT = q
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:     true,
			SilentPickupAfter: silentWait,
			VoicemailMessage:  "Call us back.",
			ClassifyTurn: func(text string) session.OutboundTurnKind {
				if text == "Hello there, my friend." {
					return session.OutboundVoicemail
				}
				return session.DefaultClassifyOutboundTurn(text)
			},
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("voicemail turn", func() bool { return len(r.callerTurns()) == 1 })
		r.hush(1500 * time.Millisecond) // past the default BeepWait
		r.waitFor("voicemail message queued", func() bool { return len(r.line.Queued()) == 1 })
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times", len(r.model.requests()))
		}
		r.hush(2 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
	})
}

// An empty VoicemailMessage hangs up as soon as voicemail is known: no
// wait for the beep, nothing spoken, one hang-up.
func TestOutboundEmptyVoicemailMessageHangsUpWithoutSpeaking(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Hi, you've reached Maria, please leave a message after the tone.")
		r.cfg.STT = q
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee: true,
			BeepWait:      10 * time.Second, // long: the end must not wait for it
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 800*time.Millisecond)
		r.hush(silence)
		r.waitFor("greeting turn", func() bool { return len(r.callerTurns()) == 1 })
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		turn := r.callerTurns()[0]
		if at := callEndedAt(r); at < turn.End || at > turn.End+time.Second {
			t.Fatalf("call ended at %v, %v after the greeting's turn; BeepWait is 10s", at, at-turn.End)
		}
		if len(r.line.Queued()) != 0 || len(r.entries("")) != 0 {
			t.Fatalf("spoke: queued %v, entries %+v", r.line.Queued(), r.entries(""))
		}
		if len(r.model.requests()) != 0 || r.line.Hangups() != 1 {
			t.Fatalf("model %d, hangups %d", len(r.model.requests()), r.line.Hangups())
		}
	})
}

// The silent-voicemail path with an empty message hangs up without
// speaking.
func TestOutboundSilentVoicemailWithEmptyMessageHangsUpWithoutSpeaking(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:        true,
			SilentPickupAfter:    silentWait,
			SilentVoicemailAfter: time.Second,
		}
		r.run()
		synctest.Wait()
		r.hush(silentWait)             // SilentPickupAfter, counted from the call connecting
		r.hush(600 * time.Millisecond) // the first message plays
		r.waitFor("first message heard", func() bool { return firstHeard(r) })
		first := r.entries(session.EntryFirst)[0]
		heardUntil := first.At + first.Duration
		r.hush(2 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if at := callEndedAt(r); at < heardUntil+time.Second || at > heardUntil+1500*time.Millisecond {
			t.Fatalf("ended at %v; the first message was heard at %v and the verdict is due 1s later", at, heardUntil)
		}
		if n := len(r.line.Queued()); n != 1 || len(r.entries(session.EntryClosing)) != 0 {
			t.Fatalf("queued %d marks, closing %+v", n, r.entries(session.EntryClosing))
		}
		if r.line.Hangups() != 1 || len(r.model.requests()) != 0 {
			t.Fatalf("hangups %d, model %d", r.line.Hangups(), len(r.model.requests()))
		}
	})
}

// With an empty ScreenerLine nothing is said to the screener and the call
// does not wait in silence: the first message plays at once, and the
// voicemail behind the screener is still caught.
func TestOutboundEmptyScreenerLineSaysFirstMessageAndStillCatchesVoicemail(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Hi, please state your name and reason for calling.")
		q.push("Please leave a message after the tone.")
		r.cfg.STT = q
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			ScreenerWait:     30 * time.Second, // never: the call must not sit in it
			VoicemailMessage: "Hi Maria, this is Cierra. Please call us back.",
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("screener turn", func() bool { return len(r.callerTurns()) == 1 })
		said := r.callerTurns()[0]
		r.waitFor("first message queued", func() bool { return len(r.line.Queued()) == 1 })
		r.hush(600 * time.Millisecond) // it plays
		if at := firstAt(r, session.EntryFirst); at < said.End || at > said.End+500*time.Millisecond {
			t.Fatalf("first message at %v, screener's turn ended at %v", at, said.End)
		}
		if len(r.entries(session.EntrySay)) != 0 {
			t.Fatalf("said to the screener: %+v", r.entries(session.EntrySay))
		}
		// The voicemail behind the screener is caught and the message left.
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(3 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 2 || !closing[0].Heard || !closing[1].Heard ||
			closing[0].Text+closing[1].Text != "Hi Maria, this is Cierra.Please call us back." {
			t.Fatalf("closing %+v", closing)
		}
		if len(r.model.requests()) != 0 || r.line.Hangups() != 1 {
			t.Fatalf("model %d, hangups %d", len(r.model.requests()), r.line.Hangups())
		}
	})
}

// With an empty ScreenerLine a person who speaks after the screener is a
// normal first turn for the model.
func TestOutboundEmptyScreenerLineHandsPersonToModel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Hi Maria, this is Cierra.") })
		q := &queueSTT{}
		q.push("Hi, please state your name and reason for calling.")
		q.push("Hello, this is Maria.")
		r.cfg.STT = q
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{WaitForCallee: true, ScreenerWait: 30 * time.Second}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("screener turn", func() bool { return len(r.callerTurns()) == 1 })
		r.hush(600 * time.Millisecond) // the first message plays
		r.waitFor("first message heard", func() bool { return firstHeard(r) })
		r.hush(300 * time.Millisecond)
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(800 * time.Millisecond)
		r.waitFor("model turn", func() bool { return len(r.model.requests()) == 1 })
		var got []string
		for _, m := range r.model.requests()[0].Messages {
			got = append(got, m.Role+":"+m.Content)
		}
		want := "system:You answer the phone for a small office.|assistant:Hello, is Maria available?|user:Hello, this is Maria."
		if g := strings.Join(got, "|"); g != want {
			t.Fatalf("messages %q", g)
		}
		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
	})
}

// A burst of noise (audio with no words) at pickup is not callee speech:
// it neither ends the wait for the callee nor leaves the call silent.
func TestOutboundNoiseDoesNotEndSilentPickupWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		r.cfg.STT = noiseSTT()
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:        true,
			SilentPickupAfter:    silentWait,
			SilentVoicemailAfter: time.Second,
			VoicemailMessage:     "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()
		r.hush(500 * time.Millisecond)
		r.say(noiseLevel, 300*time.Millisecond)
		r.hush(silence)
		r.waitFor("noise reported", func() bool { return len(r.callerTurns()) == 1 })
		if turn := r.callerTurns()[0]; !turn.Ignored {
			t.Fatalf("noise was a turn: %+v", turn)
		}
		if len(r.line.Queued()) != 0 {
			t.Fatal("spoke before SilentPickupAfter")
		}
		r.hush(silentWait) // past SilentPickupAfter, counted from the call connecting
		r.waitFor("first message queued", func() bool { return len(r.line.Queued()) >= 1 })
		if at := firstAt(r, session.EntryFirst); at < silentWait || at > silentWait+500*time.Millisecond {
			t.Fatalf("first message at %v, want about %v", at, silentWait)
		}
		r.hush(3 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.entries(session.EntryClosing)) != 1 || len(r.model.requests()) != 0 {
			t.Fatalf("closing %+v, model %d", r.entries(session.EntryClosing), len(r.model.requests()))
		}
	})
}

// Noise after the first message does not count as the callee answering
// and cancel the silent-voicemail verdict.
func TestOutboundNoiseDoesNotCancelSilentVoicemail(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		r.cfg.STT = noiseSTT()
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			SilentVoicemailAfter: 2 * time.Second,
			VoicemailMessage:     "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()
		r.hush(time.Second)
		r.waitFor("first message heard", func() bool { return firstHeard(r) })
		first := r.entries(session.EntryFirst)[0]
		heardUntil := first.At + first.Duration
		r.hush(500 * time.Millisecond)
		r.say(noiseLevel, 300*time.Millisecond)
		r.hush(silence)
		r.waitFor("noise reported", func() bool { return len(r.callerTurns()) == 1 })
		if len(r.model.requests()) != 0 || len(r.line.Queued()) != 1 {
			t.Fatalf("model %d, queued %d", len(r.model.requests()), len(r.line.Queued()))
		}
		r.hush(3 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		// The verdict is due 2s after the first message was heard. The
		// noise held the timer only until its turn was over, and then the
		// verdict ran: the call is over within a second of its due time.
		if at := callEndedAt(r); at < heardUntil+2*time.Second || at > heardUntil+4*time.Second {
			t.Fatalf("ended at %v; the verdict was due %v after the first message", at, heardUntil)
		}
		if len(r.model.requests()) != 0 || r.line.Hangups() != 1 {
			t.Fatalf("model %d, hangups %d", len(r.model.requests()), r.line.Hangups())
		}
	})
}

// Noise that keeps going past SilentPickupAfter holds the first message
// for at most one more wait; then the first message plays anyway.
func TestOutboundContinuousNoiseDoesNotStallFirstMessage(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		r.cfg.STT = noiseSTT()
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:     true,
			SilentPickupAfter: silentWait,
		}
		r.run()
		synctest.Wait()
		// As much noise as the whole wait: the wait is held for it.
		r.say(noiseLevel, silentWait)
		synctest.Wait()
		if len(r.line.Queued()) != 0 {
			t.Fatal("first message played into noise still under way")
		}
		// As much noise again: the first message plays anyway.
		r.say(noiseLevel, silentWait)
		synctest.Wait()
		r.waitFor("first message queued", func() bool { return len(r.line.Queued()) == 1 })
		if at := firstAt(r, session.EntryFirst); at > 2*silentWait+2*time.Second {
			t.Fatalf("first message at %v, want by about %v", at, 2*silentWait)
		}
		r.line.CloseInbound()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
	})
}

// A noise after ScreenerLine does not disarm ScreenerWait: the call ends
// when it runs out, without a word to the model or the caller.
func TestOutboundScreenerWaitSurvivesNoise(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Hi, please state your name and reason for calling.")
		q.push("")
		r.cfg.STT = q
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee: true,
			ScreenerLine:  "This is Cierra calling for Maria.",
			ScreenerWait:  2 * time.Second,
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("screener line queued", func() bool { return len(r.line.Queued()) == 1 })
		r.hush(600 * time.Millisecond) // it plays
		r.waitFor("screener line heard", func() bool {
			says := r.entries(session.EntrySay)
			return len(says) == 1 && says[0].Heard
		})
		line := r.entries(session.EntrySay)[0]
		due := line.At + line.Duration + 2*time.Second
		r.hush(300 * time.Millisecond)
		r.say(noiseLevel, 300*time.Millisecond)
		r.hush(silence)
		r.waitFor("noise reported", func() bool { return len(r.callerTurns()) == 2 })
		r.hush(5 * time.Second)
		if reason := r.end(); reason != session.EndSilenceTimeout {
			t.Fatalf("reason %q, want %q", reason, session.EndSilenceTimeout)
		}
		if at := callEndedAt(r); at < due || at > due+1500*time.Millisecond {
			t.Fatalf("ended at %v; ScreenerWait ran out at about %v", at, due)
		}
		if len(r.model.requests()) != 0 || len(r.entries(session.EntryClosing)) != 0 || r.line.Hangups() != 1 {
			t.Fatalf("model %d, closing %+v, hangups %d", len(r.model.requests()), r.entries(session.EntryClosing), r.line.Hangups())
		}
	})
}

// A burst of audio within BeepWait starts the wait again from the end of
// its turn, so the message is not spoken over what may be more greeting.
func TestOutboundBeepWaitRestartsOnAudioWithinIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Hi, you've reached Maria, please leave a message after the tone.")
		q.push("")
		r.cfg.STT = q
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			BeepWait:         2 * time.Second,
			VoicemailMessage: "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("greeting turn", func() bool { return len(r.callerTurns()) == 1 })
		r.callerTurns()
		r.hush(500 * time.Millisecond)
		r.say(noiseLevel, 300*time.Millisecond)
		r.hush(silence)
		r.waitFor("burst turn", func() bool { return len(r.callerTurns()) == 2 })
		burst := r.callerTurns()[1]
		if len(r.line.Queued()) != 0 {
			t.Fatal("message queued before BeepWait ran out")
		}
		// Within 2s of the burst's turn the message is still not due.
		r.hush(1500 * time.Millisecond)
		if len(r.line.Queued()) != 0 {
			t.Fatal("message queued less than BeepWait after the burst's turn")
		}
		r.hush(1300 * time.Millisecond) // past BeepWait from the burst's turn, and the message plays
		synctest.Wait()
		if len(r.line.Queued()) != 1 {
			t.Fatalf("message not queued: %v", r.line.Queued())
		}
		if at := firstAt(r, session.EntryClosing); at < burst.End+2*time.Second-100*time.Millisecond {
			t.Fatalf("message at %v; the burst's turn ended at %v and BeepWait is 2s", at, burst.End)
		}
		r.hush(2 * time.Second)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
	})
}

// A carrier's recording that the callee can't be reached hangs up at
// once: no beep wait, no message, nothing to the model.
func TestOutboundUnreachableHangsUpAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Your call cannot be completed as dialed. Please check the number and try again.")
		r.cfg.STT = q
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			BeepWait:         10 * time.Second,
			VoicemailMessage: "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("recording turn", func() bool { return len(r.callerTurns()) == 1 })
		if reason := r.end(); reason != session.EndUnreachable {
			t.Fatalf("reason %q, want %q", reason, session.EndUnreachable)
		}
		if at := callEndedAt(r); at > r.callerTurns()[0].End+time.Second {
			t.Fatalf("ended at %v, more than a second after the recording's turn", at)
		}
		if len(r.line.Queued()) != 0 || len(r.model.requests()) != 0 || r.line.Hangups() != 1 {
			t.Fatalf("queued %d, model %d, hangups %d", len(r.line.Queued()), len(r.model.requests()), r.line.Hangups())
		}
	})
}

// With FirstMessageFromModel, WaitForCallee holds the model's greeting
// until the silent wait is over; no model request goes out before it.
func TestOutboundModelOpeningWaitsForCallee(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Hi, this is Cierra.") })
		r.cfg.FirstMessageFromModel = true
		r.cfg.Outbound = &session.OutboundConfig{WaitForCallee: true, SilentPickupAfter: silentWait}
		r.run()
		synctest.Wait()
		r.hush(silentWait - 500*time.Millisecond)
		if n := len(r.model.requests()); n != 0 {
			t.Fatalf("model asked %d times before the silent wait was over", n)
		}
		r.hush(time.Second)
		r.waitFor("opening asked", func() bool { return len(r.model.requests()) == 1 })
		r.waitFor("opening heard", func() bool { return firstHeard(r) })
		if at := firstAt(r, session.EntryFirst); at < silentWait {
			t.Fatalf("opening at %v", at)
		}
		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
	})
}

// A recovery hint's fixed reply belongs to the normal loop. While the
// outbound controller owns call-start it is not spoken, and the wait
// goes on to the first message.
func TestOutboundFixedReplyHintDoesNotSpeakDuringWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		r.cfg.STT = recoverySTT(func(context.Context, []int16, string) (stt.Transcript, error) {
			return stt.Transcript{RecoveryHint: "unclear"}, nil
		})
		r.cfg.FixedReply = func(stt.Transcript) string { return "Please repeat. Take your time." }
		r.cfg.BargeIn.FixedReplyHints = []string{"unclear"}
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{WaitForCallee: true, SilentPickupAfter: silentWait}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("hinted turn", func() bool { return len(r.callerTurns()) == 1 })
		r.hush(silentWait)
		r.waitFor("first message queued", func() bool { return len(r.line.Queued()) == 1 })
		if got := r.entries(session.EntryResume); len(got) != 0 {
			t.Fatalf("fixed reply spoken during the wait: %+v", got)
		}
		if len(r.line.Queued()) != 1 {
			t.Fatalf("queued %d marks", len(r.line.Queued()))
		}
		r.line.CloseInbound()
		r.end()
	})
}

// On EndVoicemail nothing the callee says during the message reaches the
// model, and the hang-up is asked for once.
func TestOutboundEndVoicemailStopsPendingTurnsAndHangsUpOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Never.") })
		q := &queueSTT{}
		q.push("Please leave a message after the tone.")
		q.push("Wait, don't hang up, I'm here.") // never transcribed: the call is ending
		r.cfg.STT = q
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			BeepWait:         time.Second,
			VoicemailMessage: "Hi Maria. This is Cierra. Please call us back.",
		}
		r.run()
		synctest.Wait()
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(silence)
		r.waitFor("greeting turn", func() bool { return len(r.callerTurns()) == 1 })
		r.hush(1500 * time.Millisecond) // past BeepWait
		r.waitFor("voicemail message queued", func() bool { return len(r.line.Queued()) == 3 })
		// A person's words while the message plays: nothing comes of them,
		// as the call is already ending.
		r.say(lvlTuesday, 300*time.Millisecond)
		r.hush(2 * time.Second)
		synctest.Wait()
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times", len(r.model.requests()))
		}
		if turns := r.callerTurns(); len(turns) != 1 {
			t.Fatalf("caller turns %+v", turns)
		}
		if r.line.Hangups() != 1 || len(r.line.Clears()) != 0 {
			t.Fatalf("hangups %d, clears %d", r.line.Hangups(), len(r.line.Clears()))
		}
	})
}
