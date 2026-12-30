package session_test

import (
	"context"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/stt"
)

type queueSTT struct {
	mu    sync.Mutex
	texts []string
}

func (q *queueSTT) push(texts ...string) {
	q.mu.Lock()
	q.texts = append(q.texts, texts...)
	q.mu.Unlock()
}

func (q *queueSTT) Transcribe(_ context.Context, _ []int16, _ string) (stt.Transcript, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if len(q.texts) == 0 {
		return stt.Transcript{}, nil
	}
	t := q.texts[0]
	q.texts = q.texts[1:]
	return stt.Transcript{Text: t}, nil
}

func TestDefaultClassifyOutboundTurn(t *testing.T) {
	for _, s := range []string{
		"Hi, you've reached Maria, please leave a message after the tone.",
		"Please leave your message at the tone.",
		"Record your message at the beep.",
		"You have reached the voicemail of John.",
		"This voice mail box is not set up.",
		"The mailbox is full and cannot accept messages.",
		"I cannot take your call right now.",
		"The person you are trying to reach is not available.",
		"Your call has been forwarded to an automated voice messaging system.",
		"We are unavailable to take your call.",
	} {
		if got := session.DefaultClassifyOutboundTurn(s); got != session.OutboundVoicemail {
			t.Errorf("DefaultClassifyOutboundTurn(%q) = %v, want OutboundVoicemail", s, got)
		}
	}

	for _, s := range []string{
		"Hi, please state your name and reason for calling.",
		"Please say your name and why you are calling.",
		"Hi, the person you're calling is using a screening service from Google. Google Call Screen will get a copy.",
		"An assistant is screening this call.",
		"Live Voicemail: ask why you're calling.",
		"Can you tell me who's calling and why?",
	} {
		if got := session.DefaultClassifyOutboundTurn(s); got != session.OutboundScreener {
			t.Errorf("DefaultClassifyOutboundTurn(%q) = %v, want OutboundScreener", s, got)
		}
	}

	for _, s := range []string{
		"Hello?",
		"Hi, this is Maria speaking.",
		"Yes, who is this?",
		"Good morning.",
	} {
		if got := session.DefaultClassifyOutboundTurn(s); got != session.OutboundHuman {
			t.Errorf("DefaultClassifyOutboundTurn(%q) = %v, want OutboundHuman", s, got)
		}
	}
}

// 1. WaitForCallee: human says "Hello?" within 1s -> normal turn runs.
func TestOutboundWaitForCalleeHumanAnswersQuickly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Hi Maria, this is Cierra calling from the clinic.")
		})
		qstt := &queueSTT{}
		qstt.push("Hello?")
		r.cfg.STT = qstt
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:        true,
			SilentPickupAfter:    3500 * time.Millisecond,
			SilentVoicemailAfter: 3000 * time.Millisecond,
			VoicemailMessage:     "Hi Maria, please call us back.",
		}
		r.run()

		// 500ms of silence (within 1s), then human says "Hello?".
		r.hush(500 * time.Millisecond)
		if len(r.entries(session.EntryFirst)) != 0 {
			t.Fatal("FirstMessage played before SilentPickupAfter")
		}
		r.say(lvlChange, 400*time.Millisecond)
		r.hush(800 * time.Millisecond)

		r.waitFor("normal model turn", func() bool { return len(r.model.requests()) == 1 })
		r.hush(time.Second)
		r.waitFor("reply heard", func() bool { return len(r.entries(session.EntryReply)) == 1 })

		reqs := r.model.requests()
		msgs := reqs[0].Messages
		if last := msgs[len(msgs)-1]; last.Role != "user" || last.Content != "Hello?" {
			t.Fatalf("unexpected model messages: %+v", msgs)
		}

		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q, want %q", reason, session.EndLineClosed)
		}
	})
}

// 2. WaitForCallee: silent pickup for 3.5s -> FirstMessage plays -> 3.0s silence -> VoicemailMessage plays -> hangs up with EndVoicemail.
func TestOutboundWaitForCalleeSilentPickupThenSilentVoicemail(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Should not be called.")
		})
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:        true,
			SilentPickupAfter:    3500 * time.Millisecond,
			SilentVoicemailAfter: 3000 * time.Millisecond,
			VoicemailMessage:     "Hi Maria, this is Cierra. Please call us back.",
		}
		r.run()
		synctest.Wait()

		// Advance 3.5s of silence: FirstMessage should start.
		r.hush(3500 * time.Millisecond)
		r.waitFor("first message queued", func() bool { return len(r.line.Queued()) == 1 })
		// Let FirstMessage (400ms) finish playing so its mark is reported.
		r.hush(500 * time.Millisecond)
		r.waitFor("first message heard", func() bool {
			first := r.entries(session.EntryFirst)
			return len(first) == 1 && first[0].Heard
		})

		// Advance 3.0s of silence after FirstMessage is heard: VoicemailMessage should play and hang up.
		r.hush(4000 * time.Millisecond)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times, want 0", len(r.model.requests()))
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 2 || !closing[0].Heard || !closing[1].Heard {
			t.Fatalf("voicemail closing entries: %+v", closing)
		}
		if r.line.Hangups() != 1 {
			t.Fatalf("hangups = %d, want 1", r.line.Hangups())
		}
	})
}

// 3. WaitForCallee: silent pickup for 3.5s -> FirstMessage plays -> human responds within 1.5s -> normal conversation continues (no voicemail).
func TestOutboundWaitForCalleeSilentPickupThenHumanResponds(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Great, I have your reminder ready.")
		})
		qstt := &queueSTT{}
		qstt.push("Yes, this is Maria.")
		r.cfg.STT = qstt
		r.cfg.FirstMessage = "Hello, is Maria available?"
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:        true,
			SilentPickupAfter:    3500 * time.Millisecond,
			SilentVoicemailAfter: 3000 * time.Millisecond,
			VoicemailMessage:     "Hi Maria, please call us back.",
		}
		r.run()

		// 3.5s silent pickup -> FirstMessage (400ms) plays.
		r.hush(4000 * time.Millisecond)
		r.waitFor("first message heard", func() bool {
			first := r.entries(session.EntryFirst)
			return len(first) == 1 && first[0].Heard
		})

		// 1.0s later (within 1.5s, well before 3.0s SilentVoicemailAfter), human responds.
		r.hush(1000 * time.Millisecond)
		r.say(lvlChange, 500*time.Millisecond)
		r.hush(800 * time.Millisecond)

		r.waitFor("model turn after human response", func() bool { return len(r.model.requests()) == 1 })
		// Advance past when SilentVoicemailAfter would have fired to verify it was disarmed.
		r.hush(3000 * time.Millisecond)
		r.waitFor("reply heard", func() bool {
			rep := r.entries(session.EntryReply)
			return len(rep) == 1 && rep[0].Heard
		})
		if len(r.entries(session.EntryClosing)) != 0 {
			t.Fatalf("unexpected voicemail closing entries: %+v", r.entries(session.EntryClosing))
		}

		msgs := r.model.requests()[0].Messages
		if len(msgs) != 3 || msgs[1].Content != "Hello, is Maria available?" || msgs[2].Content != "Yes, this is Maria." {
			t.Fatalf("unexpected messages: %+v", msgs)
		}

		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q, want %q", reason, session.EndLineClosed)
		}
	})
}

// 4. Voicemail greeting ("Hi, you've reached Maria, please leave a message after the tone") ->
// waits BeepWait (1.0s) -> plays VoicemailMessage unbargeably -> hangs up with EndVoicemail (and model is never called).
func TestOutboundVoicemailGreetingWaitsBeepAndPlaysUnbargeably(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Should never run.")
		})
		qstt := &queueSTT{}
		qstt.push(
			"Hi, you've reached Maria, please leave a message after the tone",
			"beep interrupt attempt",
		)
		r.cfg.STT = qstt
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			BeepWait:         1000 * time.Millisecond,
			VoicemailMessage: "Hi Maria, this is Cierra calling from the clinic. Please give us a call back.",
		}
		r.run()
		synctest.Wait()

		r.say(lvlChange, 800*time.Millisecond)
		r.hush(740 * time.Millisecond) // end of voicemail greeting utterance (22 * 32ms = 704ms)
		r.waitFor("voicemail greeting turn observed", func() bool { return len(r.callerTurns()) == 1 })

		// At 500ms into BeepWait, VoicemailMessage must not have started yet.
		r.hush(500 * time.Millisecond)
		if len(r.line.Queued()) != 0 {
			t.Fatalf("queued %d marks before BeepWait elapsed", len(r.line.Queued()))
		}

		// Complete the remaining 500ms of BeepWait (1.0s total after greeting turn end).
		r.hush(550 * time.Millisecond)
		r.waitFor("voicemail message queued", func() bool { return len(r.line.Queued()) == 2 })

		// Attempt to barge in while VoicemailMessage is playing; it must be unbargeable.
		r.say(lvlTuesday, 500*time.Millisecond)
		r.hush(1000 * time.Millisecond)

		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times, want 0", len(r.model.requests()))
		}
		if len(r.line.Clears()) != 0 {
			t.Fatalf("voicemail message was cleared: %d clears", len(r.line.Clears()))
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 2 || !closing[0].Heard || !closing[1].Heard {
			t.Fatalf("closing entries: %+v", closing)
		}
		if r.line.Hangups() != 1 {
			t.Fatalf("hangups = %d, want 1", r.line.Hangups())
		}
	})
}

// 5. Multi-part voicemail greeting (two utterances 500ms apart) -> BeepWait resets on second utterance ->
// plays VoicemailMessage after greeting finishes -> EndVoicemail.
func TestOutboundMultiPartVoicemailGreetingResetsBeepWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Should never run.")
		})
		qstt := &queueSTT{}
		qstt.push(
			"Hi, you've reached Maria's voicemail.",
			"Please leave a message after the tone.",
		)
		r.cfg.STT = qstt
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			BeepWait:         1000 * time.Millisecond,
			VoicemailMessage: "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()

		// Utterance 1 ends after endpointer silence (704ms).
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(740 * time.Millisecond)
		r.waitFor("first voicemail utterance observed", func() bool { return len(r.callerTurns()) == 1 })

		// 500ms after Utterance 1 ended (before 1000ms BeepWait expires), Utterance 2 begins!
		r.hush(500 * time.Millisecond)
		if len(r.line.Queued()) != 0 {
			t.Fatal("VoicemailMessage started before BeepWait")
		}
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(740 * time.Millisecond) // Utterance 2 ends here; BeepWait (1000ms) resets from here.
		r.waitFor("second voicemail utterance observed", func() bool { return len(r.callerTurns()) == 2 })

		// 600ms after Utterance 2 ended (would be >1000ms after Utterance 1, but <1000ms after Utterance 2):
		// VoicemailMessage must STILL not have started because BeepWait reset!
		r.hush(600 * time.Millisecond)
		if len(r.line.Queued()) != 0 {
			t.Fatal("VoicemailMessage started before reset BeepWait elapsed")
		}

		// Finish remaining 400ms of BeepWait + playback time.
		r.hush(1000 * time.Millisecond)
		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times, want 0", len(r.model.requests()))
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 1 || closing[0].Text != "Hi Maria, please call us back." || !closing[0].Heard {
			t.Fatalf("closing entries: %+v", closing)
		}
	})
}

// 6. Call screener ("Hi, please state your name and reason for calling") -> plays ScreenerLine ->
// human picks up ("Hello, this is Maria") -> plays ScreenerFollowup -> normal turn runs.
func TestOutboundCallScreenerThenHumanPickup(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("I am calling to confirm your appointment for tomorrow.")
		})
		qstt := &queueSTT{}
		qstt.push(
			"Hi, please state your name and reason for calling",
			"Hello, this is Maria",
		)
		r.cfg.STT = qstt
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    true,
			ScreenerLine:     "This is Cierra from TriFetch Clinic calling for Maria.",
			ScreenerFollowup: "Hi Maria, thanks for taking my call.",
			ScreenerWait:     25 * time.Second,
		}
		r.run()

		// Screener speaks.
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(800 * time.Millisecond)

		// ScreenerLine should play, and model should NOT be called yet.
		r.waitFor("screener line queued", func() bool { return len(r.line.Queued()) == 1 })
		r.hush(500 * time.Millisecond)
		r.waitFor("screener line heard", func() bool {
			says := r.entries(session.EntrySay)
			return len(says) == 1 && says[0].Text == "This is Cierra from TriFetch Clinic calling for Maria." && says[0].Heard
		})
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called during screener: %d", len(r.model.requests()))
		}

		// 3 seconds later (while waiting in ScreenerWait), Maria picks up.
		r.hush(3 * time.Second)
		r.say(lvlTuesday, 600*time.Millisecond)
		r.hush(800 * time.Millisecond)

		// ScreenerFollowup plays, then normal model turn runs and replies.
		r.hush(2 * time.Second)
		r.waitFor("model turn after screener followup", func() bool { return len(r.model.requests()) == 1 })
		r.waitFor("model reply heard", func() bool {
			rep := r.entries(session.EntryReply)
			return len(rep) == 1 && rep[0].Heard
		})

		says := r.entries(session.EntrySay)
		if len(says) != 2 ||
			says[0].Text != "This is Cierra from TriFetch Clinic calling for Maria." || !says[0].Heard ||
			says[1].Text != "Hi Maria, thanks for taking my call." || !says[1].Heard {
			t.Fatalf("unexpected screener entries: %+v", says)
		}

		msgs := r.model.requests()[0].Messages
		var got []string
		for _, m := range msgs {
			got = append(got, m.Role+":"+m.Content)
		}
		if last := msgs[len(msgs)-1]; last.Role != "user" || last.Content != "Hello, this is Maria" {
			t.Fatalf("unexpected model messages: %s", strings.Join(got, " | "))
		}

		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q, want %q", reason, session.EndLineClosed)
		}
	})
}

func TestOutboundWithoutWaitForCalleeStillHandlesVoicemailAndScreener(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event {
			return text("Should never run.")
		})
		qstt := &queueSTT{}
		qstt.push("The person you are trying to reach is not available. Please leave a message at the tone.")
		r.cfg.STT = qstt
		r.cfg.FirstMessage = "Hi, this is Cierra."
		r.cfg.Outbound = &session.OutboundConfig{
			WaitForCallee:    false,
			BeepWait:         1000 * time.Millisecond,
			VoicemailMessage: "Hi Maria, please call us back.",
		}
		r.run()
		synctest.Wait()

		// FirstMessage plays immediately when WaitForCallee is false.
		r.hush(500 * time.Millisecond)
		r.waitFor("first message heard", func() bool {
			first := r.entries(session.EntryFirst)
			return len(first) == 1 && first[0].Heard
		})

		// First caller turn is a voicemail greeting -> triggers voicemail flow instead of LLM turn.
		r.say(lvlChange, 600*time.Millisecond)
		r.hush(2500 * time.Millisecond)

		if reason := r.end(); reason != session.EndVoicemail {
			t.Fatalf("reason %q, want %q", reason, session.EndVoicemail)
		}
		if len(r.model.requests()) != 0 {
			t.Fatalf("model called %d times, want 0", len(r.model.requests()))
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 1 || !closing[0].Heard {
			t.Fatalf("closing entries: %+v", closing)
		}
	})
}
