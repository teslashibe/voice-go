package session_test

import (
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
)

// A barge-in that cuts a turn still at work (its model stream is open) and
// then comes to nothing must still resume the agent. The cut turn's own
// transcript is the caller's words from before the barge-in, not a caller
// turn that followed it, so it must not drop the resume the barge-in set.
func TestEmptyInterruptionOfARunningTurnResumesTheAgent(t *testing.T) {
	for _, line := range []string{"", "Sorry, go ahead."} {
		synctest.Test(t, func(t *testing.T) {
			r := newRig(t, true, func(int, llm.Request) []llm.Event { return text("One. Two. Three. ") })
			r.cfg.Model = openModel{r.model} // the turn is still running when the caller cuts in
			r.cfg.BargeIn.MinWords = 0
			r.cfg.BargeIn.ResumeLine = line
			r.run()
			r.say(lvlChange, time.Second)
			r.hush(800 * time.Millisecond)
			r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 3 })
			r.line.Ack(r.line.Queued()[0])
			r.say(lvlNoise, 500*time.Millisecond)
			if len(r.line.Clears()) != 1 {
				t.Fatal("no barge-in")
			}
			clear := r.line.Clears()[0].Sub(r.start)
			r.hush(3 * time.Second)
			var cut bool
			for _, tt := range r.turnTimings() {
				cut = cut || tt.Cancelled
			}
			if !cut {
				t.Fatal("the barge-in did not cut a running turn")
			}
			q := r.line.Queued()
			if len(q) != 4 || !r.line.Ack(q[3]) {
				t.Fatalf("marks %q, want the three reply sentences and the resume line", q)
			}
			r.hush(20 * time.Millisecond)
			want := line
			if want == "" {
				want = "Two." // the sentence that was cut
			}
			res := r.entries(session.EntryResume)
			if len(res) != 1 || res[0].Text != want || !near(res[0].At, clear+session.DefaultResumeAfter, 40*time.Millisecond) {
				t.Fatalf("resume %+v; clear at %v", res, clear)
			}
			if n := len(r.model.requests()); n != 1 {
				t.Fatalf("%d model calls", n)
			}
			r.line.Close()
			r.end()
		})
	}
}

// A caller turn that follows the barge-in still drops the resume, whether
// or not the turn it cut had finished.
func TestCallerTurnAfterCuttingARunningTurnDoesNotResume(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("One. Two. Three. ")
			}
			return text("Okay, Tuesday it is. ")
		})
		r.cfg.Model = openModel{r.model}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 3 })
		r.line.Ack(r.line.Queued()[0])
		r.say(lvlTuesday, 600*time.Millisecond)
		r.waitFor("clear", func() bool { return len(r.line.Clears()) == 1 })
		r.hush(3 * time.Second)
		if n := len(r.model.requests()); n != 2 {
			t.Fatalf("%d model calls, want the caller's second turn answered", n)
		}
		if res := r.entries(session.EntryResume); len(res) != 0 {
			t.Fatalf("resumed after a caller turn: %+v", res)
		}
		r.line.Close()
		r.end()
	})
}
