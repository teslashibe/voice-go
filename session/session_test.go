package session_test

import (
	"context"
	"math"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/session"
	"github.com/teslashibe/voice-go/session/testline"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

var _ session.Line = (*testline.Line)(nil)

// Synthetic phrases: the fake transcriber tells them apart by loudness.
const (
	lvlChange  int16 = 4000
	lvlTuesday int16 = 8000
	lvlMmHmm   int16 = 12000
	lvlOkay    int16 = 16000
	lvlAddress int16 = 20000
)

var phrases = map[int16]string{
	lvlChange:  "I need to change my appointment",
	lvlTuesday: "no wait it is for Tuesday",
	lvlMmHmm:   "mm-hmm",
	lvlOkay:    "okay",
	lvlAddress: "also my address changed",
}

const rate = 8000

// detector calls any loud frame speech.
type detector struct{}

func (detector) Prob(f []float32) (float32, error) {
	for _, v := range f {
		if math.Abs(float64(v)) > 0.03 {
			return 0.9, nil
		}
	}
	return 0.05, nil
}
func (detector) Reset()       {}
func (detector) Close() error { return nil }

type fakeSTT struct{ calls atomic.Int32 }

func (s *fakeSTT) Transcribe(_ context.Context, pcm []int16, _ string) (stt.Transcript, error) {
	s.calls.Add(1)
	p := testline.Peak(pcm)
	if p < 1000 {
		return stt.Transcript{}, nil
	}
	best, bestD := "", math.MaxInt
	for lvl, text := range phrases {
		if d := abs(int(lvl) - p); d < bestD {
			best, bestD = text, d
		}
	}
	return stt.Transcript{Text: best}, nil
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// fakeModel answers each call with reply(i, req). block keeps the stream
// open until ctx ends.
type fakeModel struct {
	mu    sync.Mutex
	reqs  []llm.Request
	reply func(i int, req llm.Request) []llm.Event
}

func (m *fakeModel) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	m.mu.Lock()
	i := len(m.reqs)
	req.Messages = append([]llm.Message(nil), req.Messages...)
	m.reqs = append(m.reqs, req)
	m.mu.Unlock()
	evs := m.reply(i, req)
	ch := make(chan llm.Event, len(evs))
	for _, e := range evs {
		ch <- e
	}
	close(ch)
	return ch, nil
}

func (m *fakeModel) requests() []llm.Request {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]llm.Request(nil), m.reqs...)
}

func text(s string) []llm.Event { return []llm.Event{{Text: s}} }

// fakeVoice makes 400 ms of audio per sentence.
type fakeVoice struct {
	mu   sync.Mutex
	said []string
}

func (v *fakeVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	v.mu.Lock()
	v.said = append(v.said, text)
	v.mu.Unlock()
	pcm := make([]int16, tts.SampleRate*4/10)
	for i := range pcm {
		pcm[i] = 500
	}
	ch := make(chan tts.Chunk, 1)
	ch <- tts.Chunk{PCM: pcm}
	close(ch)
	return ch, nil
}

func (v *fakeVoice) count() int {
	v.mu.Lock()
	defer v.mu.Unlock()
	return len(v.said)
}

type rig struct {
	t      *testing.T
	clock  *testline.Clock
	line   *testline.Line
	stt    *fakeSTT
	model  *fakeModel
	voice  *fakeVoice
	cfg    session.Config
	mu     sync.Mutex
	events []session.Event
	done   chan session.EndReason
	before int
	start  time.Time
	sess   *session.Session
}

func newRig(t *testing.T, manualMarks bool, reply func(int, llm.Request) []llm.Event) *rig {
	r := &rig{t: t, clock: testline.NewClock(time.Time{}), stt: &fakeSTT{}, voice: &fakeVoice{},
		model: &fakeModel{reply: reply}, done: make(chan session.EndReason, 1), before: runtime.NumGoroutine()}
	r.start = r.clock.Now()
	r.line = testline.New(testline.Options{Rate: rate, Clock: r.clock, ManualMarks: manualMarks, Settle: synctest.Wait})
	r.cfg = session.Config{
		STT: r.stt, Model: r.model, Voice: r.voice,
		Detector:     func() (vad.Detector, error) { return detector{}, nil },
		SystemPrompt: "You answer the phone for a small office.", Language: "en",
		Clock: r.clock, Observer: r.observe,
		BargeIn: session.BargeIn{MinWords: session.DefaultMinWords}, // v0.1's default; zero is voice alone
	}
	return r
}

func (r *rig) observe(e session.Event) {
	r.mu.Lock()
	r.events = append(r.events, e)
	r.mu.Unlock()
}

func (r *rig) run() {
	s, err := session.New(r.cfg)
	if err != nil {
		r.t.Fatal(err)
	}
	r.sess = s
	go func() {
		reason, _ := s.Run(context.Background(), r.line)
		r.done <- reason
	}()
}

func (r *rig) say(level int16, d time.Duration) { r.line.Feed(testline.Speech(rate, d, level)) }
func (r *rig) hush(d time.Duration) bool        { return r.line.Feed(testline.Silence(rate, d)) }

func (r *rig) waitFor(what string, cond func() bool) {
	r.t.Helper()
	for i := 0; i < 4000; i++ {
		if cond() {
			return
		}
		time.Sleep(500 * time.Microsecond)
	}
	r.t.Fatalf("timed out waiting for %s", what)
}

// end waits for Run to return and checks it left nothing running.
func (r *rig) end() session.EndReason {
	r.t.Helper()
	var reason session.EndReason
	select {
	case reason = <-r.done:
	case <-time.After(5 * time.Second):
		r.t.Fatal("Run did not return")
	}
	for i := 0; runtime.NumGoroutine() > r.before; i++ {
		if i > 2000 {
			buf := make([]byte, 1<<16)
			r.t.Fatalf("goroutines left running: %d > %d\n%s", runtime.NumGoroutine(), r.before, buf[:runtime.Stack(buf, true)])
		}
		time.Sleep(time.Millisecond)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.events[len(r.events)-1].(session.CallEnded); !ok {
		r.t.Fatalf("last event %T", r.events[len(r.events)-1])
	}
	return reason
}

func (r *rig) list() []session.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]session.Event(nil), r.events...)
}

func (r *rig) entries(kind session.EntryKind) []session.BotEntry {
	var out []session.BotEntry
	for _, e := range r.list() {
		if b, ok := e.(session.BotEntry); ok && (kind == "" || b.Kind == kind) {
			out = append(out, b)
		}
	}
	return out
}

func (r *rig) callerTurns() []session.CallerTurn {
	var out []session.CallerTurn
	for _, e := range r.list() {
		if c, ok := e.(session.CallerTurn); ok {
			out = append(out, c)
		}
	}
	return out
}

func near(got, want, tol time.Duration) bool { return got >= want-tol && got <= want+tol }

func TestBargeInTrimsHistoryToPlayedSentences(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, true, func(i int, _ llm.Request) []llm.Event {
			if i == 0 {
				return text("One. Two. Three.")
			}
			return text("Okay, Tuesday it is.")
		})
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("three sentences queued", func() bool { return len(r.line.Queued()) == 3 })
		q := r.line.Queued()
		if !r.line.Ack(q[0]) {
			t.Fatal("first mark not reported")
		}
		r.say(lvlTuesday, 600*time.Millisecond)
		r.waitFor("clear", func() bool { return len(r.line.Clears()) == 1 })
		if r.line.Ack(q[1]) || r.line.Ack(q[2]) {
			t.Fatal("a mark queued before Clear was reported after it")
		}
		r.hush(800 * time.Millisecond)
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		msgs := r.model.requests()[1].Messages
		want := []string{"system:You answer the phone for a small office.", "user:I need to change my appointment",
			"assistant:One.", "user:no wait it is for Tuesday"}
		var got []string
		for _, m := range msgs {
			got = append(got, m.Role+":"+m.Content)
		}
		if strings.Join(got, "|") != strings.Join(want, "|") {
			t.Fatalf("history\n got %q\nwant %q", got, want)
		}
		var bi *session.BargedIn
		for _, e := range r.list() {
			if b, ok := e.(session.BargedIn); ok {
				bi = &b
			}
		}
		if bi == nil || bi.Latency < 400*time.Millisecond || bi.Latency > 700*time.Millisecond || bi.Text != "no wait it is for Tuesday" {
			t.Fatalf("barge-in %+v", bi)
		}
		heard := 0
		for _, b := range r.entries(session.EntryReply) {
			if b.Heard {
				heard++
			}
		}
		if heard != 1 {
			t.Fatalf("%d reply entries heard", heard)
		}
		r.line.Close()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
	})
}

func TestBackchannelDoesNotInterrupt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(i int, _ llm.Request) []llm.Event {
			return text("One. Two. Three. Four. Five. Six.")
		})
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("reply queued", func() bool { return len(r.line.Queued()) == 6 })
		r.say(lvlMmHmm, 500*time.Millisecond)
		r.hush(100 * time.Millisecond)
		r.say(lvlOkay, 500*time.Millisecond)
		r.hush(3 * time.Second)
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("%d clears", n)
		}
		r.waitFor("all marks played", func() bool { return len(r.line.Reported()) == 6 })
		if n := len(r.model.requests()); n != 1 {
			t.Fatalf("%d model calls", n)
		}
		ignored := 0
		for _, c := range r.callerTurns() {
			if c.Ignored {
				ignored++
			}
		}
		if ignored == 0 {
			t.Fatalf("caller turns %+v", r.callerTurns())
		}
		r.line.CloseInbound()
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
	})
}

func TestLoneYesIntoSilenceIsAnAnswer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Great, you're booked.") })
		r.run()
		r.say(lvlOkay, 500*time.Millisecond)
		r.hush(2 * time.Second)
		r.waitFor("a turn for the lone answer", func() bool { return len(r.model.requests()) == 1 })
		msgs := r.model.requests()[0].Messages
		if last := msgs[len(msgs)-1]; last.Role != "user" || last.Content != "okay" {
			t.Fatalf("messages %+v", msgs)
		}
		for _, c := range r.callerTurns() {
			if c.Ignored {
				t.Fatalf("a lone answer into silence was ignored: %+v", c)
			}
		}
		r.line.CloseInbound()
		r.end()
	})
}

func toolReply(i int, req llm.Request) []llm.Event {
	if i == 0 {
		return []llm.Event{{ToolStart: "lookup"}, {ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function",
			Function: llm.FunctionCall{Name: "lookup", Arguments: "{}"}}}}}
	}
	return text("Found it.")
}

type blockingTool struct {
	called  chan struct{}
	release chan struct{}
	ctxErr  atomic.Value
}

func newBlockingTool() *blockingTool {
	return &blockingTool{called: make(chan struct{}), release: make(chan struct{})}
}

func (b *blockingTool) Call(ctx context.Context, c llm.ToolCall) (string, error) {
	close(b.called)
	<-b.release
	b.ctxErr.Store(ctx.Err() != nil)
	return `{"found":true}`, nil
}

var lookupSpec = []llm.Tool{{Type: "function", Function: llm.ToolFunction{Name: "lookup"}}}

func TestSpeechDuringToolWaitNeverCancelsTheTool(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, toolReply)
		tool := newBlockingTool()
		r.cfg.Tools, r.cfg.ToolSpecs = tool, lookupSpec
		r.cfg.ToolLines = map[string]turn.ToolLines{"lookup": {Start: "Let me look."}}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		<-tool.called
		r.say(lvlAddress, time.Second)
		r.hush(800 * time.Millisecond)
		r.waitFor("words during the tool", func() bool {
			for _, c := range r.callerTurns() {
				if c.DuringTool {
					return true
				}
			}
			return false
		})
		close(tool.release)
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		if cancelled := tool.ctxErr.Load().(bool); cancelled {
			t.Fatal("the tool's context was cancelled")
		}
		if n := len(r.line.Clears()); n != 0 {
			t.Fatalf("%d clears during the tool wait", n)
		}
		msgs := r.model.requests()[1].Messages
		n := len(msgs)
		if msgs[n-2].Role != "tool" || msgs[n-2].ToolCallID != "c1" || msgs[n-1].Content != "also my address changed" {
			t.Fatalf("round two %+v", msgs)
		}
		r.line.Close()
		r.end()
	})
}

func TestToolSurvivesLineClose(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, toolReply)
		tool := newBlockingTool()
		r.cfg.Tools, r.cfg.ToolSpecs = tool, lookupSpec
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		<-tool.called
		r.line.Close()
		synctest.Wait()
		if len(r.done) != 0 {
			t.Fatal("Run returned before the tool answered")
		}
		close(tool.release)
		if reason := r.end(); reason != session.EndLineClosed {
			t.Fatalf("reason %q", reason)
		}
		if tool.ctxErr.Load().(bool) {
			t.Fatal("the tool's context was cancelled")
		}
		var res *session.ToolResult
		for _, e := range r.list() {
			if tr, ok := e.(session.ToolResult); ok {
				res = &tr
			}
		}
		if res == nil || res.Result.CallID != "c1" || res.Result.Content != `{"found":true}` {
			t.Fatalf("tool result %+v", res)
		}
	})
}

func TestIdleTwiceThenSilenceEnds(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Hi.") })
		r.cfg.Idle = session.Idle{After: 15 * time.Second, Max: 2, Lines: []string{"Are you still there?"}}
		r.cfg.SilenceTimeout = 40 * time.Second
		r.cfg.SilenceMessage = "I'll let you go. Goodbye."
		r.run()
		r.hush(60 * time.Second)
		if reason := r.end(); reason != session.EndSilenceTimeout {
			t.Fatalf("reason %q", reason)
		}
		idle := r.entries(session.EntryIdle)
		if len(idle) != 2 || !near(idle[0].At, 15*time.Second, 20*time.Millisecond) ||
			!near(idle[1].At, 30400*time.Millisecond, 20*time.Millisecond) {
			t.Fatalf("idle lines %+v", idle)
		}
		closing := r.entries(session.EntryClosing)
		if len(closing) != 2 || !near(closing[0].At, 40*time.Second, 20*time.Millisecond) || !closing[1].Heard {
			t.Fatalf("closing %+v", closing)
		}
		if r.line.Hangups() != 1 {
			t.Fatalf("%d hangups", r.line.Hangups())
		}
	})
}

func TestMaxDurationEndsTheCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Hi.") })
		r.cfg.MaxDuration = 900 * time.Second
		r.cfg.MaxDurationMessage = "We have reached the time limit for this call."
		r.run()
		r.waitFor("max timer", func() bool { return r.clock.Pending() == 1 })
		r.clock.Advance(900 * time.Second)
		r.waitFor("closing line", func() bool { return len(r.line.Queued()) == 1 })
		r.clock.Advance(time.Second)
		if reason := r.end(); reason != session.EndMaxDuration {
			t.Fatalf("reason %q", reason)
		}
		c := r.entries(session.EntryClosing)
		if len(c) != 1 || c[0].At != 900*time.Second || !c[0].Heard || r.line.Hangups() != 1 {
			t.Fatalf("closing %+v hangups %d", c, r.line.Hangups())
		}
	})
}

func TestCachedLinesCostNoVoiceRequest(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		r.cfg.FirstMessage = "Thanks for calling. How can I help?"
		r.cfg.Lines = session.NewLineCache(r.voice)
		if err := r.cfg.Lines.Warm(context.Background(), "en", r.cfg.FixedLines()...); err != nil {
			t.Fatal(err)
		}
		warmed := r.voice.count()
		if warmed != 2 {
			t.Fatalf("warming made %d requests", warmed)
		}
		r.run()
		r.hush(time.Second)
		r.waitFor("first message played", func() bool { return len(r.line.Reported()) == 2 })
		if n := r.voice.count(); n != warmed {
			t.Fatalf("%d voice requests for cached lines", n-warmed)
		}
		first := r.entries(session.EntryFirst)
		if len(first) != 2 || first[0].Text != "Thanks for calling." || !first[1].Heard {
			t.Fatalf("first message entries %+v", first)
		}
		r.line.Close()
		r.end()
	})
}

func TestPrefillSendsMaxTokensOneAndStablePrompt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		r.cfg.Prefill = true
		r.cfg.FirstMessage = "Hello, how can I help?"
		r.cfg.Tools, r.cfg.ToolSpecs = tools.Func(func(context.Context, llm.ToolCall) (string, error) { return "{}", nil }), lookupSpec
		r.run()
		r.waitFor("prefill", func() bool { return len(r.model.requests()) == 1 })
		r.hush(time.Second)
		r.say(lvlChange, time.Second)
		r.hush(2 * time.Second)
		r.say(lvlTuesday, time.Second)
		r.hush(2 * time.Second)
		r.waitFor("two turns", func() bool { return len(r.model.requests()) == 3 })
		reqs := r.model.requests()
		p := reqs[0]
		if p.MaxTokens != 1 || len(p.Messages) != 1 || p.Messages[0].Role != "system" || len(p.Tools) != 1 {
			t.Fatalf("prefill %+v", p)
		}
		for i, q := range reqs {
			if q.Messages[0].Content != r.cfg.SystemPrompt {
				t.Fatalf("request %d system prompt %q", i, q.Messages[0].Content)
			}
		}
		if m := reqs[1].Messages; m[1].Role != "assistant" || m[1].Content != "Hello, how can I help?" {
			t.Fatalf("first turn history %+v", m)
		}
		r.line.Close()
		r.end()
	})
}

func TestWaitFillersAreBotEntriesOutsideHistory(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, toolReply)
		r.cfg.ToolSpecs = lookupSpec
		clock := r.clock
		r.cfg.Tools = tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
			done := make(chan struct{})
			clock.AfterFunc(9*time.Second, func() { close(done) })
			<-done
			return "{}", nil
		})
		r.cfg.WaitFillers = fillers.Config{Lines: []string{"One moment while I pull that up.", "Okay, still checking on that for you."}}
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(800 * time.Millisecond)
		r.hush(12 * time.Second)
		r.waitFor("second model call", func() bool { return len(r.model.requests()) == 2 })
		wf := r.entries(session.EntryWaitFiller)
		if len(wf) != 2 || wf[0].Text == wf[1].Text {
			t.Fatalf("wait fillers %+v", wf)
		}
		for _, m := range r.model.requests()[1].Messages {
			if strings.Contains(m.Content, "One moment") || strings.Contains(m.Content, "still checking") {
				t.Fatalf("wait filler in history: %+v", m)
			}
		}
		r.line.Close()
		r.end()
	})
}

func TestFirstMessageNotInterruptibleAnswersAfterIt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure, let me help.") })
		r.cfg.FirstMessage = "Thanks for calling. This call may be recorded. How can I help today?"
		r.run()
		r.say(lvlChange, 700*time.Millisecond)
		r.hush(800 * time.Millisecond)
		if len(r.line.Clears()) != 0 {
			t.Fatal("the first message was interrupted")
		}
		r.hush(2 * time.Second)
		r.waitFor("turn after the first message", func() bool { return len(r.model.requests()) == 1 })
		msgs := r.model.requests()[0].Messages
		if msgs[1].Role != "assistant" || msgs[2].Content != "I need to change my appointment" {
			t.Fatalf("messages %+v", msgs)
		}
		r.line.CloseInbound()
		r.end()
	})
}

func TestAgentAudioIsResampledToTheLine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Hi.") })
		r.cfg.FirstMessage = "Hello."
		r.run()
		r.hush(time.Second)
		r.waitFor("first message", func() bool { return len(r.line.Reported()) == 1 })
		total := 0
		for _, s := range r.line.Segments() {
			total += s.Samples
		}
		if total != rate*4/10 { // 400 ms at the line's rate
			t.Fatalf("%d samples played, want %d", total, rate*4/10)
		}
		r.line.CloseInbound()
		r.end()
	})
}

func TestNewChecksConfig(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		if _, err := session.New(session.Config{}); err == nil {
			t.Fatal("empty config accepted")
		}
		r := newRig(t, false, nil)
		r.cfg.Idle = session.Idle{Max: 2}
		if _, err := session.New(r.cfg); err == nil || !strings.Contains(err.Error(), "Idle") {
			t.Fatalf("idle without lines: %v", err)
		}
		r.cfg.Idle = session.Idle{}
		r.cfg.WaitFillers = fillers.Config{Lines: []string{"Are you there?"}}
		if _, err := session.New(r.cfg); err == nil {
			t.Fatal("question-mark filler accepted")
		}
	})
}

func TestEndOfTurnHookKeepsListening(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newRig(t, false, func(int, llm.Request) []llm.Event { return text("Sure.") })
		var asked atomic.Int32
		r.cfg.EndOfTurn = func([]int16) bool { asked.Add(1); return false }
		r.run()
		r.say(lvlChange, time.Second)
		r.hush(1500 * time.Millisecond)
		if asked.Load() != 1 || len(r.model.requests()) != 0 {
			t.Fatalf("hook asked %d times, %d model calls", asked.Load(), len(r.model.requests()))
		}
		r.hush(time.Second) // past EndOfTurnWait from the end of speech
		r.waitFor("turn", func() bool { return len(r.model.requests()) == 1 })
		if s, _ := session.New(r.cfg); s.Config().Endpointer.Silence != 700*time.Millisecond {
			t.Fatalf("default silence %v", s.Config().Endpointer.Silence)
		}
		r.line.Close()
		r.end()
	})
}
