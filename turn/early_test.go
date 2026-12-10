package turn

import (
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
)

// earlyRig runs a turn whose model books an appointment and then confirms
// it. provider is the model's own client; everything else is the
// application's side of the turn, and counts how often it was entered.
type earlyRig struct {
	provider *fakeModel
	voice    *fakeVoice

	sttIn, modelIn, toolCalls, played, ignoreAsked, fixedAsked atomic.Int32
	mu                                                         sync.Mutex
	transcribed                                                []string
	clips                                                      []int
	heard                                                      func(string) string // what the recognizer chain makes of the stream's words
}

type probeSTT struct{ r *earlyRig }

func (p probeSTT) Transcribe(ctx context.Context, pcm []int16, lang string) (stt.Transcript, error) {
	p.r.sttIn.Add(1)
	p.r.mu.Lock()
	p.r.clips = append(p.r.clips, len(pcm))
	p.r.mu.Unlock()
	tr, err := stt.Streamed{Base: fakeSTT{"transcribed from the audio"}}.Transcribe(ctx, pcm, lang)
	if p.r.heard != nil {
		tr.Text = p.r.heard(tr.Text)
	}
	return tr, err
}

type probeModel struct {
	r    *earlyRig
	base llm.Model
}

func (p probeModel) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	p.r.modelIn.Add(1)
	return p.base.Stream(ctx, req)
}

func (r *earlyRig) deps() Deps {
	r.provider = &fakeModel{rounds: [][]llm.Event{
		{{Text: "One moment. "}, {ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function",
			Function: llm.FunctionCall{Name: "book_appointment", Arguments: `{"day":"Tuesday"}`}}}}},
		{{Text: "You are booked for Tuesday."}},
		{{Text: "Spare."}},
	}}
	r.voice = &fakeVoice{}
	return Deps{
		STT:        probeSTT{r},
		Model:      probeModel{r, llm.Prefetched{Base: r.provider}},
		EarlyModel: r.provider,
		Voice:      r.voice,
		Tools: tools.Func(func(context.Context, llm.ToolCall) (string, error) {
			r.toolCalls.Add(1)
			return `{"booked":true}`, nil
		}),
		Play: func(context.Context, []int16, string) error {
			r.played.Add(1)
			return nil
		},
		OnTranscribed: func(tr stt.Transcript) {
			r.mu.Lock()
			r.transcribed = append(r.transcribed, tr.Text)
			r.mu.Unlock()
		},
		Ignore:     func(stt.Transcript) bool { r.ignoreAsked.Add(1); return false },
		FixedReply: func(stt.Transcript) string { r.fixedAsked.Add(1); return "" },
	}
}

// untouched reports whether nothing of the application's side has run: no
// recognizer, no model chain, no callback, no voice, no tool.
func (r *earlyRig) untouched() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.voice.mu.Lock()
	defer r.voice.mu.Unlock()
	return r.sttIn.Load() == 0 && r.modelIn.Load() == 0 && r.toolCalls.Load() == 0 && r.played.Load() == 0 &&
		len(r.voice.said) == 0 && len(r.transcribed) == 0 && r.ignoreAsked.Load() == 0 && r.fixedAsked.Load() == 0
}

func (r *earlyRig) asked() int {
	r.provider.mu.Lock()
	defer r.provider.mu.Unlock()
	return len(r.provider.seen)
}

// earlyCtx is the context a session gives an early turn: the recognizer's
// words so far, and the mark that says the turn is not confirmed.
func earlyCtx(words string) (context.Context, *Early) {
	e := NewEarly()
	return WithEarly(stt.WithStreamed(context.Background(), stt.Transcript{Text: words, Source: "stream"}), e), e
}

type outcome2 struct {
	res Result
	err error
}

func runEarly(ctx context.Context, d Deps) chan outcome2 {
	done := make(chan outcome2, 1)
	go func() {
		res, err := Run(ctx, d, Input{Lang: "en", System: "front desk", Utterance: make([]int16, 16000)})
		done <- outcome2{res, err}
	}()
	return done
}

func TestEarlyTurnAsksOnlyTheProviderUntilItIsConfirmed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &earlyRig{}
		d := r.deps()
		ctx, early := earlyCtx(" book me in for Tuesday ")
		done := runEarly(ctx, d)
		time.Sleep(300 * time.Millisecond)
		synctest.Wait()
		// The provider has its request, with the caller's words, and its
		// whole first answer (words and a booking) is ready. Nothing of the
		// application's has run.
		if r.asked() != 1 || !r.untouched() {
			t.Fatalf("%d provider requests; application untouched: %v", r.asked(), r.untouched())
		}
		last := r.provider.seen[0][len(r.provider.seen[0])-1]
		if last.Role != "user" || last.Content != "book me in for Tuesday" {
			t.Fatalf("the early request ended with %+v", last)
		}
		select {
		case o := <-done:
			t.Fatalf("the turn finished unconfirmed: %+v %v", o.res, o.err)
		default:
		}
		early.Confirm(make([]int16, 24000)) // the whole turn's audio
		o := <-done
		if o.err != nil {
			t.Fatal(o.err)
		}
		// The answer asked for early was used: two provider requests in
		// all, though the model chain was entered for both rounds.
		if r.asked() != 2 || r.modelIn.Load() != 2 || r.toolCalls.Load() != 1 {
			t.Fatalf("%d provider requests, model chain entered %d times, %d tool calls", r.asked(), r.modelIn.Load(), r.toolCalls.Load())
		}
		if o.res.Reply != "One moment. You are booked for Tuesday." || o.res.Transcript != "book me in for Tuesday" {
			t.Fatalf("result %+v", o.res)
		}
		if o.res.Timing.EarlyLead != 300*time.Millisecond {
			t.Fatalf("early lead %s", o.res.Timing.EarlyLead)
		}
		// The other timings count from the confirmed end of turn.
		if o.res.Timing.FirstToken != 0 || o.res.Timing.Transcribed != 0 {
			t.Fatalf("timing %+v", o.res.Timing)
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if len(r.transcribed) != 1 || r.ignoreAsked.Load() != 1 || r.sttIn.Load() != 1 {
			t.Fatalf("reported %q, Ignore asked %d times, recognizer %d", r.transcribed, r.ignoreAsked.Load(), r.sttIn.Load())
		}
		// The recognizer chain was given the whole turn, not the clip the
		// turn was begun with.
		if r.clips[0] != 24000 {
			t.Fatalf("the recognizer chain got %d samples", r.clips[0])
		}
	})
}

// A withdrawn early turn must not be able to book: the provider had
// answered with a booking call before the caller went on, and the call
// never runs. Nothing of the application's side was entered at all.
func TestWithdrawnEarlyTurnCallsNoToolAndSaysNothing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &earlyRig{}
		d := r.deps()
		base, early := earlyCtx("book me in for Tuesday")
		ctx, cancel := context.WithCancel(base)
		done := runEarly(ctx, d)
		time.Sleep(200 * time.Millisecond)
		synctest.Wait()
		if r.asked() != 1 {
			t.Fatalf("%d provider requests", r.asked())
		}
		cancel() // the caller went on talking
		o := <-done
		if o.err == nil {
			t.Fatal("a withdrawn turn returned no error")
		}
		early.Confirm(nil) // confirming afterwards changes nothing
		time.Sleep(time.Second)
		synctest.Wait()
		if !r.untouched() {
			t.Fatalf("a withdrawn turn did something: recognizer %d, model chain %d, %d tool calls, %d plays, said %q, reported %q",
				r.sttIn.Load(), r.modelIn.Load(), r.toolCalls.Load(), r.played.Load(), r.voice.said, r.transcribed)
		}
		if !o.res.Cancelled || len(o.res.ToolCalls) != 0 || len(o.res.Messages) != 0 || o.res.Reply != "" || o.res.Transcript != "" {
			t.Fatalf("a withdrawn turn left a result: %+v", o.res)
		}
	})
}

// When the application's recognizer chain changes the words (spelled
// letters tidied, say), the request no longer matches the one sent early:
// that answer is given up and the model is asked for the words as they are.
func TestEarlyAnswerIsNotUsedForOtherWords(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &earlyRig{heard: func(s string) string { return strings.ReplaceAll(s, "Tuesday", "Thursday") }}
		d := r.deps()
		ctx, early := earlyCtx("book me in for Tuesday")
		done := runEarly(ctx, d)
		time.Sleep(200 * time.Millisecond)
		synctest.Wait()
		early.Confirm(nil)
		o := <-done
		if o.err != nil {
			t.Fatal(o.err)
		}
		// The early request, then the turn's own. The provider's script
		// gave the booking call to the early request, for Tuesday: that
		// answer is thrown away with its call, and what the turn says is
		// the answer to its own request, for the words as they are.
		if r.asked() != 2 || o.res.Timing.EarlyLead != 0 || o.res.Transcript != "book me in for Thursday" {
			t.Fatalf("%d provider requests, lead %s, transcript %q", r.asked(), o.res.Timing.EarlyLead, o.res.Transcript)
		}
		second := r.provider.seen[1]
		if got := second[len(second)-1].Content; got != "book me in for Thursday" {
			t.Fatalf("the model was asked about %q", got)
		}
		if r.toolCalls.Load() != 0 || len(o.res.ToolCalls) != 0 || o.res.Reply != "You are booked for Tuesday." {
			t.Fatalf("%d tool calls ran, result %+v", r.toolCalls.Load(), o.res)
		}
	})
}

func TestEarlyTurnWithAnIgnoredTranscriptDropsTheAnswer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &earlyRig{}
		d := r.deps()
		d.Ignore = func(stt.Transcript) bool { return true }
		ctx, early := earlyCtx("mm-hmm")
		done := runEarly(ctx, d)
		synctest.Wait()
		early.Confirm(nil)
		o := <-done
		if !o.res.Ignored || r.toolCalls.Load() != 0 || r.played.Load() != 0 || r.modelIn.Load() != 0 {
			t.Fatalf("ignored turn: %+v, %d tool calls, model chain entered %d times", o.res, r.toolCalls.Load(), r.modelIn.Load())
		}
	})
}

// Without an EarlyModel nothing is asked early; the turn still waits to be
// confirmed and then runs as usual.
func TestEarlyTurnWithoutAnEarlyModelOnlyWaits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := &earlyRig{}
		d := r.deps()
		d.EarlyModel = nil
		ctx, early := earlyCtx("book me in for Tuesday")
		done := runEarly(ctx, d)
		time.Sleep(200 * time.Millisecond)
		synctest.Wait()
		if r.asked() != 0 || !r.untouched() {
			t.Fatalf("%d provider requests; untouched %v", r.asked(), r.untouched())
		}
		early.Confirm(nil)
		o := <-done
		if o.err != nil || r.asked() != 2 || r.toolCalls.Load() != 1 || o.res.Timing.EarlyLead != 0 {
			t.Fatalf("%v, %d requests, %d tool calls, lead %s", o.err, r.asked(), r.toolCalls.Load(), o.res.Timing.EarlyLead)
		}
	})
}
