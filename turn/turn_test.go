package turn

import (
	"context"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
)

type fakeSTT struct{ text string }

func (f fakeSTT) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	return stt.Transcript{Text: f.text}, nil
}

// fakeModel answers each round from a script.
type fakeModel struct {
	mu     sync.Mutex
	rounds [][]llm.Event
	seen   [][]llm.Message
}

func (f *fakeModel) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	f.mu.Lock()
	f.seen = append(f.seen, append([]llm.Message(nil), req.Messages...))
	evs := f.rounds[0]
	f.rounds = f.rounds[1:]
	f.mu.Unlock()
	ch := make(chan llm.Event, len(evs))
	for _, e := range evs {
		ch <- e
	}
	close(ch)
	return ch, nil
}

type fakeVoice struct {
	mu   sync.Mutex
	said []string
}

func (f *fakeVoice) Speak(ctx context.Context, text, lang string) (<-chan tts.Chunk, error) {
	f.mu.Lock()
	f.said = append(f.said, text)
	f.mu.Unlock()
	ch := make(chan tts.Chunk, 1)
	ch <- tts.Chunk{PCM: make([]int16, 2400)} // 100 ms
	close(ch)
	return ch, nil
}

func TestTurnSpeaksSentencesAndRunsTools(t *testing.T) {
	model := &fakeModel{rounds: [][]llm.Event{
		{{Text: "Sure, let me "}, {Text: "check. "}, {ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "find_slots", Arguments: `{}`}}}}},
		{{Text: "<think></think>I have Tuesday at 9 with Dr. Lee. "}, {Text: "Does that work?"}},
	}}
	voice := &fakeVoice{}
	var toolNames []string
	d := Deps{
		STT: fakeSTT{"can I book a follow-up"}, Model: model, Voice: voice,
		Tools: tools.Func(func(ctx context.Context, c llm.ToolCall) (string, error) {
			toolNames = append(toolNames, c.Function.Name)
			return `{"slots":["Tue 9:00"]}`, nil
		}),
	}
	res, err := Run(context.Background(), d, Input{Lang: "en", System: "front desk", EndOfTurn: time.Now()})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Sure, let me check.", "I have Tuesday at 9 with Dr. Lee.", "Does that work?"}
	if !reflect.DeepEqual(voice.said, want) {
		t.Fatalf("spoke %q", voice.said)
	}
	if !reflect.DeepEqual(toolNames, []string{"find_slots"}) || res.Timing.ToolRounds != 1 {
		t.Fatalf("tools %v rounds %d", toolNames, res.Timing.ToolRounds)
	}
	// Round two sees the tool result after the assistant's call.
	last := model.seen[1]
	if last[len(last)-1].Role != "tool" || last[len(last)-2].ToolCalls[0].ID != "c1" {
		t.Fatalf("round two messages %+v", last)
	}
	tm := res.Timing
	if !(tm.Transcribed <= tm.FirstToken && tm.FirstToken <= tm.FirstAudio && tm.FirstAudio <= tm.Done) {
		t.Fatalf("timings out of order %+v", tm)
	}
	if res.AudioMs != 300 || len(res.Messages) != 4 {
		t.Fatalf("audio %dms messages %d", res.AudioMs, len(res.Messages))
	}
}

// The Start line is spoken as soon as the model names the tool, before the
// call runs. (Updated: ToolStart became ToolLines.Start, and the tool now
// waits for the voice instead of sleeping 20 ms.)
func TestToolStartLineIsSpokenBeforeTheCallRuns(t *testing.T) {
	model := &fakeModel{rounds: [][]llm.Event{
		{{Text: "Okay"}, {ToolStart: "find_slots"}, {ToolCalls: []llm.ToolCall{{ID: "c1", Type: "function", Function: llm.FunctionCall{Name: "find_slots", Arguments: `{}`}}}}},
		{{Text: "Tuesday at 9 works."}},
	}}
	voice := &fakeVoice{}
	var spokenAtCall []string
	d := Deps{STT: fakeSTT{"book me"}, Model: model, Voice: voice,
		Tools: tools.Func(func(context.Context, llm.ToolCall) (string, error) {
			for i := 0; i < 2000; i++ { // until the voice has spoken both
				voice.mu.Lock()
				n := len(voice.said)
				voice.mu.Unlock()
				if n >= 2 {
					break
				}
				time.Sleep(time.Millisecond)
			}
			voice.mu.Lock()
			spokenAtCall = append([]string(nil), voice.said...)
			voice.mu.Unlock()
			return "{}", nil
		})}
	res, err := Run(context.Background(), d, Input{Lang: "en", EndOfTurn: time.Now(),
		ToolLines: map[string]ToolLines{"find_slots": {Start: "One moment while I check."}}})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Okay", "One moment while I check."}
	if !reflect.DeepEqual(spokenAtCall, want) {
		t.Fatalf("spoken before the tool ran %q, want %q", spokenAtCall, want)
	}
	if !reflect.DeepEqual(voice.said, append(want, "Tuesday at 9 works.")) {
		t.Fatalf("spoke %q", voice.said)
	}
	if res.Timing.FirstSpoken > res.Timing.Done {
		t.Fatalf("first spoken %v", res.Timing.FirstSpoken)
	}
	// the model's own message keeps only its words, not the tool's start line
	if got := model.seen[1][len(model.seen[1])-2].Content; got != "Okay" {
		t.Fatalf("assistant message %q", got)
	}
}

func TestToolRoundsAreBounded(t *testing.T) {
	loop := []llm.Event{{ToolCalls: []llm.ToolCall{{ID: "x", Function: llm.FunctionCall{Name: "lookup"}}}}}
	model := &fakeModel{rounds: [][]llm.Event{loop, loop, loop, loop, loop}}
	calls := 0
	d := Deps{STT: fakeSTT{"hi"}, Model: model, Voice: &fakeVoice{},
		Tools: tools.Func(func(context.Context, llm.ToolCall) (string, error) { calls++; return "{}", nil })}
	if _, err := Run(context.Background(), d, Input{Lang: "en", EndOfTurn: time.Now()}); err != nil {
		t.Fatal(err)
	}
	if calls != MaxToolRounds {
		t.Fatalf("%d tool calls, want %d", calls, MaxToolRounds)
	}
	// Updated: a turn that hits the round limit now asks the model once more
	// for words, without tools; the fifth scripted round is that ask.
	if len(model.seen) != MaxToolRounds+1 {
		t.Fatalf("%d model calls", len(model.seen))
	}
}

func TestSplitter(t *testing.T) {
	var s splitter
	got := append(s.push("Hello there. I see Dr. "), s.push("Patel at 3 p.m. Is that okay? Yes")...)
	if rest := s.flush(); rest != "Yes" {
		t.Fatalf("rest %q", rest)
	}
	want := []string{"Hello there.", "I see Dr. Patel at 3 p.m. Is that okay?"}
	var f splitter
	first := f.push("Of course, let me check that, one moment. ")
	if !reflect.DeepEqual(first, []string{"Of course, let me check that,", "one moment."}) {
		t.Fatalf("first clause %q", first)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q", got)
	}
}

func TestFirstClausePolicyAndSentenceTiming(t *testing.T) {
	for _, custom := range []bool{false, true} {
		model := &fakeModel{rounds: [][]llm.Event{{{Text: "I can do Saturday,"}, {Text: " March first. "}, {Text: "Does that work?"}}}}
		in := Input{Lang: "en", Text: "What dates are available?", ID: "test-turn"}
		if custom {
			in.CanSplitFirstClause = func(prefix string) bool { return prefix != "I can do Saturday" }
		}
		voice := &fakeVoice{}
		var times []SentenceTiming
		delay := 8 * time.Millisecond
		d := Deps{Model: model, Voice: voice, Play: func(_ context.Context, pcm []int16, _ string) error {
			if len(pcm) > 0 {
				time.Sleep(delay)
			}
			return nil
		}, OnSentenceTiming: func(v SentenceTiming) { times = append(times, v) }}
		if _, err := Run(context.Background(), d, in); err != nil {
			t.Fatal(err)
		}
		want := []string{"I can do Saturday,", "March first.", "Does that work?"}
		if custom {
			want = []string{"I can do Saturday, March first.", "Does that work?"}
		}
		if !reflect.DeepEqual(want, voice.said) || len(times) != len(want) {
			t.Fatalf("utterances %v timings %v", voice.said, times)
		}
		for i, v := range times {
			if v.Sequence != i+1 || v.TurnID != in.ID || !v.HasAudio || !v.Played || v.Ready > v.SynthesisStart || v.SynthesisStart > v.FirstAudio || v.FirstPlay-v.FirstAudio < delay {
				t.Fatalf("sequence %d timing %+v", i, v)
			}
		}
	}
}
