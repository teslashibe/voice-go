package turn_test

import (
	"context"
	"testing"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/turn"
)

// detectSTT says the words are Spanish, and that it detected that only when
// the request named no language, as stt.OpenAI does.
type detectSTT struct{ asked *string }

func (s detectSTT) Transcribe(_ context.Context, _ []int16, lang string) (stt.Transcript, error) {
	*s.asked = lang
	return stt.Transcript{Text: "hola", Language: "spanish", LanguageDetected: lang == ""}, nil
}

func TestLanguageDetectedReachesTheResultAndCallback(t *testing.T) {
	for _, lang := range []string{"", "es"} {
		h := newHarness([][]llm.Event{{{Text: "Claro."}}}, nil)
		var asked string
		h.deps.STT = detectSTT{asked: &asked}
		var got stt.Transcript
		h.deps.OnTranscribed = func(tr stt.Transcript) { got = tr }
		res := <-h.run(turn.Input{Lang: lang})
		want := lang == ""
		if asked != lang || got.LanguageDetected != want || res.LanguageDetected != want || res.Language != "spanish" {
			t.Fatalf("lang %q: asked %q, callback detected %v, result %q detected %v, want %v",
				lang, asked, got.LanguageDetected, res.Language, res.LanguageDetected, want)
		}
	}
}
