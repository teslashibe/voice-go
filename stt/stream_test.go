package stt_test

import (
	"context"
	"errors"
	"testing"

	"github.com/teslashibe/voice-go/stt"
)

type fixed struct {
	text  string
	calls int
}

func (f *fixed) Transcribe(context.Context, []int16, string) (stt.Transcript, error) {
	f.calls++
	return stt.Transcript{Text: f.text, Source: "batch"}, nil
}

func TestStreamedAnswersFromTheContext(t *testing.T) {
	base := &fixed{text: "from the batch recognizer"}
	s := stt.Streamed{Base: base}

	plain := context.Background()
	tr, err := s.Transcribe(plain, nil, "en")
	if err != nil || tr.Text != "from the batch recognizer" || base.calls != 1 {
		t.Fatalf("without a streamed transcript: %+v %v, %d calls", tr, err, base.calls)
	}
	if stt.StreamedUsed(plain) {
		t.Fatal("StreamedUsed on a plain context")
	}

	ctx := stt.WithStreamed(plain, stt.Transcript{Text: "from the stream", Source: "flux"})
	if got, ok := stt.StreamedFrom(ctx); !ok || got.Text != "from the stream" {
		t.Fatalf("StreamedFrom %+v %v", got, ok)
	}
	if stt.StreamedUsed(ctx) {
		t.Fatal("used before anything asked")
	}
	tr, err = s.Transcribe(ctx, nil, "en")
	if err != nil || tr.Text != "from the stream" || tr.Source != "flux" || base.calls != 1 {
		t.Fatalf("with a streamed transcript: %+v %v, %d calls", tr, err, base.calls)
	}
	if !stt.StreamedUsed(ctx) {
		t.Fatal("not marked used")
	}
	// A derived context still carries it, and marks the same transcript.
	child, cancel := context.WithCancel(stt.WithStreamed(plain, stt.Transcript{Text: "x"}))
	defer cancel()
	if _, err := s.Transcribe(child, nil, ""); err != nil || !stt.StreamedUsed(child) {
		t.Fatalf("derived context: %v", err)
	}
}

func TestStreamEventTranscript(t *testing.T) {
	e := stt.StreamEvent{Kind: stt.StreamEndOfTurn, Text: "hello", Language: "es", Source: "flux", Err: errors.New("x")}
	if tr := e.Transcript(); tr.Text != "hello" || tr.Language != "es" || tr.Source != "flux" || tr.Confidence != nil {
		t.Fatalf("%+v", tr)
	}
	if stt.StreamEndOfTurn.String() != "end-of-turn" || stt.StreamEventKind(99).String() != "unknown" {
		t.Fatal("kind names")
	}
}
