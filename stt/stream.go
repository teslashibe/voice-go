package stt

import (
	"context"
	"sync/atomic"
	"time"
)

// StreamEventKind says what a StreamEvent reports.
type StreamEventKind int

const (
	// StreamUp: the recognizer is listening. A stream reports no turn before
	// its first StreamUp.
	StreamUp StreamEventKind = iota + 1
	// StreamDown: the recognizer stopped listening, because its connection
	// failed, stalled or was refused. Audio written until the next StreamUp
	// is not transcribed, and the turn under way gets no end of turn from the
	// stream: whoever reads the stream ends and transcribes that turn another
	// way. Err says why, and Final that the stream has given up for the rest
	// of the call.
	StreamDown
	// StreamStartOfTurn: the caller started speaking.
	StreamStartOfTurn
	// StreamPartial: the words heard so far in the turn under way. Each one
	// replaces the last.
	StreamPartial
	// StreamEarlyEndOfTurn: the caller has probably finished. It is followed
	// by StreamEndOfTurn with the same Text, or by StreamTurnResumed when
	// the caller went on. Only recognizers asked for early ends report it.
	StreamEarlyEndOfTurn
	// StreamTurnResumed withdraws the StreamEarlyEndOfTurn before it: the
	// caller is still talking.
	StreamTurnResumed
	// StreamEndOfTurn: the caller finished, and Text is what they said.
	StreamEndOfTurn
)

func (k StreamEventKind) String() string {
	switch k {
	case StreamUp:
		return "up"
	case StreamDown:
		return "down"
	case StreamStartOfTurn:
		return "start-of-turn"
	case StreamPartial:
		return "partial"
	case StreamEarlyEndOfTurn:
		return "early-end-of-turn"
	case StreamTurnResumed:
		return "turn-resumed"
	case StreamEndOfTurn:
		return "end-of-turn"
	}
	return "unknown"
}

// StreamEvent is one thing a streaming recognizer heard or decided.
type StreamEvent struct {
	Kind StreamEventKind
	// Turn counts the recognizer's turns from the start of the stream. It
	// keeps rising across reconnects.
	Turn int
	// Text is the turn's transcript so far, and for StreamEndOfTurn all of it.
	Text string
	// Start and End bound the audio the turn covers, as offsets into
	// everything written to the stream since it opened (audio written while
	// the stream was down counts). Start is where the turn's first word
	// began when the recognizer says, else where its audio began.
	Start, End time.Duration
	// Language is the language the recognizer heard, when it says.
	Language string
	// EndConfidence is how sure the recognizer is that the turn is over,
	// from 0 to 1, when it says. It says nothing about the words.
	EndConfidence *float64
	// Trigger says what ended the turn, for StreamEndOfTurn: the
	// recognizer's own word for it, such as "model", "timeout" or "silence".
	Trigger string
	// Source names the recognizer, as Transcript.Source does.
	Source string
	// Err is why the stream went down, or why a turn's transcript failed.
	Err error
	// Final, on StreamDown, says the stream will not come back.
	Final bool
}

// Transcript is the event's words as a Transcript, for StreamEndOfTurn and
// StreamEarlyEndOfTurn.
func (e StreamEvent) Transcript() Transcript {
	return Transcript{Text: e.Text, Language: e.Language, Source: e.Source}
}

// StreamConfig describes the audio a stream will be given.
type StreamConfig struct {
	// SampleRate is the rate of the PCM passed to Stream.Write: the line's
	// own rate, so a recognizer that takes it needs no resampling.
	SampleRate int
	// Language is the call's language, "" when it is not fixed.
	Language string
}

// StreamingTranscriber listens to a call as it happens and reports the
// caller's words and turns, where a Transcriber is handed one finished
// utterance.
type StreamingTranscriber interface {
	// OpenStream starts a stream for one call. It does not wait for a
	// connection: the stream reports StreamUp once it is listening. An error
	// means the stream cannot be used at all (a missing key, a sample rate
	// the recognizer does not take). The stream lives until Close or until
	// ctx ends.
	OpenStream(ctx context.Context, cfg StreamConfig) (Stream, error)
}

// Stream is one call's audio going to a streaming recognizer and its events
// coming back.
type Stream interface {
	// Write gives the stream the next audio at StreamConfig.SampleRate. It
	// never waits on the network, and pcm is not kept after it returns.
	// Audio written while the stream is down is counted for the events'
	// offsets and otherwise dropped.
	Write(pcm []int16) error
	// Events is closed once the stream has stopped for good and released
	// everything it held.
	Events() <-chan StreamEvent
	// Close ends the stream, telling the recognizer the audio is over. It
	// returns once the connection is closed or its short wait has run out,
	// and may be called more than once.
	Close() error
}

type streamedKey struct{}

type streamed struct {
	tr   Transcript
	used atomic.Bool
}

// WithStreamed returns a context that carries tr, the final transcript a
// streaming recognizer gave for the audio about to be handed to a
// Transcriber. A Streamed transcriber answers from it instead of
// transcribing the audio again.
func WithStreamed(ctx context.Context, tr Transcript) context.Context {
	return context.WithValue(ctx, streamedKey{}, &streamed{tr: tr})
}

// StreamedFrom returns the transcript WithStreamed put in ctx.
func StreamedFrom(ctx context.Context) (Transcript, bool) {
	s, _ := ctx.Value(streamedKey{}).(*streamed)
	if s == nil {
		return Transcript{}, false
	}
	return s.tr, true
}

// StreamedUsed reports whether a Streamed transcriber answered from the
// transcript in ctx, rather than some transcriber transcribing the audio.
func StreamedUsed(ctx context.Context) bool {
	s, _ := ctx.Value(streamedKey{}).(*streamed)
	return s != nil && s.used.Load()
}

// Streamed answers with the streaming recognizer's transcript when the
// context carries one (WithStreamed) and asks Base otherwise. Put it where
// the batch recognizer would sit, under any wrappers that tidy a transcript,
// so streamed words pass through the same wrappers as batch ones.
//
// Without a Streamed in the chain a streamed turn's audio is transcribed
// again by the batch recognizer: the stream then only decides when the turn
// ends.
type Streamed struct {
	// Base transcribes turns that have no streamed transcript: every turn of
	// a call without a streaming recognizer, and the turns a streaming
	// recognizer did not finish (it was down, stalled or late).
	Base Transcriber
}

var _ Transcriber = Streamed{}

// Transcribe returns the context's streamed transcript, or Base's answer.
func (s Streamed) Transcribe(ctx context.Context, pcm16k []int16, lang string) (Transcript, error) {
	if st, _ := ctx.Value(streamedKey{}).(*streamed); st != nil {
		st.used.Store(true)
		return st.tr, nil
	}
	return s.Base.Transcribe(ctx, pcm16k, lang)
}
