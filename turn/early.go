package turn

import (
	"context"
	"sync"
)

// Early marks a turn that was begun before the caller was known to have
// finished (a recognizer's early end of turn). Whoever began it either
// confirms it, when the caller had finished with exactly the words the turn
// was begun on, or cancels the turn's context, when they had not.
//
// Until it is confirmed Run does one thing only: it sends the first model
// request to Deps.EarlyModel and keeps the answer. It does not transcribe,
// report the caller's words, ask Ignore or FixedReply, ask Deps.Model,
// speak, or call a tool. A turn cancelled before it was confirmed has done
// none of those and returns an empty Result.
type Early struct {
	ch        chan struct{}
	once      sync.Once
	utterance []int16
}

// NewEarly returns an unconfirmed Early.
func NewEarly() *Early { return &Early{ch: make(chan struct{})} }

// Confirm lets the turn go ahead. utterance, when not nil, is the audio of
// the caller's whole turn: it replaces Input.Utterance, which was cut where
// the turn was begun. Only the first call counts.
func (e *Early) Confirm(utterance []int16) {
	e.once.Do(func() {
		e.utterance = utterance
		close(e.ch)
	})
}

// Confirmed reports whether Confirm has been called.
func (e *Early) Confirmed() bool {
	select {
	case <-e.ch:
		return true
	default:
		return false
	}
}

func (e *Early) wait(ctx context.Context) error {
	select {
	case <-e.ch:
		return nil
	default:
	}
	select {
	case <-e.ch:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

type earlyKey struct{}

// WithEarly returns a context that makes the turn run on it an early one.
func WithEarly(ctx context.Context, e *Early) context.Context {
	return context.WithValue(ctx, earlyKey{}, e)
}

// EarlyFrom returns the Early in ctx, nil when the turn is not an early one.
func EarlyFrom(ctx context.Context) *Early {
	e, _ := ctx.Value(earlyKey{}).(*Early)
	return e
}
