package llm

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ErrFirstTokenTimeout means a Stream call was given up because the model
// had sent nothing within OpenAI.FirstTokenTimeout. Test with errors.Is.
var ErrFirstTokenTimeout = errors.New("llm: no first token in time")

// ErrReplyTimeout means a Stream call was given up because its answer was
// not complete within OpenAI.ReplyTimeout. Test with errors.Is.
var ErrReplyTimeout = errors.New("llm: reply not finished in time")

// limits are the time limits of one Stream call.
type limits struct {
	// ctx is the call's context: the caller's, ended early when a limit
	// passes.
	ctx                  context.Context
	cancel               context.CancelCauseFunc
	first, whole         *time.Timer // nil when that limit is off
	firstWait, wholeWait time.Duration
	started              bool // the first event came in time
}

// limits starts the call's limits, from now. The caller ends them with stop.
func (c *OpenAI) limits(ctx context.Context) *limits {
	l := &limits{firstWait: c.FirstTokenTimeout, wholeWait: c.ReplyTimeout}
	l.ctx, l.cancel = context.WithCancelCause(ctx)
	if l.firstWait > 0 {
		l.first = time.AfterFunc(l.firstWait, func() { l.cancel(ErrFirstTokenTimeout) })
	}
	if l.wholeWait > 0 {
		l.whole = time.AfterFunc(l.wholeWait, func() { l.cancel(ErrReplyTimeout) })
	}
	return l
}

// token is called before each event is passed on and ends the wait for the
// first. It reports false when that wait had already run out: the event is
// then too late to pass on.
func (l *limits) token() bool {
	if l.first == nil || l.started {
		return true
	}
	if !l.first.Stop() {
		l.cancel(ErrFirstTokenTimeout) // it fired; the cause is set before anyone asks
		return false
	}
	l.started = true
	return true
}

// passed is the limit that ended the call, with its length, or nil when
// none did.
func (l *limits) passed() error {
	switch cause := context.Cause(l.ctx); {
	case l.first != nil && cause == ErrFirstTokenTimeout:
		return fmt.Errorf("%w (%s)", ErrFirstTokenTimeout, l.firstWait)
	case l.whole != nil && cause == ErrReplyTimeout:
		return fmt.Errorf("%w (%s)", ErrReplyTimeout, l.wholeWait)
	}
	return nil
}

// stop ends the limits and releases the call's context.
func (l *limits) stop() {
	if l.first != nil {
		l.first.Stop()
	}
	if l.whole != nil {
		l.whole.Stop()
	}
	l.cancel(nil)
}
