package tts

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// ErrFirstAudioTimeout means a Speak call was given up because its first
// audio had not come within the voice's FirstAudioTimeout. Test with
// errors.Is.
var ErrFirstAudioTimeout = errors.New("tts: no first audio in time")

// firstAudio bounds one Speak call's wait for its first audio.
type firstAudio struct {
	// ctx is the call's context: the caller's, ended early when the wait
	// runs out.
	ctx    context.Context
	cancel context.CancelCauseFunc
	wait   time.Duration
	timer  *time.Timer // nil when there is no limit
	come   bool        // the first audio came in time
}

// awaitFirstAudio starts the wait, from now, for a call made with ctx. There
// is no limit when wait is 0 or less. The caller ends it with stop.
func awaitFirstAudio(ctx context.Context, wait time.Duration) *firstAudio {
	f := &firstAudio{wait: wait}
	f.ctx, f.cancel = context.WithCancelCause(ctx)
	if wait > 0 {
		f.timer = time.AfterFunc(wait, func() { f.cancel(ErrFirstAudioTimeout) })
	}
	return f
}

// arrived is called with the call's audio as it comes and ends the wait at
// the first of it. It reports false when the wait had already run out: that
// audio is then too late to pass on.
func (f *firstAudio) arrived() bool {
	if f.timer == nil || f.come {
		return true
	}
	if !f.timer.Stop() {
		f.cancel(ErrFirstAudioTimeout) // it fired; the cause is set before anyone asks
		return false
	}
	f.come = true
	return true
}

// expired is ErrFirstAudioTimeout, with the wait, when the wait ran out
// before the caller's own context ended, and nil otherwise.
func (f *firstAudio) expired() error {
	if f.timer != nil && context.Cause(f.ctx) == ErrFirstAudioTimeout {
		return fmt.Errorf("%w (%s)", ErrFirstAudioTimeout, f.wait)
	}
	return nil
}

// stop ends the wait and releases the call's context.
func (f *firstAudio) stop() {
	if f.timer != nil {
		f.timer.Stop()
	}
	f.cancel(nil)
}
