package turn

import "time"

// Clock tells the time and runs timers. Turns and sessions take one so tests
// can drive time by hand instead of sleeping.
type Clock interface {
	Now() time.Time
	// AfterFunc calls f once d has passed. f must not block: it may run on
	// the goroutine that moves a test clock forward.
	AfterFunc(d time.Duration, f func()) Timer
}

// Timer is a pending AfterFunc call.
type Timer interface {
	// Stop cancels the call. It reports false if the call already ran or
	// was already stopped.
	Stop() bool
}

// SystemClock is the real clock.
type SystemClock struct{}

// Now returns time.Now().
func (SystemClock) Now() time.Time { return time.Now() }

// AfterFunc runs f on its own goroutine after d, like time.AfterFunc.
func (SystemClock) AfterFunc(d time.Duration, f func()) Timer { return time.AfterFunc(d, f) }
