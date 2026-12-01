package session

import (
	"context"
	"errors"
	"strings"

	"github.com/teslashibe/voice-go/turn"
)

// Errors from Call and Session methods.
var (
	// ErrCallEnded: the call ended (or was released) before the request
	// could be carried out.
	ErrCallEnded = errors.New("session: the call has ended")
	// ErrNotHeard: a Say line was cut before the caller heard all of it
	// (the call ending, or its audio failing).
	ErrNotHeard = errors.New("session: the line was not heard in full")
	// ErrNoCall: Session.Say or Session.Release found no running call.
	ErrNoCall = errors.New("session: no call is running")
	// ErrManyCalls: Session.Say or Session.Release found more than one
	// running call; use the Call that Start returned instead.
	ErrManyCalls = errors.New("session: more than one call is running")
)

// Call is one call a Session is running, as Start returns it. Its methods
// are safe to use from any goroutine, including from inside a tool call.
type Call struct {
	c      *call
	done   chan struct{}
	reason EndReason
	err    error
}

// Start begins a call on line and returns at once. Wait gives what Run
// would have returned. The call runs until the line closes, the session ends
// it, ctx ends, or Release hands the line back.
func (s *Session) Start(ctx context.Context, line Line) (*Call, error) {
	c, err := s.newCall(ctx, line)
	if err != nil {
		return nil, err
	}
	cl := &Call{c: c, done: make(chan struct{})}
	s.mu.Lock()
	s.calls[cl] = true
	s.mu.Unlock()
	go func() {
		cl.reason, cl.err = c.run(ctx)
		s.mu.Lock()
		delete(s.calls, cl)
		s.mu.Unlock()
		close(cl.done)
	}()
	return cl, nil
}

// Wait blocks until the call is over and says why, as Run does.
func (cl *Call) Wait() (EndReason, error) {
	<-cl.done
	return cl.reason, cl.err
}

// Done closes once the call is over and Wait would return.
func (cl *Call) Done() <-chan struct{} { return cl.done }

// Say speaks text on the call through the session's voice and line cache,
// one mark per sentence, reports each sentence to the Observer as a
// BotEntry of kind EntrySay, and adds what the caller heard to the history.
// It returns once the caller has heard the last sentence, or with
// ErrNotHeard if any of it was cut, ErrCallEnded if the call ended first,
// or ctx's error. The line plays at once, alongside a turn in progress if
// there is one (wait fillers hold off while it plays), and the caller
// can't interrupt it. Ending ctx stops the wait, not the line.
func (cl *Call) Say(ctx context.Context, text string) error {
	req := &sayReq{text: text, done: make(chan error, 1)}
	select {
	case cl.c.ev <- req:
	case <-cl.c.quit:
		return ErrCallEnded
	case <-ctx.Done():
		return ctx.Err()
	}
	select {
	case err := <-req.done:
		return err
	case <-cl.done:
		select {
		case err := <-req.done:
			return err
		default:
			return ErrCallEnded
		}
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Release ends the model's part of the call without hanging up: the turn in
// progress is cancelled, agent audio not yet heard is cleared, and Run (or
// Wait) returns EndReleased with the line still up, so the code that called
// Run can hand it on (to a transfer, say). Release doesn't wait for that:
// Run returns once everything the call started has finished, including a
// tool call that called Release, so don't wait for Run inside that tool.
func (cl *Call) Release(ctx context.Context) error {
	select {
	case cl.c.ev <- releaseReq{}:
		return nil
	case <-cl.c.quit:
		return ErrCallEnded
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Say speaks text on the Session's only running call; see Call.Say. With
// several calls running it returns ErrManyCalls.
func (s *Session) Say(ctx context.Context, text string) error {
	cl, err := s.only()
	if err != nil {
		return err
	}
	return cl.Say(ctx, text)
}

// Release hands back the line of the Session's only running call; see
// Call.Release. With several calls running it returns ErrManyCalls.
func (s *Session) Release(ctx context.Context) error {
	cl, err := s.only()
	if err != nil {
		return err
	}
	return cl.Release(ctx)
}

func (s *Session) only() (*Call, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch len(s.calls) {
	case 0:
		return nil, ErrNoCall
	case 1:
		for cl := range s.calls {
			return cl, nil
		}
	}
	return nil, ErrManyCalls
}

// ---- on the loop goroutine ----

func (c *call) startSay(req *sayReq) {
	if c.ending != "" || c.finished {
		req.done <- ErrCallEnded
		return
	}
	if strings.TrimSpace(req.text) == "" {
		req.done <- nil
		return
	}
	j := c.startLine(req.text, EntrySay, false)
	j.say = req
	c.says = append(c.says, j)
	c.saying.Add(1)
}

// sayFinished runs when a Say line's audio has all been sent: it answers
// the request once every mark is heard.
func (c *call) sayFinished(j *job, sents []turn.Sentence) {
	c.saying.Add(-1)
	for i, x := range c.says {
		if x == j {
			c.says = append(c.says[:i], c.says[i+1:]...)
			break
		}
	}
	if len(sents) < len(turn.SplitSentences(j.text)) {
		j.sayErr = ErrNotHeard
	}
	for _, s := range sents {
		switch {
		case s.Mark == "":
			j.sayErr = ErrNotHeard
		case c.droppedSay[s.Mark]:
			delete(c.droppedSay, s.Mark)
			j.sayErr = ErrNotHeard
		case c.heard[s.Mark]:
		default:
			c.sayWait[s.Mark] = j
			j.sayPending++
		}
	}
	if j.sayPending == 0 {
		c.answerSay(j, j.sayErr)
	}
}

func (c *call) answerSay(j *job, err error) {
	if j.say == nil {
		return
	}
	select {
	case j.say.done <- err:
	default:
	}
	j.say = nil
}

// release ends the call's model side and leaves the line up.
func (c *call) release() {
	if c.finished {
		return
	}
	if j := c.job; j != nil {
		j.cut = true
		j.cancel()
	}
	for _, j := range c.says {
		j.cut = true
		j.cancel()
	}
	if c.outstanding() > 0 {
		c.playMu.Lock()
		_ = c.line.Clear(c.ctx)
		c.playMu.Unlock()
		c.drainPlayed()
		c.dropMarks()
	}
	c.released = true
	c.finish(EndReleased, nil)
}
