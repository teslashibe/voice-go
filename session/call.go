package session

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/turn"
)

// DefaultSayMargin is how long Say waits for the line to report a line's
// last mark beyond the time its audio takes to play, when
// SayOptions.Timeout is zero.
const DefaultSayMargin = 3 * time.Second

// DefaultSaySynthTimeout is how long a Say line's voice may go without
// giving audio, when SayOptions.SynthTimeout is zero. The voices in package
// tts bound only the wait for an answer to start (tts.Zonos3.HeaderTimeout,
// 3 s, with one retry; tts.Kokoro has no bound), not a stream that stops
// mid-line. 8 s lets a slow first answer and its retry through.
const DefaultSaySynthTimeout = 8 * time.Second

// Errors from Call and Session methods.
var (
	// ErrCallEnded: the call ended (or was released) before the request
	// could be carried out.
	ErrCallEnded = errors.New("session: the call has ended")
	// ErrNotHeard: a Say line was not heard in full, or not known to be.
	// Every Say error but ErrCallEnded and ctx's wraps it; test with
	// errors.Is, and use ErrSayTimeout and ErrSayCut to tell the cases
	// apart.
	ErrNotHeard = errors.New("session: the line was not heard in full")
	// ErrSayTimeout: all of a Say line's audio was sent, but the line didn't
	// report its marks within SayOptions.Timeout, so the caller may well
	// have heard it. It wraps ErrNotHeard.
	ErrSayTimeout = fmt.Errorf("session: the line's marks didn't come in time: %w", ErrNotHeard)
	// ErrSayCut: a Say line was cut before the caller heard all of it: its
	// audio failed or stalled, or the call started ending (or was
	// released) while it played. It wraps ErrNotHeard.
	ErrSayCut = fmt.Errorf("session: the line was cut: %w", ErrNotHeard)
	// ErrSayStalled: the voice gave no audio for SayOptions.SynthTimeout
	// while a Say line was being made, so the rest of the line was given
	// up. It wraps ErrSayCut, and so ErrNotHeard.
	ErrSayStalled = fmt.Errorf("session: the voice stalled: %w", ErrSayCut)
	// ErrHoldNotApplied: Hold's ctx ended before the session took the
	// request, so the call was not put on hold. Hold returns it wrapped
	// with ctx's error.
	ErrHoldNotApplied = errors.New("session: the hold was not applied")
	// ErrResumeNotApplied: Resume's ctx ended before the session took the
	// request, so the call is still on hold. Resume returns it wrapped with
	// ctx's error.
	ErrResumeNotApplied = errors.New("session: the resume was not applied")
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

// SayOptions change how Call.SayWith waits for the caller to hear a line.
type SayOptions struct {
	// Timeout bounds the wait for the line's marks, counted from when its
	// audio has all been sent to the line. Zero waits for as long as the
	// audio queued on the line still takes to play, plus DefaultSayMargin.
	// Negative waits as long as it takes, as v0.2.0 did. When it passes,
	// Say returns ErrSayTimeout, the sentences still waiting are reported as
	// BotEntry events, and the call goes on as if their marks had come.
	Timeout time.Duration
	// SynthTimeout bounds how long the voice may go without giving audio
	// while the line is made: before each sentence's first audio (the
	// request included) and between its pieces. Time the line takes to
	// accept audio doesn't count. When it passes, that sentence and the rest
	// of the line are given up and Say returns ErrSayStalled once the
	// sentences already sent have been heard, so a voice that stalls
	// mid-line holds Say up for about SynthTimeout plus the audio already
	// queued. Zero uses DefaultSaySynthTimeout; negative waits as long as
	// the voice takes, as v0.2.1 did.
	SynthTimeout time.Duration
	// HeardOnTimeout counts the sentences whose marks didn't come before
	// Timeout as heard: their BotEntry has Heard set and they join the
	// history. Left false, they are reported as not heard and left out of
	// the history.
	HeardOnTimeout bool
}

// Say speaks text on the call through the session's voice and line cache,
// one mark per sentence, reports each sentence to the Observer as a
// BotEntry of kind EntrySay, and adds what the caller heard to the history.
// It returns once the caller has heard the last sentence, or with
// ErrSayCut if any of it was cut, ErrSayStalled if the voice stalled (see
// SayOptions.SynthTimeout), ErrSayTimeout if the line didn't report its
// marks in time (see SayOptions.Timeout), ErrCallEnded if the call ended
// first, or ctx's error; the first three wrap ErrNotHeard. The line plays
// at once, alongside a turn in progress if there is one (wait fillers hold
// off while it plays), and the caller can't interrupt it until its last
// mark is reported. Ending ctx stops the wait, not the line. Say works
// during a Hold, and a Hold that comes while it plays doesn't cut it. It is
// SayWith with the zero SayOptions.
func (cl *Call) Say(ctx context.Context, text string) error {
	return cl.SayWith(ctx, text, SayOptions{})
}

// SayWith is Say with options.
func (cl *Call) SayWith(ctx context.Context, text string, opt SayOptions) error {
	req := &sayReq{text: text, opt: opt, done: make(chan error, 1)}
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

// Hold stops the model and keeps the line for the app: the turn in
// progress is cancelled (its tool calls run on to their own timeouts, but
// say nothing more), agent audio not yet heard is cleared, and until
// Resume or Release the session starts no new turn and says no idle,
// resume, filler, tool or wait line. Say keeps working, so an app can Hold,
// Say a handoff line and Release. The caller can't interrupt during a hold;
// words they say are reported as CallerTurn events and answered after
// Resume. The silence timeout doesn't run during a hold; MaxDuration does.
// Hold clears only when there is model audio to clear. A line can only
// clear everything queued on it, so a Say line still playing then is said
// again from the first sentence the caller hadn't heard in full: the
// sentences the clear cut are reported as BotEntry events not heard, then
// again as they are said, and that Say returns once the caller has heard
// the rest. Hold returns once the call is on hold, ErrCallEnded when it
// has ended or is ending, or ErrHoldNotApplied wrapped with ctx's error
// when ctx ends before the session takes the request (the call is not
// put on hold then). Once the session has taken it, Hold waits for it to be applied,
// which takes no longer than clearing the line.
func (cl *Call) Hold(ctx context.Context) error { return cl.hold(ctx, true) }

// Resume takes the call off hold: words the caller said during the hold
// get their turn, and idle lines and the silence timeout run again. It does
// nothing on a call that isn't on hold. Like Hold, it returns
// ErrResumeNotApplied wrapped with ctx's error when ctx ends before the
// session takes the request; the call is then still on hold.
func (cl *Call) Resume(ctx context.Context) error { return cl.hold(ctx, false) }

func (cl *Call) hold(ctx context.Context, on bool) error {
	notApplied := ErrHoldNotApplied
	if !on {
		notApplied = ErrResumeNotApplied
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("%w: %w", notApplied, err)
	}
	req := &holdReq{on: on, done: make(chan error, 1)}
	select {
	case cl.c.ev <- req:
	case <-cl.c.quit:
		return ErrCallEnded
	case <-ctx.Done():
		return fmt.Errorf("%w: %w", notApplied, ctx.Err())
	}
	// Taken: the loop answers as soon as it gets to it, so ctx no longer
	// decides the outcome.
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

// SayWith speaks text on the Session's only running call; see Call.SayWith.
func (s *Session) SayWith(ctx context.Context, text string, opt SayOptions) error {
	cl, err := s.only()
	if err != nil {
		return err
	}
	return cl.SayWith(ctx, text, opt)
}

// Hold puts the Session's only running call on hold; see Call.Hold.
func (s *Session) Hold(ctx context.Context) error {
	cl, err := s.only()
	if err != nil {
		return err
	}
	return cl.Hold(ctx)
}

// Resume takes the Session's only running call off hold; see Call.Resume.
func (s *Session) Resume(ctx context.Context) error {
	cl, err := s.only()
	if err != nil {
		return err
	}
	return cl.Resume(ctx)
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
	c.dropIdleGen() // the agent is about to talk: no idle line now
	j := c.startSentences(req.text, turn.SplitSentences(req.text), EntrySay, false, synthTimeout(req.opt))
	j.say = req
	c.says = append(c.says, j)
	c.saying.Add(1)
}

// synthTimeout is the stall bound a Say line's voice gets, or 0 for none.
func synthTimeout(opt SayOptions) time.Duration {
	switch {
	case opt.SynthTimeout == 0:
		return DefaultSaySynthTimeout
	case opt.SynthTimeout < 0:
		return 0
	}
	return opt.SynthTimeout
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
	if len(sents) < len(j.sentences) {
		j.sayErr = ErrSayCut
	}
	for _, s := range sents {
		switch {
		case s.Mark == "":
			j.sayErr = ErrSayCut
		case c.droppedSay[s.Mark]:
			delete(c.droppedSay, s.Mark)
			j.sayErr = ErrSayCut
		case c.heard[s.Mark]:
		default:
			c.sayWait[s.Mark] = j
			j.sayPending++
		}
	}
	if j.stalled {
		j.sayErr = ErrSayStalled
	}
	if j.sayPending == 0 {
		c.answerSay(j, j.sayErr)
		return
	}
	if j.say == nil || j.say.opt.Timeout < 0 {
		return
	}
	wait := j.say.opt.Timeout
	if wait == 0 {
		c.mu.Lock()
		end := j.playEnd
		c.mu.Unlock()
		wait = max(end.Sub(c.clock.Now()), 0) + DefaultSayMargin
	}
	j.sayTimer = c.clock.AfterFunc(wait, func() { c.send(sayTimedOut{job: j}) })
}

// sayTimedOut gives up on a Say job's marks: the sentences still waiting are
// reported (heard or not, as SayOptions.HeardOnTimeout says) and forgotten,
// so the call goes on, and Say returns ErrSayTimeout.
func (c *call) sayTimedOut(j *job) {
	if j.say == nil {
		return // answered meanwhile
	}
	heard := j.say.opt.HeardOnTimeout
	var late []markInfo
	for m, x := range c.sayWait {
		if x != j {
			continue
		}
		delete(c.sayWait, m)
		if heard {
			c.heard[m] = true
		}
		c.mu.Lock()
		info, ok := c.marks[m]
		delete(c.marks, m)
		c.mu.Unlock()
		if ok {
			late = append(late, info)
		}
	}
	sort.Slice(late, func(a, b int) bool { return late[a].seq < late[b].seq })
	for _, info := range late {
		if heard {
			c.lastHeard = info.s.Text
		}
		c.observe(c.entry(info, heard))
	}
	c.answerSay(j, ErrSayTimeout)
}

func (c *call) answerSay(j *job, err error) {
	if j.sayTimer != nil {
		j.sayTimer.Stop()
		j.sayTimer = nil
	}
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
	c.dropIdleGen()
	if j := c.job; j != nil {
		j.cut = true
		j.cancel()
	}
	for _, j := range c.says {
		j.cut = true
		j.cancel()
	}
	if c.outstanding() > 0 {
		_ = c.clearLine()
		c.drainPlayed()
		c.dropMarks()
	}
	c.released = true
	c.finish(EndReleased, nil)
}

// hold puts the call on hold or takes it off; see Call.Hold.
func (c *call) hold(on bool) error {
	if c.ending != "" || c.finished {
		return ErrCallEnded
	}
	if !on {
		c.held = false
		return nil
	}
	if c.held {
		return nil
	}
	c.held = true
	// A turn begun early, before the hold, is not the answer to give after it.
	c.withdrawEarly("held")
	c.dropIdleGen()
	c.disarm(timerResume)
	c.resume = nil
	modelAudio := c.job != nil
	c.mu.Lock()
	for _, info := range c.marks {
		if info.kind != EntrySay {
			modelAudio = true
		}
	}
	c.mu.Unlock()
	if j := c.job; j != nil {
		j.cut = true
		j.cancel()
	}
	if modelAudio {
		says := c.detachSays()
		_ = c.clearLine()
		c.drainPlayed()
		c.dropMarks()
		for _, d := range says {
			if slices.Contains(c.says, d.job) {
				// Still sending: its heard part joins the history when its
				// jobDone comes, so the rest waits for that to keep the
				// history in the order the caller heard it.
				d.job.resay = &d
				continue
			}
			c.resay(d)
		}
	}
	if n := c.next; n != nil {
		c.next = nil
		c.holdTurn(*n)
	}
	return nil
}

// detachedSay is a Say request taken from the job that was playing it, to
// be said again after a clear.
type detachedSay struct {
	job *job
	req *sayReq
	err error // the job's Say error when it was detached
}

// detachSays takes every unanswered Say request off its job, oldest first,
// and stops the jobs still sending audio, so a clear neither answers them
// nor lets their audio go on after it.
func (c *call) detachSays() []detachedSay {
	seen := map[*job]bool{}
	var jobs []*job
	add := func(j *job) {
		if j.say != nil && !seen[j] {
			seen[j] = true
			jobs = append(jobs, j)
		}
	}
	for _, j := range c.says {
		add(j)
	}
	for _, j := range c.sayWait {
		add(j)
	}
	sort.Slice(jobs, func(a, b int) bool { return jobs[a].seq < jobs[b].seq })
	var out []detachedSay
	for _, j := range jobs {
		out = append(out, detachedSay{job: j, req: j.say, err: j.sayErr})
		j.say = nil
		if j.sayTimer != nil {
			j.sayTimer.Stop()
			j.sayTimer = nil
		}
		j.cut = true
		j.cancel() // a no-op once the job has sent all its audio
	}
	return out
}

// resay says again the part of a detached Say line the caller hadn't heard
// when the line was cleared, and hands its request to the new job. It runs
// once the old job has stopped sending and recorded its history. Marks
// are heard in the order they were queued, so the caller heard everything
// up to the last heard sentence; a sentence before it that never got a
// mark (its audio failed) stays missed.
func (c *call) resay(d detachedSay) {
	if c.ending != "" || c.finished { // the call began ending while the old job stopped
		select {
		case d.req.done <- ErrSayCut:
		default:
		}
		return
	}
	j := d.job
	last := -1
	for i := range j.sentences {
		if c.heard[fmt.Sprintf("%s.%d", j.name, i+1)] {
			last = i
		}
	}
	err := d.err
	for i := 0; i < last; i++ {
		if !c.heard[fmt.Sprintf("%s.%d", j.name, i+1)] {
			err = ErrSayCut
		}
	}
	rest := j.sentences[last+1:]
	if len(rest) == 0 { // the last mark came in just before the clear
		select {
		case d.req.done <- err:
		default:
		}
		return
	}
	nj := c.startSentences(strings.Join(rest, " "), rest, EntrySay, false, synthTimeout(d.req.opt))
	nj.say = d.req
	nj.sayErr = err
	c.says = append(c.says, nj)
	c.saying.Add(1)
}

// holdTurn keeps a caller turn that came during a hold for Resume: words
// already transcribed are queued, and audio is transcribed first.
func (c *call) holdTurn(t pendingTurn) {
	switch {
	case t.text != "":
		c.queued = append(c.queued, t.text)
	case t.utt != nil && len(t.audio) > 0:
		c.transcribeWith(t.utt, t.audio, true, t.streamed)
	}
}
