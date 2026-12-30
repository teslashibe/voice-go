// Package session runs one phone or app call: it listens to the caller,
// decides when they've finished, runs a turn, plays the answer, lets the
// caller cut in, and keeps the call's timers (idle lines, silence and
// length limits). Transports implement Line; the session drives it.
package session

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

// preroll is audio kept from before the detector's speech start, so the
// first syllable isn't lost.
const preroll = 300 * time.Millisecond

// maxUtterance caps how much of one utterance is kept.
const maxUtterance = 120 * time.Second

// Session runs calls with one Config. Its calls share nothing but the
// config and the line cache, so one Session can run many calls at once.
type Session struct {
	cfg Config

	mu    sync.Mutex
	calls map[*Call]bool // calls running now
}

// New checks cfg, fills in defaults and returns a Session.
func New(cfg Config) (*Session, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	cfg.defaults()
	return &Session{cfg: cfg, calls: map[*Call]bool{}}, nil
}

// Config returns the session's config with defaults filled in.
func (s *Session) Config() Config { return s.cfg }

// Run runs one call on line until it ends, and says why. The error is set
// only when the session could not go on (EndError). Run hangs up the line
// when the session ends the call, but not after Release; every goroutine it
// started has finished when it returns, including tool calls still running
// when the line closed.
func (s *Session) Run(ctx context.Context, line Line) (EndReason, error) {
	cl, err := s.Start(ctx, line)
	if err != nil {
		return EndError, err
	}
	return cl.Wait()
}

func (s *Session) newCall(ctx context.Context, line Line) (*call, error) {
	cfg := &s.cfg
	rate := line.SampleRate()
	if rate <= 0 {
		return nil, fmt.Errorf("session: line sample rate %d", rate)
	}
	det, err := cfg.Detector()
	if err != nil {
		return nil, fmt.Errorf("session: detector: %w", err)
	}
	c := &call{
		cfg: cfg, line: line, rate: rate, clock: cfg.Clock, det: det,
		ep:         vad.NewEndpointer(cfg.Endpointer),
		in:         newStreamResampler(rate, 16000),
		ev:         make(chan any, 256),
		quit:       make(chan struct{}),
		marks:      map[string]markInfo{},
		heard:      map[string]bool{},
		picker:     fillers.NewPicker(cfg.WaitFillers, cfg.Rand),
		sayWait:    map[string]*job{},
		droppedSay: map[string]bool{},
		replyWait:  map[string]*replyWatch{},
		gone:       make(chan struct{}),
	}
	base := context.WithValue(context.WithoutCancel(ctx), lineGoneKey{}, (<-chan struct{})(c.gone))
	c.ctx, c.cancel = context.WithCancel(base)
	return c, nil
}

type markInfo struct {
	s    turn.Sentence
	kind EntryKind
	seq  int // order the mark was queued in
}

type job struct {
	name          string
	seq           int // order the job was started in
	kind          EntryKind
	isTurn        bool
	interruptible bool
	ctx           context.Context
	cancel        context.CancelFunc
	utt           *utterance
	cut           bool
	text          string       // a line job's text
	sentences     []string     // a line job's sentences, in order
	stalled       bool         // the voice gave no audio within the line's synthesis bound (set before jobDone)
	opening       bool         // a turn that speaks first (FirstMessageFromModel)
	say           *sayReq      // the request a Say job answers
	resay         *detachedSay // a Say request a Hold took from this job while it was still sending, said again once it stops
	sayPending    int          // its marks not yet heard
	sayErr        error
	sayTimer      turn.Timer // ends the wait for a Say job's marks
	playEnd       time.Time  // when the job's audio queued so far should finish playing (guarded by call.mu)
	withdrawn     bool       // an early turn that was cancelled before it was confirmed: its result is dropped
	// over is set when a turn job's turn.Run has returned, before the loop
	// hears of it: an early turn that is over cannot be confirmed.
	over atomic.Bool

	mu    sync.Mutex
	notes map[string]turn.Sentence
	audio time.Duration
}

func (j *job) note(s turn.Sentence) {
	j.mu.Lock()
	j.notes[s.Mark] = s
	j.audio += s.Audio
	j.mu.Unlock()
}

type uttMode int

const (
	uttQuiet uttMode = iota // began while the agent was quiet
	uttOver                 // began while the agent was talking or working
)

type utterance struct {
	probeHint      string        // recovery already played for this still-open utterance
	start, end     time.Duration // stream offsets
	startAt, endAt time.Time
	mode           uttMode
	bargedIn       bool
	checking       bool
	lastCheck      time.Duration
	pausing        bool // the end-of-turn hook said the caller isn't done
	pauseGen       int
	checkedVoice   time.Duration // the speech end EndOfTurnCheck was last asked about
	checkPending   bool          // that check hasn't answered yet
	awaitCheck     bool          // pausing until that check answers (or EndOfTurnWait)
	keepAt         time.Duration // EndOfTurnCheck said keep listening at the pause after this speech end
	keep           bool
	noStream       bool      // the streaming recognizer did not hear this turn from its start: the silence rule ends it
	streamWait     bool      // the silence rule fired and waits on the recognizer's end of turn (with pausing)
	endedBy        string    // what ended the turn, for CallerTurn.EndedBy
	voiceAt        time.Time // when the caller's speech ended, zero when unknown
	early          bool      // its reply was begun on an early end of turn
}

type pendingTurn struct {
	audio    []int16
	text     string
	utt      *utterance
	reported bool            // the caller's words were already reported
	streamed *stt.Transcript // the streaming recognizer's final transcript for audio
}

type jobDone struct {
	job   *job
	res   *turn.Result
	err   error
	sents []turn.Sentence // a line job's sentences
}

type sttDone struct {
	utt   *utterance
	final bool
	text  string
	tr    stt.Transcript
	err   error
	at    time.Time // when the transcript was in hand
}

type checkDone struct {
	utt      *utterance
	at       time.Duration // the speech end it was asked about
	text     string
	tr       stt.Transcript
	decision TurnDecision
	failed   bool // the transcript failed; the hook was not asked
}

type sayReq struct {
	text string
	opt  SayOptions
	done chan error // buffered; answered once
}

type releaseReq struct{}

// holdReq puts the call on hold (on) or takes it off.
type holdReq struct {
	on   bool
	done chan error // buffered; answered once
}

// sayTimedOut: a Say job's marks didn't come within its timeout.
type sayTimedOut struct{ job *job }

type interjectReq struct {
	job   *job
	reply chan []string
}

type timerKind int

const (
	timerIdle timerKind = iota
	timerSilence
	timerMax
	timerPause
	timerClosing
	timerResume
	timerLongSpeech
	timerOutbound
	numTimers
)

type speechProbeDone struct {
	utt *utterance
	tr  stt.Transcript
}

type timerFired struct {
	kind timerKind
	gen  int
}

type call struct {
	cfg    *Config
	line   Line
	rate   int
	clock  turn.Clock
	start  time.Time
	ctx    context.Context
	cancel context.CancelFunc
	ev     chan any
	quit   chan struct{}
	wg     sync.WaitGroup
	obsMu  sync.Mutex
	picker *fillers.Picker
	playMu sync.Mutex // one Play at a time, and none while Clear runs

	mu           sync.Mutex // guards marks, toolWait, backoffUntil, sayEnd and lineEnd, shared with job goroutines
	marks        map[string]markInfo
	markSeq      int
	toolWait     bool
	backoffUntil time.Time // no agent audio starts before this, after a barge-in
	sayEnd       time.Time // when Say audio sent so far should finish playing
	lineEnd      time.Time // when all agent audio sent so far should finish playing
	speaking     atomic.Bool
	lastSpeech   atomic.Int64  // unix nanoseconds of the last frame the caller was speaking, 0 when never
	saying       atomic.Int32  // Say lines in progress
	gone         chan struct{} // closed once the line is gone (LineGone)
	goneOnce     sync.Once

	// Everything below belongs to the loop goroutine.
	stream   stt.Stream  // the streaming recognizer's stream, nil without one
	st       streamState // what it last said
	early    *earlyTurn  // a turn begun on an early end of turn, not yet confirmed
	det      vad.Detector
	detErr   error
	ep       *vad.Endpointer
	in       *streamResampler
	frame    []int16
	pos      time.Duration
	rec      []int16
	recStart time.Duration

	utt         *utterance
	sttPending  int
	firstPrefix *job
	job         *job
	lastInterr  bool
	jobSeq      int
	next        *pendingTurn
	queued      []string
	interject   []string
	ijReq       *interjectReq

	history     []llm.Message
	pendingHist []turn.Result
	heard       map[string]bool
	replyWait   map[string]*replyWatch // reply marks not yet heard, for ReplyHeard

	quiet       bool
	activity    bool
	silenceBase time.Time
	idleCount   int
	idleSaid    []string // idle lines said in this silence
	idleGen     *idleGen // Idle.Generate writing the next idle line
	timerGen    [numTimers]int
	timers      [numTimers]turn.Timer

	epBase    time.Duration // stream offset the endpointer started counting from
	inVoice   bool          // the last frame was voice (with the endpointer's hysteresis)
	lastVoice time.Duration // stream offset where the last voice frame ended
	lastHeard string        // the last agent sentence the caller heard

	resume     *resumeState
	says       []*job
	sayWait    map[string]*job // Say marks not yet heard
	droppedSay map[string]bool // Say marks dropped before their job finished
	ob         outboundState

	held     bool // Hold: no new turns or fixed lines until Resume or Release
	ending   EndReason
	closing  *job
	released bool
	finished bool
	reason   EndReason
	err      error
}

// resumeState is a barge-in waiting to see whether a caller turn follows.
type resumeState struct {
	text string // the cut sentence
	due  bool   // ResumeAfter has passed
}

func (c *call) since(t time.Time) time.Duration { return t.Sub(c.start) }

func (c *call) observe(e Event) {
	if c.cfg.Observer == nil {
		return
	}
	c.obsMu.Lock()
	defer c.obsMu.Unlock()
	c.cfg.Observer(e)
}

// send hands an event to the loop, unless the call is over.
func (c *call) send(e any) bool {
	select {
	case c.ev <- e:
		return true
	case <-c.quit:
		return false
	}
}

func (c *call) arm(k timerKind, d time.Duration) {
	c.disarm(k)
	g := c.timerGen[k]
	c.timers[k] = c.clock.AfterFunc(max(d, 0), func() { c.send(timerFired{kind: k, gen: g}) })
}

func (c *call) disarm(k timerKind) {
	c.timerGen[k]++
	if c.timers[k] != nil {
		c.timers[k].Stop()
		c.timers[k] = nil
	}
}

func (c *call) run(ctx context.Context) (EndReason, error) {
	c.start = c.clock.Now()
	c.openStream()
	if c.cfg.MaxDuration > 0 {
		c.arm(timerMax, c.cfg.MaxDuration)
	}
	if c.cfg.Prefill {
		c.prefill()
	}
	c.initOutbound()
	inbound, played, done := c.line.Inbound(), c.line.Played(), c.line.Done()
	// LineGone closes the moment the line's Done does, even while the loop
	// is busy or waiting on a tool to finish.
	watchStop, watchDone := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(watchDone)
		select {
		case <-done:
			c.lineGone()
		case <-watchStop:
		}
	}()
	c.after()
	for !c.finished {
		select {
		case <-ctx.Done():
			c.finish(EndCancelled, nil)
			c.hangup()
		case <-done:
			c.finish(EndLineClosed, nil)
		case pcm, ok := <-inbound:
			if !ok {
				c.lineGone()
				c.finish(EndLineClosed, nil)
				break
			}
			c.onInbound(pcm)
		case m := <-played:
			c.onPlayed(m)
		case e := <-c.ev:
			c.onEvent(e)
		}
		if !c.finished {
			c.after()
		}
	}

	for k := range c.timers {
		c.disarm(timerKind(k))
	}
	c.dropIdleGen()
	c.cancel()
	close(c.quit)
	if c.stream != nil {
		_ = c.stream.Close() // tells the recognizer the audio is over; its events then end
	}
	c.wg.Wait()
	close(watchStop)
	<-watchDone
	c.drainPlayed()
	c.dropMarks()
	for _, j := range c.says {
		c.answerSay(j, ErrCallEnded)
		if r := j.resay; r != nil {
			j.resay = nil
			select {
			case r.req.done <- ErrCallEnded:
			default:
			}
		}
	}
	for m, j := range c.sayWait {
		delete(c.sayWait, m)
		c.answerSay(j, ErrCallEnded)
	}
	c.det.Close()
	c.observe(CallEnded{At: c.since(c.clock.Now()), Reason: c.reason, Err: c.err})
	return c.reason, c.err
}

func (c *call) finish(r EndReason, err error) {
	if c.finished {
		return
	}
	c.finished = true
	c.withdrawEarly("ended")
	c.reason = r
	if c.ending != "" && r == EndLineClosed {
		c.reason = c.ending // the call was already ending; the caller hung up first
	}
	c.err = err
}

func (c *call) hangup() {
	c.lineGone()
	hctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = c.line.Hangup(hctx)
}

// lineGone closes the channel LineGone returns.
func (c *call) lineGone() { c.goneOnce.Do(func() { close(c.gone) }) }

func (c *call) prefill() {
	req := llm.Request{Messages: []llm.Message{{Role: "system", Content: c.cfg.SystemPrompt}},
		Tools: c.cfg.ToolSpecs, MaxTokens: 1}
	if c.cfg.Temperature != nil {
		req.Temperature = c.cfg.Temperature
	}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		ch, err := c.cfg.Model.Stream(c.ctx, req)
		if err != nil {
			return
		}
		for range ch {
		}
	}()
}

// ---- audio in ----

func (c *call) onInbound(pcm []int16) {
	if c.stream != nil {
		_ = c.stream.Write(pcm) // the line's own audio, before any resampling
	}
	c.frame = append(c.frame, c.in.push(pcm)...)
	n := 0
	for len(c.frame)-n >= vad.FrameSamples {
		c.onFrame(c.frame[n : n+vad.FrameSamples])
		n += vad.FrameSamples
		if c.finished {
			return
		}
	}
	c.frame = append(c.frame[:0], c.frame[n:]...)
}

// clockAt maps a stream offset to the clock, taking the newest frame as now.
func (c *call) clockAt(off time.Duration) time.Time {
	return c.clock.Now().Add(off - c.pos)
}

func (c *call) onFrame(f []int16) {
	prob, err := c.det.Prob(audio.ToFloat32(f))
	if err != nil {
		prob = 0
		if c.detErr == nil {
			c.detErr = err
		}
	}
	c.rec = append(c.rec, f...)
	ev := c.ep.Push(prob)
	if ev.Kind != vad.None {
		ev.At += c.epBase
		ev.SpeechEnd += c.epBase
	}
	c.pos += vad.FrameDuration
	c.trackVoice(prob)
	c.speaking.Store(c.ep.Speaking())
	if c.ep.Speaking() {
		c.lastSpeech.Store(c.clock.Now().UnixNano())
	}
	switch ev.Kind {
	case vad.SpeechStart:
		c.onSpeechStart(ev.At)
	case vad.TurnEnd:
		c.onTurnEnd(ev)
	}
	if u := c.utt; u != nil && !u.pausing {
		c.maybeCheck(u)
		c.maybeAskEndOfTurn(u)
	}
	c.trimRec()
}

// trackVoice follows voice frame by frame with the endpointer's thresholds,
// to time pauses for EndOfTurnCheck.
func (c *call) trackVoice(prob float32) {
	e := c.cfg.Endpointer
	neg := e.NegThreshold
	if neg == 0 {
		neg = e.Threshold - 0.15
	}
	switch p := float64(prob); {
	case p >= e.Threshold:
		c.inVoice = true
	case p < neg:
		c.inVoice = false
	}
	if c.inVoice {
		c.lastVoice = c.pos
	}
}

// maybeAskEndOfTurn asks EndOfTurnCheck about a caller's pause into quiet,
// once per pause.
func (c *call) maybeAskEndOfTurn(u *utterance) {
	hook := c.cfg.EndOfTurnCheck
	if hook == nil || u.mode != uttQuiet || u.bargedIn || c.agentActive() || c.ending != "" || c.streamFollows(u) {
		return
	}
	at := c.lastVoice
	if at <= u.start || u.checkedVoice == at || c.pos-at < c.cfg.EndOfTurnCheckPause {
		return
	}
	u.checkedVoice, u.checkPending = at, true
	pcm := c.audioBetween(u.start-preroll, c.pos)
	check := TurnCheck{Audio: pcm, LastAgentLine: c.lastHeard, Pause: c.pos - at, AskedAt: c.clock.Now()}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		tr, err := c.cfg.STT.Transcribe(c.ctx, pcm, c.cfg.Language)
		if err != nil {
			c.send(checkDone{utt: u, at: at, failed: true})
			return
		}
		check.Transcript = strings.TrimSpace(tr.Text)
		d := hook(c.ctx, check)
		c.send(checkDone{utt: u, at: at, text: check.Transcript, tr: tr, decision: d})
	}()
}

// onCheck acts on EndOfTurnCheck's answer, unless the caller spoke again.
func (c *call) onCheck(d checkDone) {
	u := d.utt
	if c.utt != u || c.ending != "" {
		return
	}
	if u.checkedVoice == d.at {
		u.checkPending = false
	}
	if c.lastVoice != d.at {
		return // the caller spoke again: the answer is stale
	}
	if u.pausing {
		// The silence rule fired while the check was out; it decides now.
		if !u.awaitCheck {
			return
		}
		u.awaitCheck = false
		if !d.failed && d.decision == TurnKeepListening {
			return // pausing goes on until EndOfTurnWait or new speech
		}
		u.pausing = false
		c.disarm(timerPause)
		c.endChecked(u, d)
		return
	}
	if d.failed {
		return // the silence rule ends the turn as usual
	}
	switch d.decision {
	case TurnEndNow:
		// The endpointer still counts this speech; start it afresh so the
		// caller's next words begin a new utterance.
		c.ep = vad.NewEndpointer(c.cfg.Endpointer)
		c.epBase = c.pos
		c.speaking.Store(false)
		u.end, u.endAt = c.pos, c.clock.Now()
		u.endedBy, u.voiceAt = TurnEndedByCheck, c.clockAt(d.at)
		c.endChecked(u, d)
	case TurnKeepListening:
		u.keep, u.keepAt = true, d.at
	}
}

// endChecked ends a caller turn the check settled, using the check's
// transcript when it has one.
func (c *call) endChecked(u *utterance, d checkDone) {
	if c.agentActive() || d.failed || d.text == "" {
		c.finishUtterance(u) // let the usual path decide
		return
	}
	c.utt = nil
	c.det.Reset()
	if c.stream != nil {
		// As in finishUtterance: this audio is answered here, whatever the
		// recognizer says about it later, and a turn begun early on it is
		// not the one that answers.
		c.st.batchUntil = max(c.st.batchUntil, u.end)
		c.withdrawEarly("silence")
	}
	ct := callerTurn(d.text, d.tr, c.since(u.startAt), c.since(u.endAt))
	c.stamp(&ct, u, c.clock.Now())
	if c.onOutboundTurn(u, ct, d.text, d.tr, nil) {
		return
	}
	if c.ignoredText(d.text, d.tr.Confidence) {
		ct.Ignored = true
		c.observe(ct)
		return
	}
	c.observe(ct)
	c.startTurn(pendingTurn{text: d.text, utt: u, reported: true})
}

func (c *call) trimRec() {
	keepFrom := c.pos - preroll
	if c.stream != nil {
		// The recognizer can report a turn the detector never heard; keep
		// enough audio for one.
		keepFrom = c.pos - streamTail
		if c.st.open {
			keepFrom = max(min(keepFrom, c.st.turnStart-preroll), c.pos-maxUtterance)
		}
	}
	if c.utt != nil {
		keepFrom = max(c.utt.start-preroll, c.pos-maxUtterance)
	}
	if keepFrom <= c.recStart {
		return
	}
	drop := min(int((keepFrom-c.recStart)*16000/time.Second), len(c.rec))
	c.rec = append(c.rec[:0], c.rec[drop:]...)
	c.recStart += time.Duration(drop) * time.Second / 16000
}

// audioBetween returns the kept 16 kHz audio between two stream offsets.
func (c *call) audioBetween(a, b time.Duration) []int16 {
	idx := func(off time.Duration) int {
		i := int((off - c.recStart) * 16000 / time.Second)
		return min(max(i, 0), len(c.rec))
	}
	return append([]int16(nil), c.rec[idx(a):idx(b)]...)
}

func (c *call) onSpeechStart(at time.Duration) {
	if u := c.utt; u != nil {
		if u.pausing { // the caller went on after a pause the hook, or the recognizer, called unfinished
			u.pausing = false
			u.awaitCheck = false
			u.streamWait = false
			c.disarm(timerPause)
		}
		return
	}
	c.dropIdleGen() // the caller spoke first: no idle line now
	u := &utterance{start: at, startAt: c.clockAt(at), lastCheck: at}
	// The recognizer must have been up since before the speech began to
	// have heard all of it.
	u.noStream = c.cfg.Streaming != nil && (!c.st.up || c.st.upAt > at)
	if c.agentActive() {
		u.mode = uttOver
	}
	c.utt = u
	if u.mode == uttQuiet && c.cfg.LongSpeechProbe != nil && c.cfg.LongSpeechAfter > 0 {
		c.arm(timerLongSpeech, c.cfg.LongSpeechAfter)
	}
	c.activity = true
	if !c.cfg.Idle.KeepCount {
		c.idleCount = 0
	}
}

func (c *call) onTurnEnd(ev vad.Event) {
	u := c.utt
	if u == nil {
		return
	}
	u.end, u.endAt = ev.At, c.clockAt(ev.At)
	u.endedBy, u.voiceAt = TurnEndedBySilence, c.clockAt(ev.SpeechEnd)
	if c.ending == "" && c.streamFollows(u) {
		// The recognizer is following this turn and has not called it over:
		// it decides, and the silence rule waits as the backstop.
		u.pausing, u.streamWait = true, true
		c.arm(timerPause, c.cfg.StreamBackstop-(ev.At-ev.SpeechEnd))
		u.pauseGen = c.timerGen[timerPause]
		return
	}
	if !u.bargedIn && u.mode == uttQuiet && !c.agentActive() && c.ending == "" {
		keep := u.keep && u.keepAt == c.lastVoice
		// A check still out for this pause gets until EndOfTurnWait to answer.
		inFlight := c.cfg.EndOfTurnCheck != nil && u.checkPending && u.checkedVoice == c.lastVoice
		if keep || inFlight || c.cfg.EndOfTurn != nil && !c.cfg.EndOfTurn(c.audioBetween(u.start-preroll, ev.At)) {
			u.awaitCheck = inFlight && !keep
			u.pausing = true
			c.arm(timerPause, c.cfg.EndOfTurnWait-(ev.At-ev.SpeechEnd))
			u.pauseGen = c.timerGen[timerPause]
			return
		}
	}
	c.finishUtterance(u)
}

func (c *call) finishUtterance(u *utterance) {
	c.utt = nil
	c.det.Reset() // the next caller turn starts with fresh detector state
	if u.pausing {
		u.pausing, u.streamWait, u.awaitCheck = false, false, false
		c.disarm(timerPause)
	}
	if c.stream != nil {
		// Whatever the recognizer says later about this audio was answered here.
		c.st.batchUntil = max(c.st.batchUntil, u.end)
		c.withdrawEarly("silence")
	}
	pcm := c.audioBetween(u.start-preroll, u.end)
	switch {
	case c.ending != "":
	case c.outboundActive():
		c.transcribe(u, pcm, true)
	case u.bargedIn, u.mode == uttQuiet && !c.agentActive():
		c.startTurn(pendingTurn{audio: pcm, utt: u})
	default:
		c.transcribe(u, pcm, true)
	}
}

// maybeCheck transcribes speech over the agent once it has lasted MinVoice,
// and again after each further MinVoice, until it qualifies as a barge-in.
func (c *call) maybeCheck(u *utterance) {
	b := c.cfg.BargeIn
	if u.mode != uttOver || u.bargedIn || u.checking || !c.canBargeIn() {
		return
	}
	if c.pos-u.start < b.MinVoice || c.pos-u.lastCheck < b.MinVoice && u.lastCheck != u.start {
		return
	}
	if c.bargeInMinWords() == 0 { // voice alone interrupts
		c.bargeIn(u, "")
		return
	}
	if c.streamFollows(u) && !c.partialsHeld() {
		return // the recognizer's partial words decide, as they arrive (streamBargeIn)
	}
	u.checking = true
	u.lastCheck = c.pos
	c.transcribe(u, c.audioBetween(u.start-preroll, c.pos), false)
}

func (c *call) transcribe(u *utterance, pcm []int16, final bool) {
	c.transcribeWith(u, pcm, final, nil)
}

// transcribeWith is transcribe for audio the streaming recognizer may
// already have given a final transcript for.
func (c *call) transcribeWith(u *utterance, pcm []int16, final bool, streamed *stt.Transcript) {
	if final {
		c.sttPending++
	}
	ctx := c.ctx
	if streamed != nil {
		ctx = stt.WithStreamed(ctx, *streamed)
	}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		tr, err := c.cfg.STT.Transcribe(ctx, pcm, c.cfg.Language)
		c.send(sttDone{utt: u, final: final, text: strings.TrimSpace(tr.Text), tr: tr, err: err, at: c.clock.Now()})
	}()
}

// ---- agent state ----

func (c *call) outstanding() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.marks)
}

func (c *call) inToolWait() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.toolWait
}

// agentActive: the agent is talking, about to, or working on an answer.
func (c *call) agentActive() bool { return c.job != nil || c.outstanding() > 0 || len(c.says) > 0 }

func (c *call) interruptibleNow() bool {
	// A Say line can't be cut from when it starts until its last mark is
	// heard (or its wait times out), audio still queued on the line included.
	if c.inToolWait() || len(c.says) > 0 || len(c.sayWait) > 0 {
		return false
	}
	if c.job != nil {
		return c.job.interruptible
	}
	return c.lastInterr
}

func (c *call) canBargeIn() bool {
	return c.ending == "" && !c.held && c.agentActive() && c.interruptibleNow()
}

func (c *call) bargeIn(u *utterance, text string) {
	if j := c.job; j != nil {
		j.cut = true
		j.cancel()
	}
	err := c.clearLine()
	cleared := c.clock.Now()
	if err == nil {
		c.drainPlayed() // reported before Clear returned: heard
	}
	dropped := c.dropMarks()
	u.bargedIn = true
	if b := c.cfg.BargeIn.Backoff; b > 0 {
		c.mu.Lock()
		c.backoffUntil = cleared.Add(b)
		c.mu.Unlock()
	}
	if c.cfg.BargeIn.ResumeAfter > 0 {
		c.resume = &resumeState{text: cutSentence(dropped)}
		c.arm(timerResume, c.cfg.BargeIn.ResumeAfter)
	}
	c.observe(BargedIn{At: c.since(u.startAt), Latency: cleared.Sub(u.startAt), Text: text})
}

// cutSentence is the first sentence of the agent's own words that a clear
// kept the caller from hearing.
func cutSentence(dropped []markInfo) string {
	var first *markInfo
	for i, d := range dropped {
		switch d.kind {
		case EntryReply, EntryFirst, EntryResume:
		default:
			continue
		}
		if first == nil || d.seq < first.seq {
			first = &dropped[i]
		}
	}
	if first == nil {
		return ""
	}
	return first.s.Text
}

// clearLine drops every chunk queued on the line that the caller hasn't
// heard yet.
func (c *call) clearLine() error {
	c.playMu.Lock()
	defer c.playMu.Unlock()
	err := c.line.Clear(c.ctx)
	c.mu.Lock()
	c.lineEnd = time.Time{}
	c.mu.Unlock()
	return err
}

func (c *call) drainPlayed() {
	for {
		select {
		case m := <-c.line.Played():
			c.onPlayed(m)
		default:
			return
		}
	}
}

// dropMarks forgets marks that will never be reported, records their
// sentences as not heard and returns them.
func (c *call) dropMarks() []markInfo {
	c.mu.Lock()
	dropped := c.marks
	c.marks = map[string]markInfo{}
	c.mu.Unlock()
	var out []markInfo
	for m, info := range dropped {
		c.observe(c.entry(info, false))
		out = append(out, info)
		c.dropReplyWatch(m)
		if info.kind == EntrySay {
			if j := c.sayWait[m]; j != nil {
				delete(c.sayWait, m)
				c.answerSay(j, ErrSayCut)
			} else {
				c.droppedSay[m] = true
			}
		}
	}
	return out
}

func (c *call) entry(info markInfo, heard bool) BotEntry {
	return BotEntry{Text: info.s.Text, Kind: info.kind, Tool: info.s.Tool, At: c.since(info.s.Sent),
		Duration: info.s.Audio, Heard: heard}
}

func (c *call) onPlayed(m string) {
	c.heard[m] = true
	c.mu.Lock()
	info, ok := c.marks[m]
	delete(c.marks, m)
	c.mu.Unlock()
	if ok {
		c.lastHeard = info.s.Text
		c.observe(c.entry(info, true))
	}
	c.replyMarkHeard(m)
	if j := c.sayWait[m]; j != nil {
		delete(c.sayWait, m)
		if j.sayPending--; j.sayPending == 0 {
			c.answerSay(j, j.sayErr)
		}
	}
}

// ---- agent out ----

func (c *call) newJob(kind EntryKind, isTurn, interruptible bool) *job {
	c.jobSeq++
	prefix := "l"
	if isTurn {
		prefix = "t"
	}
	j := &job{name: fmt.Sprintf("%s%d", prefix, c.jobSeq), seq: c.jobSeq, kind: kind, isTurn: isTurn,
		interruptible: interruptible, notes: map[string]turn.Sentence{}}
	j.ctx, j.cancel = context.WithCancel(c.ctx)
	if kind != EntryIdle {
		c.activity = true
	}
	return j
}

// waitBackoff blocks until the barge-in backoff has passed, or ctx ends.
func (c *call) waitBackoff(ctx context.Context) error {
	c.mu.Lock()
	until := c.backoffUntil
	c.mu.Unlock()
	wait := until.Sub(c.clock.Now())
	if wait <= 0 {
		return nil
	}
	ready := make(chan struct{})
	t := c.clock.AfterFunc(wait, func() { close(ready) })
	select {
	case <-ready:
		return nil
	case <-ctx.Done():
		t.Stop()
		return ctx.Err()
	}
}

// otherAudio is how long Say audio still has to play, for a turn's wait
// fillers.
func (c *call) otherAudio() time.Duration {
	c.mu.Lock()
	end := c.sayEnd
	c.mu.Unlock()
	if d := end.Sub(c.clock.Now()); d > 0 {
		return d
	}
	if c.saying.Load() > 0 {
		return 250 * time.Millisecond // still being made
	}
	return 0
}

func (c *call) lastCallerSpeech() time.Time {
	n := c.lastSpeech.Load()
	if n == 0 {
		return time.Time{}
	}
	return time.Unix(0, n).In(c.start.Location())
}

// player sends a job's 24 kHz audio to the line at the line's rate, one
// mark per sentence, and registers each mark just before it is queued.
func (c *call) player(j *job) func(ctx context.Context, pcm []int16, mark string) error {
	rs := newStreamResampler(tts.SampleRate, c.rate)
	var first time.Time // when the current sentence's first audio really went out
	return func(ctx context.Context, pcm []int16, mark string) error {
		if len(pcm) > 0 {
			if err := c.waitBackoff(ctx); err != nil {
				return err
			}
		}
		c.playMu.Lock()
		defer c.playMu.Unlock()
		if err := ctx.Err(); err != nil {
			return err
		}
		now := c.clock.Now()
		if len(pcm) > 0 && first.IsZero() {
			first = now
		}
		if len(pcm) > 0 {
			d := time.Duration(len(pcm)) * time.Second / tts.SampleRate
			c.mu.Lock()
			c.lineEnd = later(c.lineEnd, now).Add(d)
			j.playEnd = c.lineEnd
			if j.kind == EntrySay {
				c.sayEnd = later(c.sayEnd, now).Add(d)
			}
			c.mu.Unlock()
		}
		out := rs.push(pcm)
		if mark != "" {
			out = append(out, rs.flush()...)
			j.mu.Lock()
			s := j.notes[mark]
			delete(j.notes, mark)
			j.mu.Unlock()
			if first.After(s.Sent) {
				s.Sent = first // it waited out a backoff
			}
			first = time.Time{}
			kind := j.kind
			if j.isTurn {
				kind = s.Kind
				if j.opening && kind == EntryReply {
					kind = EntryFirst
				}
			}
			c.mu.Lock()
			c.markSeq++
			c.marks[mark] = markInfo{s: s, kind: kind, seq: c.markSeq}
			c.mu.Unlock()
		}
		if len(out) == 0 && mark == "" {
			return nil
		}
		err := c.line.Play(ctx, out, mark)
		if err != nil && mark != "" {
			c.mu.Lock()
			delete(c.marks, mark)
			c.mu.Unlock()
		}
		return err
	}
}

func later(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

// startLine plays a fixed line from the line cache, one mark per sentence.
func (c *call) startLine(text string, kind EntryKind, interruptible bool) *job {
	return c.startSentences(text, turn.SplitSentences(text), kind, interruptible, 0)
}

// startSentences plays sentences from the line cache, one mark per
// sentence; text is the line as a whole, for the history. A positive stall
// bounds how long the voice may go without giving audio for a sentence
// (before its first audio and between pieces, not counting the time the
// line takes to accept them): past it the sentence is given up, no later
// sentence is made, and the job is marked stalled.
func (c *call) startSentences(text string, sentences []string, kind EntryKind, interruptible bool, stall time.Duration) *job {
	return c.speak(c.cfg.Lines, text, sentences, kind, interruptible, stall)
}

// speak is startSentences through voice.
func (c *call) speak(voice tts.Voice, text string, sentences []string, kind EntryKind, interruptible bool, stall time.Duration) *job {
	j := c.newJob(kind, false, interruptible)
	j.text = text
	j.sentences = sentences
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		play := c.player(j)
		var sents []turn.Sentence
		for i, s := range sentences {
			if j.ctx.Err() != nil {
				break
			}
			sen := turn.Sentence{Text: s, Kind: turn.KindReply, Message: 0}
			w := c.newStallWatch(j.ctx, stall)
			ch, err := voice.Speak(w.ctx, s, c.cfg.VoiceLanguage)
			if err != nil {
				stalled := w.stop()
				sents = append(sents, sen)
				if stalled {
					j.stalled = true
					break
				}
				continue
			}
			var n int
			ok := true
			for open := true; open; {
				var chunk tts.Chunk
				select {
				case chunk, open = <-ch:
				case <-w.ctx.Done():
					// Cancelled or stalled: don't wait for a voice that may
					// never close its stream.
					open, ok = false, false
				}
				if !open || !ok || chunk.Err != nil || len(chunk.PCM) == 0 {
					ok = ok && chunk.Err == nil
					continue
				}
				if n == 0 {
					sen.Sent = c.clock.Now()
				}
				w.pause() // the time the line takes to accept audio isn't the voice's
				if play(j.ctx, chunk.PCM, "") != nil {
					ok = false
					continue
				}
				w.arm()
				n += len(chunk.PCM)
			}
			stalled := w.stop() && !ok
			sen.Audio = time.Duration(n) * time.Second / tts.SampleRate
			if n > 0 && ok && j.ctx.Err() == nil {
				sen.Mark = fmt.Sprintf("%s.%d", j.name, i+1)
				j.note(sen)
				if play(j.ctx, nil, sen.Mark) != nil {
					sen.Mark = ""
				}
			}
			sents = append(sents, sen)
			if stalled {
				j.stalled = true
				break
			}
		}
		c.send(jobDone{job: j, sents: sents})
	}()
	return j
}

// stallWatch cancels its context once it has stayed armed for its bound.
type stallWatch struct {
	c      *call
	ctx    context.Context
	cancel context.CancelFunc
	bound  time.Duration
	mu     sync.Mutex
	timer  turn.Timer
	fired  bool
}

// newStallWatch returns an armed watch over a child of ctx. A bound of zero
// or less never fires.
func (c *call) newStallWatch(ctx context.Context, bound time.Duration) *stallWatch {
	w := &stallWatch{c: c, bound: bound}
	w.ctx, w.cancel = context.WithCancel(ctx)
	w.arm()
	return w
}

// arm starts the bound afresh.
func (w *stallWatch) arm() {
	if w.bound <= 0 {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.timer != nil {
		w.timer.Stop()
	}
	w.timer = w.c.clock.AfterFunc(w.bound, func() {
		w.mu.Lock()
		w.fired = true
		w.mu.Unlock()
		w.cancel()
	})
}

// pause stops the bound until the next arm.
func (w *stallWatch) pause() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.timer != nil {
		w.timer.Stop()
		w.timer = nil
	}
}

// stop ends the watch, releases its context and reports whether it fired.
func (w *stallWatch) stop() bool {
	w.pause()
	w.cancel()
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.fired
}

func (c *call) startTurn(t pendingTurn) {
	if c.held {
		c.holdTurn(t)
		return
	}
	if c.job != nil { // a cancelled turn is still finishing; its history comes first
		c.next = &t
		return
	}
	if len(c.queued) > 0 {
		if t.text != "" {
			t.text = strings.Join(append(c.queued, t.text), " ")
		} else {
			for _, q := range c.queued {
				c.pendingHist = append(c.pendingHist, turn.Result{Messages: []llm.Message{{Role: "user", Content: q}}})
			}
		}
		c.queued = nil
	}
	c.commitHistory()
	if t.text != "" {
		c.resume = nil // the caller said something after the barge-in
	}
	j := c.newJob(EntryReply, true, true)
	j.utt = t.utt
	if t.streamed != nil {
		j.ctx = stt.WithStreamed(j.ctx, *t.streamed)
	}
	c.job = j
	in := c.turnInput(j)
	in.Utterance, in.Text = t.audio, t.text
	c.runTurn(j, c.turnDeps(j, t, in), in)
}

// startOpening has the model write the greeting (FirstMessageFromModel).
func (c *call) startOpening() {
	j := c.newJob(EntryFirst, true, c.cfg.FirstMessageInterruptible)
	j.opening = true
	c.job = j
	in := c.turnInput(j)
	in.Opening, in.Text = true, c.cfg.FirstMessagePrompt
	c.runTurn(j, c.turnDeps(j, pendingTurn{reported: true}, in), in)
}

func (c *call) turnInput(j *job) turn.Input {
	cfg := c.cfg
	return turn.Input{
		CanSplitFirstClause: cfg.CanSplitFirstClause,
		Lang:                cfg.Language, VoiceLang: cfg.VoiceLanguage,
		System: cfg.SystemPrompt, History: append([]llm.Message(nil), c.history...), Tools: cfg.ToolSpecs,
		EndOfTurn: c.clock.Now(), Temperature: cfg.Temperature, MaxTokens: cfg.MaxTokens,
		MaxToolRounds: cfg.MaxToolRounds, ToolTimeout: cfg.ToolTimeout, ToolLines: cfg.ToolLines,
		Filler: cfg.Filler, Fallback: cfg.Fallback, ID: j.name,
	}
}

func (c *call) runTurn(j *job, deps turn.Deps, in turn.Input) {
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		res, err := turn.Run(j.ctx, deps, in)
		j.over.Store(true)
		c.send(jobDone{job: j, res: &res, err: err})
	}()
}

func (c *call) turnDeps(j *job, t pendingTurn, in turn.Input) turn.Deps {
	cfg := c.cfg
	utt := t.utt
	ignored := false
	deps := turn.Deps{
		STT: cfg.STT, Model: cfg.Model, EarlyModel: cfg.EarlyModel, Voice: cfg.Voice, Lines: cfg.Lines, Tools: cfg.Tools,
		Play: c.player(j), Clock: c.clock, WaitFillers: c.picker, ToolProgress: cfg.ToolProgress,
		OnTranscribed: func(tr stt.Transcript) {
			if t.reported {
				return
			}
			start, end := c.since(in.EndOfTurn), c.since(in.EndOfTurn)
			if utt != nil {
				start, end = c.since(utt.startAt), c.since(utt.endAt)
			}
			ct := callerTurn(tr.Text, tr, start, end)
			c.stamp(&ct, utt, c.clock.Now())
			ct.Ignored = tr.Text == "" || ignored
			c.observe(ct)
		},
		FixedReply: cfg.FixedReply,
		OnSentence: j.note, OnSentenceTiming: cfg.OnSentenceTiming,
		OnToolCall: func(tc llm.ToolCall) {
			if j.ctx.Err() == nil {
				c.mu.Lock()
				c.toolWait = true
				c.mu.Unlock()
			}
			c.observe(ToolCall{At: c.since(c.clock.Now()), Call: tc})
		},
		OnToolResult: func(r turn.ToolResult) {
			c.observe(ToolResult{At: c.since(c.clock.Now()), Result: r})
		},
		Interjections: func(ctx context.Context) []string {
			req := &interjectReq{job: j, reply: make(chan []string, 1)}
			if !c.send(req) {
				return nil
			}
			select {
			case t := <-req.reply:
				return t
			case <-ctx.Done():
			case <-c.quit:
			}
			return nil
		},
		CallerSpeaking:   c.speaking.Load,
		LastCallerSpeech: c.lastCallerSpeech,
		LineDuration:     cfg.Lines.Duration,
		OtherAudio:       c.otherAudio,
	}
	if utt != nil && utt.probeHint != "" && cfg.FixedReply != nil {
		previous := utt.probeHint
		deps.FixedReply = func(tr stt.Transcript) string {
			if tr.Text == "" && tr.RecoveryHint == previous {
				return ""
			}
			return cfg.FixedReply(tr)
		}
	}
	// Words into quiet are checked against IgnoreTexts and MinConfidence:
	// a caller turn into silence, or what follows a barge-in (the agent has
	// stopped by then).
	if u := utt; t.text == "" && u != nil && (u.mode == uttQuiet || u.bargedIn) {
		deps.Ignore = func(tr stt.Transcript) bool {
			ignored = c.ignoredText(tr.Text, tr.Confidence)
			return ignored
		}
	}
	return deps
}

// commitHistory adds what the caller heard of finished turns to history.
func (c *call) commitHistory() {
	c.drainPlayed()
	heard := func(m string) bool { return c.heard[m] }
	for _, r := range c.pendingHist {
		c.history = append(c.history, r.HeardMessages(heard)...)
	}
	c.pendingHist = nil
}

// ---- events ----

func (c *call) onEvent(e any) {
	switch e := e.(type) {
	case speechProbeDone:
		if c.utt == e.utt && c.sttPending == 0 && !c.agentActive() && c.ending == "" && !c.held && !c.outboundActive() &&
			e.tr.Text == "" && e.tr.RecoveryHint != "" && c.cfg.FixedReply != nil {
			if text := c.cfg.FixedReply(e.tr); text != "" {
				c.dropIdleGen()
				c.job = c.startLine(text, EntryResume, true)
				e.utt.mode = uttOver
				e.utt.probeHint = e.tr.RecoveryHint
			}
		}
	case jobDone:
		c.onJobDone(e)
	case sttDone:
		c.onTranscript(e)
	case streamEv:
		c.onStream(e.e)
	case checkDone:
		c.onCheck(e)
	case *sayReq:
		c.startSay(e)
	case releaseReq:
		c.release()
	case *holdReq:
		e.done <- c.hold(e.on)
	case sayTimedOut:
		c.sayTimedOut(e.job)
	case idleGenDone:
		c.onIdleGen(e.g, e.text, e.err == nil, context.Canceled)
	case idleGenTimedOut:
		c.onIdleGen(e.g, "", false, errIdleTimeout)
	case *interjectReq:
		if e.job == c.job {
			c.ijReq = e
		} else {
			e.reply <- nil
		}
	case timerFired:
		if e.gen != c.timerGen[e.kind] {
			return // stopped or re-armed since
		}
		c.timers[e.kind] = nil
		c.onTimer(e.kind)
	}
}

func (c *call) onJobDone(d jobDone) {
	j := d.job
	if j.withdrawn {
		return // an early turn the caller's next words cancelled: nothing of it is kept
	}
	if et := c.early; et != nil && et.job == j {
		// The early turn ended by itself before it was confirmed: it did
		// nothing, and the final end of turn starts afresh.
		c.early = nil
		j.withdrawn = true
		c.observe(EarlyTurn{At: c.since(et.at), Text: et.text, Reason: "failed"})
		return
	}
	if c.job == j {
		c.job = nil
		c.lastInterr = j.interruptible
		c.mu.Lock()
		c.toolWait = false
		c.mu.Unlock()
		if c.ijReq != nil {
			c.ijReq.reply <- nil
			c.ijReq = nil
		}
		c.queued = append(c.queued, c.interject...)
		c.interject = nil
	}
	switch {
	case j.isTurn:
		r := *d.res
		// A cut turn's transcript is what the caller said before the barge-in
		// that cut it, so it is no sign that a caller turn followed: a cut
		// turn leaves the pending resume alone.
		if r.Transcript != "" && !r.Ignored && !j.cut {
			c.resume = nil // a caller turn followed the barge-in
		}
		c.pendingHist = append(c.pendingHist, r)
		c.watchReply(j, r)
		tt := TurnTimings{At: c.since(c.clock.Now()), Timing: r.Timing, Fallback: r.Fallback, Cancelled: r.Cancelled}
		if d.err != nil && !r.Cancelled {
			tt.Err = d.err
		}
		c.observe(tt)
	case j.kind == EntryFirst, j.kind == EntryResume, j.kind == EntrySay:
		content := strings.Join(texts(d.sents), " ")
		if content != "" {
			c.pendingHist = append(c.pendingHist, turn.Result{Cancelled: j.cut || len(d.sents) < len(j.sentences),
				Messages: []llm.Message{{Role: "assistant", Content: j.text}}, Sentences: d.sents})
		}
		if j.kind == EntrySay && (j.say != nil || j.resay != nil || slices.Contains(c.says, j)) {
			c.sayFinished(j, d.sents)
			if r := j.resay; r != nil {
				j.resay = nil
				c.resay(*r)
			}
		}
	case j == c.closing:
		c.arm(timerClosing, j.audio+2*time.Second) // in case the line never reports the marks
	}
	if c.next != nil && c.job == nil && c.ending == "" {
		n := *c.next
		c.next = nil
		c.startTurn(n)
	}
}

func texts(ss []turn.Sentence) []string {
	var out []string
	for _, s := range ss {
		out = append(out, s.Text)
	}
	return out
}

func (c *call) onTranscript(d sttDone) {
	u := d.utt
	if !d.final {
		u.checking = false
		if d.err == nil && !u.bargedIn && c.utt == u && c.qualifies(d.text) && c.canBargeIn() {
			c.bargeIn(u, d.text)
		}
		return
	}
	c.sttPending--
	ct := callerTurn(d.text, d.tr, c.since(u.startAt), c.since(u.endAt))
	c.stamp(&ct, u, d.at)
	// A recovery hint's fixed reply belongs to the normal loop: while the
	// outbound controller owns call-start it would speak over the wait and
	// leave it with nothing said, so the controller decides instead.
	if d.err == nil && d.text == "" && d.tr.RecoveryHint != "" && c.ending == "" && !c.held && !c.outboundActive() &&
		(!c.agentActive() || c.interruptibleNow()) && c.cfg.FixedReply != nil &&
		slices.Contains(c.cfg.BargeIn.FixedReplyHints, d.tr.RecoveryHint) {
		if text := c.cfg.FixedReply(d.tr); text != "" {
			ct.Ignored = true
			c.observe(ct)
			if c.agentActive() {
				c.bargeIn(u, "")
			}
			c.resume = nil
			c.dropIdleGen()
			c.job = c.startLine(text, EntryResume, true)
			return
		}
	}
	if c.onOutboundTurn(u, ct, d.text, d.tr, d.err) {
		return
	}
	switch {
	case c.ending != "", d.err != nil, !c.meaningful(d.text):
		ct.Ignored = true
	case !c.agentActive() && c.ijReq == nil && c.ignoredText(d.text, d.tr.Confidence):
		ct.Ignored = true
	case c.held && c.ignoredText(d.text, d.tr.Confidence):
		ct.Ignored = true
	case c.held:
		c.queued = append(c.queued, d.text) // answered after Resume
	case c.inToolWait() || c.ijReq != nil:
		ct.DuringTool = true
		c.interject = append(c.interject, d.text)
	case c.agentActive() && c.interruptibleNow():
		if !c.qualifies(d.text) {
			ct.Ignored = true
			break
		}
		c.observe(ct)
		c.bargeIn(u, d.text)
		c.startTurn(pendingTurn{text: d.text, utt: u, reported: true})
		return
	case c.agentActive():
		c.queued = append(c.queued, d.text) // answered once the agent finishes
	default:
		c.observe(ct)
		c.startTurn(pendingTurn{text: d.text, utt: u, reported: true})
		return
	}
	c.observe(ct)
}

func (c *call) onTimer(k timerKind) {
	switch k {
	case timerLongSpeech:
		u := c.utt
		if u != nil && u.mode == uttQuiet && !c.agentActive() && c.ending == "" && !c.held && c.cfg.LongSpeechProbe != nil {
			pcm := c.audioBetween(u.start-preroll, c.pos)
			c.wg.Add(1)
			go func() {
				defer c.wg.Done()
				c.send(speechProbeDone{u, c.cfg.LongSpeechProbe(c.ctx, pcm)})
			}()
		}
	case timerIdle:
		if c.quiet && !c.held && c.idleCount < c.cfg.Idle.Max {
			c.startIdle()
		}
	case timerSilence:
		if c.quiet {
			c.end(EndSilenceTimeout, c.cfg.SilenceMessage)
		}
	case timerMax:
		c.end(EndMaxDuration, c.cfg.MaxDurationMessage)
	case timerPause:
		if u := c.utt; u != nil && u.pausing {
			c.finishUtterance(u)
		}
	case timerClosing:
		c.hangup()
		c.finish(c.ending, nil)
	case timerResume:
		if c.resume != nil {
			c.resume.due = true
		}
	case timerOutbound:
		c.onOutboundTimer()
	}
}

// end starts closing the call: cut whatever the agent is doing, say msg,
// then hang up.
func (c *call) end(reason EndReason, msg string) {
	if c.ending != "" {
		return
	}
	c.ending = reason
	c.withdrawEarly("ended")
	c.dropIdleGen()
	c.disarm(timerIdle)
	c.disarm(timerSilence)
	c.disarm(timerResume)
	c.disarm(timerOutbound)
	c.resume = nil
	if c.agentActive() {
		if j := c.job; j != nil {
			j.cut = true
			j.cancel()
		}
		for _, j := range c.says {
			j.cut = true
			j.cancel()
		}
		_ = c.clearLine()
		c.drainPlayed()
		c.dropMarks()
	}
	c.next = nil
	if msg == "" {
		c.hangup()
		c.finish(reason, nil)
		return
	}
	c.closing = c.startLine(msg, EntryClosing, false)
	c.job = c.closing
}

// after runs once the loop has handled an event: it answers a turn waiting
// on the caller, starts queued turns, keeps the idle and silence timers, and
// hangs up once a closing line has played.
func (c *call) after() {
	if prefix := c.firstPrefix; prefix != nil && c.job == nil && c.outstanding() == 0 {
		c.firstPrefix = nil
		heard := !prefix.cut && c.ending == "" && !c.held
		for i := range prefix.sentences {
			heard = heard && c.heard[fmt.Sprintf("%s.%d", prefix.name, i+1)]
		}
		if heard {
			if suffix := c.cfg.FirstMessageSuffix(); suffix != "" {
				c.job = c.startLine(suffix, EntryFirst, c.cfg.FirstMessageInterruptible)
			}
		}
	}
	if c.ijReq != nil && c.utt == nil && c.sttPending == 0 {
		c.ijReq.reply <- c.interject
		c.interject = nil
		c.ijReq = nil
		c.mu.Lock()
		c.toolWait = false
		c.mu.Unlock()
	}
	idleAgent := c.job == nil && c.outstanding() == 0 && len(c.says) == 0 && c.idleGen == nil
	c.afterOutbound(&idleAgent)
	if c.ending == "" && !c.held && idleAgent && len(c.queued) > 0 && c.utt == nil && c.sttPending == 0 && c.next == nil {
		q := strings.Join(c.queued, " ")
		c.queued = nil
		c.startTurn(pendingTurn{text: q, reported: true})
		idleAgent = false
	}
	if r := c.resume; r != nil && r.due && c.ending == "" && !c.held && idleAgent && c.utt == nil && c.sttPending == 0 && c.next == nil {
		c.resume = nil
		text := c.cfg.BargeIn.ResumeLine
		if text == "" {
			text = r.text
		}
		if text != "" {
			c.job = c.startLine(text, EntryResume, true)
			idleAgent = false
		}
	}
	if c.ending != "" && c.closing != nil && c.job == nil && c.outstanding() == 0 {
		c.hangup()
		c.finish(c.ending, nil)
		return
	}
	q := c.ending == "" && !c.held && !c.outboundSuppressIdle() && idleAgent && c.utt == nil && !c.ep.Speaking() && c.sttPending == 0 &&
		c.next == nil && len(c.queued) == 0
	if q == c.quiet {
		return
	}
	c.quiet = q
	if !q {
		c.disarm(timerIdle)
		c.disarm(timerSilence)
		return
	}
	now := c.clock.Now()
	if c.activity || c.silenceBase.IsZero() {
		c.silenceBase = now
		c.activity = false
		c.idleSaid = nil
	}
	if c.cfg.Idle.Max > c.idleCount {
		c.arm(timerIdle, c.cfg.Idle.After)
	}
	if c.cfg.SilenceTimeout > 0 {
		c.arm(timerSilence, c.silenceBase.Add(c.cfg.SilenceTimeout).Sub(now))
	}
}

// ---- words ----

func words(s string) []string {
	return strings.Fields(strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'' || r == '’' {
			return unicode.ToLower(r)
		}
		return ' '
	}, s))
}

// ackOnly reports whether every word belongs to a backchannel phrase.
func (c *call) ackOnly(ws []string) bool {
	if len(ws) == 0 {
		return false
	}
	var phrases [][]string
	for _, p := range c.cfg.BargeIn.AckPhrases {
		if w := words(p); len(w) > 0 {
			phrases = append(phrases, w)
		}
	}
	for i := 0; i < len(ws); {
		best := 0
		for _, p := range phrases {
			if len(p) > best && len(p) <= len(ws)-i && equalWords(ws[i:i+len(p)], p) {
				best = len(p)
			}
		}
		if best == 0 {
			return false
		}
		i += best
	}
	return true
}

func equalWords(a, b []string) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// meaningful: words that are more than a backchannel.
func (c *call) meaningful(text string) bool {
	ws := words(text)
	return len(ws) > 0 && !c.ackOnly(ws)
}

// qualifies: an interruption phrase, or enough words that are neither all
// backchannels nor an echo of the agent, to cut the agent off.
func (c *call) qualifies(text string) bool {
	ws := words(text)
	if len(ws) == 0 {
		return false
	}
	if c.hasInterruptPhrase(ws) {
		return true
	}
	return len(ws) >= c.bargeInMinWords() && !c.ackOnly(ws) && !c.echo(ws)
}

func (c *call) bargeInMinWords() int {
	minimum := c.cfg.BargeIn.MinWords
	if c.cfg.BargeIn.RequireWords != nil && c.cfg.BargeIn.RequireWords() {
		return max(1, minimum)
	}
	return minimum
}

func (c *call) hasInterruptPhrase(ws []string) bool {
	for _, p := range c.cfg.BargeIn.InterruptPhrases {
		pw := words(p)
		if len(pw) == 0 {
			continue
		}
		for i := 0; i+len(pw) <= len(ws); i++ {
			if equalWords(ws[i:i+len(pw)], pw) {
				return true
			}
		}
	}
	return false
}

// echo reports whether more than EchoThreshold of the words appear in the
// sentence the agent is saying (the oldest not yet heard) or last said.
func (c *call) echo(ws []string) bool {
	th := c.cfg.BargeIn.EchoThreshold
	if th <= 0 || len(ws) == 0 {
		return false
	}
	agent := map[string]bool{}
	for _, w := range words(c.lastHeard) {
		agent[w] = true
	}
	c.mu.Lock()
	var cur *markInfo
	for _, info := range c.marks {
		if cur == nil || info.seq < cur.seq {
			i := info
			cur = &i
		}
	}
	c.mu.Unlock()
	if cur != nil {
		for _, w := range words(cur.s.Text) {
			agent[w] = true
		}
	}
	n := 0
	for _, w := range ws {
		if agent[w] {
			n++
		}
	}
	return float64(n)/float64(len(ws)) > th
}

// ignoredText reports whether words said into quiet get no reply:
// IgnoreTexts, or a confidence under MinConfidence.
func (c *call) ignoredText(text string, conf *float64) bool {
	if conf != nil && c.cfg.MinConfidence > 0 && *conf < c.cfg.MinConfidence {
		return true
	}
	norm := strings.Join(words(text), " ")
	for _, t := range c.cfg.IgnoreTexts {
		if strings.Join(words(t), " ") == norm {
			return true
		}
	}
	return false
}

// ---- replies heard ----

// replyWatch is a finished turn's reply waiting for its marks.
type replyWatch struct {
	ev      ReplyHeard
	marks   []string
	pending int
}

// watchReply reports ReplyHeard once every sentence of a finished turn's
// reply has been heard, at once if it already has.
func (c *call) watchReply(j *job, r turn.Result) {
	if r.Cancelled {
		return
	}
	w := &replyWatch{ev: ReplyHeard{First: j.opening}}
	var texts []string
	for _, s := range r.Sentences {
		if s.Kind != turn.KindReply || s.Message < 0 {
			continue
		}
		if s.Mark == "" {
			return // not sent in full
		}
		texts = append(texts, s.Text)
		w.marks = append(w.marks, s.Mark)
	}
	if len(w.marks) == 0 {
		return
	}
	c.mu.Lock()
	for _, m := range w.marks {
		if c.heard[m] {
			continue
		}
		if _, queued := c.marks[m]; !queued {
			c.mu.Unlock()
			return // dropped by a clear
		}
		w.pending++
	}
	c.mu.Unlock()
	w.ev.Text, w.ev.Sentences = strings.Join(texts, " "), len(texts)
	if w.pending == 0 {
		w.ev.At = c.since(c.clock.Now())
		c.observe(w.ev)
		return
	}
	for _, m := range w.marks {
		if !c.heard[m] {
			c.replyWait[m] = w
		}
	}
}

// replyMarkHeard counts a heard mark toward its reply.
func (c *call) replyMarkHeard(m string) {
	w := c.replyWait[m]
	if w == nil {
		return
	}
	delete(c.replyWait, m)
	if w.pending--; w.pending == 0 {
		w.ev.At = c.since(c.clock.Now())
		c.observe(w.ev)
	}
}

// dropReplyWatch gives up on the reply a dropped mark belongs to.
func (c *call) dropReplyWatch(m string) {
	w := c.replyWait[m]
	if w == nil {
		return
	}
	for _, x := range w.marks {
		delete(c.replyWait, x)
	}
}
