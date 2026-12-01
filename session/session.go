// Package session runs one phone or app call: it listens to the caller,
// decides when they've finished, runs a turn, plays the answer, lets the
// caller cut in, and keeps the call's timers (idle lines, silence and
// length limits). Transports implement Line; the session drives it.
package session

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

// preroll is audio kept from before the detector's speech start, so the
// first syllable isn't lost.
const preroll = 300 * time.Millisecond

// maxUtterance caps how much of one utterance is kept.
const maxUtterance = 120 * time.Second

// Session runs calls with one Config. It holds no per-call state, so one
// Session can run many calls at once.
type Session struct {
	cfg Config
}

// New checks cfg, fills in defaults and returns a Session.
func New(cfg Config) (*Session, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	cfg.defaults()
	return &Session{cfg: cfg}, nil
}

// Config returns the session's config with defaults filled in.
func (s *Session) Config() Config { return s.cfg }

// Run runs one call on line until it ends, and says why. The error is set
// only when the session could not go on (EndError). Run hangs up the line
// when the session ends the call; every goroutine it started has finished
// when it returns, including tool calls still running when the line closed.
func (s *Session) Run(ctx context.Context, line Line) (EndReason, error) {
	cfg := &s.cfg
	rate := line.SampleRate()
	if rate <= 0 {
		return EndError, fmt.Errorf("session: line sample rate %d", rate)
	}
	det, err := cfg.Detector()
	if err != nil {
		return EndError, fmt.Errorf("session: detector: %w", err)
	}
	c := &call{
		cfg: cfg, line: line, rate: rate, clock: cfg.Clock, det: det,
		ep:     vad.NewEndpointer(cfg.Endpointer),
		in:     newStreamResampler(rate, 16000),
		ev:     make(chan any, 256),
		quit:   make(chan struct{}),
		marks:  map[string]markInfo{},
		heard:  map[string]bool{},
		picker: fillers.NewPicker(cfg.WaitFillers, cfg.Rand),
	}
	c.ctx, c.cancel = context.WithCancel(context.WithoutCancel(ctx))
	return c.run(ctx)
}

type markInfo struct {
	s    turn.Sentence
	kind EntryKind
}

type job struct {
	name          string
	kind          EntryKind
	isTurn        bool
	interruptible bool
	ctx           context.Context
	cancel        context.CancelFunc
	utt           *utterance
	cut           bool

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
	start, end     time.Duration // stream offsets
	startAt, endAt time.Time
	mode           uttMode
	bargedIn       bool
	checking       bool
	lastCheck      time.Duration
	pausing        bool // the end-of-turn hook said the caller isn't done
	pauseGen       int
}

type pendingTurn struct {
	audio    []int16
	text     string
	utt      *utterance
	reported bool // the caller's words were already reported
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
	err   error
}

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
)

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

	mu       sync.Mutex // guards marks and toolWait, shared with job goroutines
	marks    map[string]markInfo
	toolWait bool
	speaking atomic.Bool

	// Everything below belongs to the loop goroutine.
	det      vad.Detector
	detErr   error
	ep       *vad.Endpointer
	in       *streamResampler
	frame    []int16
	pos      time.Duration
	rec      []int16
	recStart time.Duration

	utt        *utterance
	sttPending int
	job        *job
	lastInterr bool
	jobSeq     int
	next       *pendingTurn
	queued     []string
	interject  []string
	ijReq      *interjectReq

	history     []llm.Message
	pendingHist []turn.Result
	heard       map[string]bool

	quiet       bool
	activity    bool
	silenceBase time.Time
	idleCount   int
	timerGen    [5]int
	timers      [5]turn.Timer

	ending   EndReason
	closing  *job
	finished bool
	reason   EndReason
	err      error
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
	if c.cfg.MaxDuration > 0 {
		c.arm(timerMax, c.cfg.MaxDuration)
	}
	if c.cfg.Prefill {
		c.prefill()
	}
	if c.cfg.FirstMessage != "" {
		c.job = c.startLine(c.cfg.FirstMessage, EntryFirst, c.cfg.FirstMessageInterruptible)
	}
	inbound, played, done := c.line.Inbound(), c.line.Played(), c.line.Done()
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
	c.cancel()
	close(c.quit)
	c.wg.Wait()
	c.drainPlayed()
	c.dropMarks()
	c.det.Close()
	c.observe(CallEnded{At: c.since(c.clock.Now()), Reason: c.reason, Err: c.err})
	return c.reason, c.err
}

func (c *call) finish(r EndReason, err error) {
	if c.finished {
		return
	}
	c.finished = true
	c.reason = r
	if c.ending != "" && r == EndLineClosed {
		c.reason = c.ending // the call was already ending; the caller hung up first
	}
	c.err = err
}

func (c *call) hangup() {
	hctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = c.line.Hangup(hctx)
}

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
	c.pos += vad.FrameDuration
	c.speaking.Store(c.ep.Speaking())
	switch ev.Kind {
	case vad.SpeechStart:
		c.onSpeechStart(ev.At)
	case vad.TurnEnd:
		c.onTurnEnd(ev)
	}
	if u := c.utt; u != nil && !u.pausing {
		c.maybeCheck(u)
	}
	c.trimRec()
}

func (c *call) trimRec() {
	keepFrom := c.pos - preroll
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
		if u.pausing { // the caller went on after a pause the hook called unfinished
			u.pausing = false
			c.disarm(timerPause)
		}
		return
	}
	u := &utterance{start: at, startAt: c.clockAt(at), lastCheck: at}
	if c.agentActive() {
		u.mode = uttOver
	}
	c.utt = u
	c.activity = true
	c.idleCount = 0
}

func (c *call) onTurnEnd(ev vad.Event) {
	u := c.utt
	if u == nil {
		return
	}
	u.end, u.endAt = ev.At, c.clockAt(ev.At)
	if c.cfg.EndOfTurn != nil && !u.bargedIn && u.mode == uttQuiet && !c.agentActive() && c.ending == "" {
		if !c.cfg.EndOfTurn(c.audioBetween(u.start-preroll, ev.At)) {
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
	pcm := c.audioBetween(u.start-preroll, u.end)
	switch {
	case c.ending != "":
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
	u.checking = true
	u.lastCheck = c.pos
	c.transcribe(u, c.audioBetween(u.start-preroll, c.pos), false)
}

func (c *call) transcribe(u *utterance, pcm []int16, final bool) {
	if final {
		c.sttPending++
	}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		tr, err := c.cfg.STT.Transcribe(c.ctx, pcm, c.cfg.Language)
		c.send(sttDone{utt: u, final: final, text: strings.TrimSpace(tr.Text), err: err})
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
func (c *call) agentActive() bool { return c.job != nil || c.outstanding() > 0 }

func (c *call) interruptibleNow() bool {
	if c.inToolWait() {
		return false
	}
	if c.job != nil {
		return c.job.interruptible
	}
	return c.lastInterr
}

func (c *call) canBargeIn() bool {
	return c.ending == "" && c.agentActive() && c.interruptibleNow()
}

func (c *call) bargeIn(u *utterance, text string) {
	if j := c.job; j != nil {
		j.cut = true
		j.cancel()
	}
	c.playMu.Lock()
	err := c.line.Clear(c.ctx)
	c.playMu.Unlock()
	cleared := c.clock.Now()
	if err == nil {
		c.drainPlayed() // reported before Clear returned: heard
	}
	c.dropMarks()
	u.bargedIn = true
	c.observe(BargedIn{At: c.since(u.startAt), Latency: cleared.Sub(u.startAt), Text: text})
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

// dropMarks forgets marks that will never be reported and records their
// sentences as not heard.
func (c *call) dropMarks() {
	c.mu.Lock()
	dropped := c.marks
	c.marks = map[string]markInfo{}
	c.mu.Unlock()
	for _, info := range dropped {
		c.observe(c.entry(info, false))
	}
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
		c.observe(c.entry(info, true))
	}
}

// ---- agent out ----

func (c *call) newJob(kind EntryKind, isTurn, interruptible bool) *job {
	c.jobSeq++
	prefix := "l"
	if isTurn {
		prefix = "t"
	}
	j := &job{name: fmt.Sprintf("%s%d", prefix, c.jobSeq), kind: kind, isTurn: isTurn,
		interruptible: interruptible, notes: map[string]turn.Sentence{}}
	j.ctx, j.cancel = context.WithCancel(c.ctx)
	if kind != EntryIdle {
		c.activity = true
	}
	return j
}

// player sends a job's 24 kHz audio to the line at the line's rate, one
// mark per sentence, and registers each mark just before it is queued.
func (c *call) player(j *job) func(ctx context.Context, pcm []int16, mark string) error {
	rs := newStreamResampler(tts.SampleRate, c.rate)
	return func(ctx context.Context, pcm []int16, mark string) error {
		c.playMu.Lock()
		defer c.playMu.Unlock()
		if err := ctx.Err(); err != nil {
			return err
		}
		out := rs.push(pcm)
		if mark != "" {
			out = append(out, rs.flush()...)
			j.mu.Lock()
			s := j.notes[mark]
			delete(j.notes, mark)
			j.mu.Unlock()
			kind := j.kind
			if j.isTurn {
				kind = s.Kind
			}
			c.mu.Lock()
			c.marks[mark] = markInfo{s: s, kind: kind}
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

// startLine plays a fixed line from the line cache, one mark per sentence.
func (c *call) startLine(text string, kind EntryKind, interruptible bool) *job {
	j := c.newJob(kind, false, interruptible)
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		play := c.player(j)
		var sents []turn.Sentence
		for i, s := range turn.SplitSentences(text) {
			if j.ctx.Err() != nil {
				break
			}
			sen := turn.Sentence{Text: s, Kind: turn.KindReply, Message: 0}
			ch, err := c.cfg.Lines.Speak(j.ctx, s, c.cfg.VoiceLanguage)
			if err != nil {
				sents = append(sents, sen)
				continue
			}
			var n int
			ok := true
			for chunk := range ch {
				if !ok || chunk.Err != nil || len(chunk.PCM) == 0 {
					ok = ok && chunk.Err == nil
					continue
				}
				if n == 0 {
					sen.Sent = c.clock.Now()
				}
				if play(j.ctx, chunk.PCM, "") != nil {
					ok = false
					continue
				}
				n += len(chunk.PCM)
			}
			sen.Audio = time.Duration(n) * time.Second / tts.SampleRate
			if n > 0 && ok && j.ctx.Err() == nil {
				sen.Mark = fmt.Sprintf("%s.%d", j.name, i+1)
				j.note(sen)
				if play(j.ctx, nil, sen.Mark) != nil {
					sen.Mark = ""
				}
			}
			sents = append(sents, sen)
		}
		c.send(jobDone{job: j, sents: sents})
	}()
	return j
}

func (c *call) startTurn(t pendingTurn) {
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
	j := c.newJob(EntryReply, true, true)
	j.utt = t.utt
	c.job = j
	cfg := c.cfg
	in := turn.Input{
		Utterance: t.audio, Text: t.text, Lang: cfg.Language, VoiceLang: cfg.VoiceLanguage,
		System: cfg.SystemPrompt, History: append([]llm.Message(nil), c.history...), Tools: cfg.ToolSpecs,
		EndOfTurn: c.clock.Now(), Temperature: cfg.Temperature, MaxTokens: cfg.MaxTokens,
		MaxToolRounds: cfg.MaxToolRounds, ToolTimeout: cfg.ToolTimeout, ToolLines: cfg.ToolLines,
		Filler: cfg.Filler, Fallback: cfg.Fallback, ID: j.name,
	}
	utt := t.utt
	deps := turn.Deps{
		STT: cfg.STT, Model: cfg.Model, Voice: cfg.Voice, Lines: cfg.Lines, Tools: cfg.Tools,
		Play: c.player(j), Clock: c.clock, WaitFillers: c.picker,
		OnTranscript: func(text string) {
			if t.reported {
				return
			}
			ct := CallerTurn{Text: text, Ignored: text == ""}
			if utt != nil {
				ct.Start, ct.End = c.since(utt.startAt), c.since(utt.endAt)
			} else {
				ct.Start, ct.End = c.since(in.EndOfTurn), c.since(in.EndOfTurn)
			}
			c.observe(ct)
		},
		OnSentence: j.note,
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
		CallerSpeaking: c.speaking.Load,
	}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		res, err := turn.Run(j.ctx, deps, in)
		c.send(jobDone{job: j, res: &res, err: err})
	}()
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
	case jobDone:
		c.onJobDone(e)
	case sttDone:
		c.onTranscript(e)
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
		c.pendingHist = append(c.pendingHist, r)
		tt := TurnTimings{At: c.since(c.clock.Now()), Timing: r.Timing, Fallback: r.Fallback, Cancelled: r.Cancelled}
		if d.err != nil && !r.Cancelled {
			tt.Err = d.err
		}
		c.observe(tt)
	case j.kind == EntryFirst:
		content := strings.Join(texts(d.sents), " ")
		if content != "" {
			c.pendingHist = append(c.pendingHist, turn.Result{Cancelled: j.cut || len(d.sents) < len(turn.SplitSentences(c.cfg.FirstMessage)),
				Messages: []llm.Message{{Role: "assistant", Content: c.cfg.FirstMessage}}, Sentences: d.sents})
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
	ct := CallerTurn{Text: d.text, Start: c.since(u.startAt), End: c.since(u.endAt)}
	switch {
	case c.ending != "", d.err != nil, !c.meaningful(d.text):
		ct.Ignored = true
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
	case timerIdle:
		if c.quiet && c.idleCount < c.cfg.Idle.Max {
			c.idleCount++
			lines := c.cfg.Idle.Lines
			c.job = c.startLine(lines[(c.idleCount-1)%len(lines)], EntryIdle, true)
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
	}
}

// end starts closing the call: cut whatever the agent is doing, say msg,
// then hang up.
func (c *call) end(reason EndReason, msg string) {
	if c.ending != "" {
		return
	}
	c.ending = reason
	c.disarm(timerIdle)
	c.disarm(timerSilence)
	if c.agentActive() {
		if j := c.job; j != nil {
			j.cut = true
			j.cancel()
		}
		c.playMu.Lock()
		_ = c.line.Clear(c.ctx)
		c.playMu.Unlock()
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
	if c.ijReq != nil && c.utt == nil && c.sttPending == 0 {
		c.ijReq.reply <- c.interject
		c.interject = nil
		c.ijReq = nil
		c.mu.Lock()
		c.toolWait = false
		c.mu.Unlock()
	}
	idleAgent := c.job == nil && c.outstanding() == 0
	if c.ending == "" && idleAgent && len(c.queued) > 0 && c.utt == nil && c.sttPending == 0 && c.next == nil {
		q := strings.Join(c.queued, " ")
		c.queued = nil
		c.startTurn(pendingTurn{text: q, reported: true})
		idleAgent = false
	}
	if c.ending != "" && c.closing != nil && c.job == nil && c.outstanding() == 0 {
		c.hangup()
		c.finish(c.ending, nil)
		return
	}
	q := c.ending == "" && idleAgent && c.utt == nil && !c.ep.Speaking() && c.sttPending == 0 &&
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

// qualifies: enough words, not all backchannels, to cut the agent off.
func (c *call) qualifies(text string) bool {
	ws := words(text)
	return len(ws) >= c.cfg.BargeIn.MinWords && !c.ackOnly(ws)
}
