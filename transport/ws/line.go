package ws

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"
	"time"

	"github.com/teslashibe/voice-go/session"
)

// SampleRate is the rate of all audio in both directions.
const SampleRate = 16000

// FrameSamples is one 20 ms inbound frame; FrameBytes is the same on the
// wire.
const (
	FrameSamples = SampleRate / 50
	FrameBytes   = FrameSamples * 2
)

// Defaults for Options.
const (
	DefaultAhead        = 300 * time.Millisecond
	DefaultPiece        = 100 * time.Millisecond
	DefaultQueueFrames  = 500
	DefaultPingEvery    = 25 * time.Second
	DefaultReadTimeout  = 75 * time.Second
	DefaultWriteTimeout = 5 * time.Second
	DefaultDoneGrace    = 10 * time.Second
	DefaultReadLimit    = 64 << 10
)

// controlBuffer is how many control messages wait to be read before the
// oldest is dropped.
const controlBuffer = 64

// ErrClosed is returned by a Line that has hung up or lost its connection.
var ErrClosed = errors.New("ws: line closed")

// Options tune a Line. The zero value uses every default.
type Options struct {
	// Ahead is how far reply audio is sent ahead of the phone's playback:
	// a piece goes only once the phone has at most Ahead left to play.
	// After Clear the phone holds at most Ahead plus one piece.
	Ahead time.Duration
	// Piece is the most audio in one binary message to the phone.
	Piece time.Duration
	// QueueFrames is how many 20 ms inbound frames wait to be read before
	// the oldest is dropped.
	QueueFrames int
	// PingEvery is how often the line pings, when its Conn is a Pinger.
	PingEvery time.Duration
	// ReadTimeout is how long the phone may send nothing, pongs included,
	// before the line takes it as gone. It needs a ReadDeadliner.
	ReadTimeout time.Duration
	// WriteTimeout bounds one write. It needs a WriteDeadliner.
	WriteTimeout time.Duration
	// ReadLimit caps one message from the phone, in bytes. It needs a
	// ReadLimiter.
	ReadLimit int64
	// DoneGrace is how long the line waits after the phone's done for
	// Hangup, so the server can send sent or notice first. Then it sends
	// ended and closes by itself.
	DoneGrace time.Duration
	// Clock paces audio and times marks. Nil is the system clock.
	Clock Clock
}

func (o Options) withDefaults() Options {
	if o.Ahead <= 0 {
		o.Ahead = DefaultAhead
	}
	if o.Piece <= 0 {
		o.Piece = DefaultPiece
	}
	if o.QueueFrames <= 0 {
		o.QueueFrames = DefaultQueueFrames
	}
	if o.PingEvery <= 0 {
		o.PingEvery = DefaultPingEvery
	}
	if o.ReadTimeout <= 0 {
		o.ReadTimeout = DefaultReadTimeout
	}
	if o.WriteTimeout <= 0 {
		o.WriteTimeout = DefaultWriteTimeout
	}
	if o.ReadLimit <= 0 {
		o.ReadLimit = DefaultReadLimit
	}
	if o.DoneGrace <= 0 {
		o.DoneGrace = DefaultDoneGrace
	}
	if o.Clock == nil {
		o.Clock = systemClock{}
	}
	return o
}

// Stats counts what a Line dropped or ignored.
type Stats struct {
	// DroppedFrames is inbound frames dropped because nobody read Inbound
	// fast enough.
	DroppedFrames int64
	// DroppedControls is control messages dropped because nobody read
	// Controls.
	DroppedControls int64
	// Malformed is text messages that weren't a known control: bad JSON,
	// no type, an unknown type or timings out of range. Each is ignored.
	Malformed int64
}

// Line is one phone conversation over a WebSocket. It implements
// session.Line at 16 kHz.
//
// Reply audio is paced: Play sends a piece only once the phone has at most
// Ahead left to play, taking the phone's playback to start when the first
// piece arrives and to run without a break. The phone sends no
// acknowledgement, so Played reports a mark when that same clock says the
// mark's last sample has played.
//
// Every start from the phone and every Clear moves the line's epoch on.
// Audio and marks from an older epoch are dropped, so nothing given before
// a Clear reaches the phone or Played after it.
type Line struct {
	conn         Conn
	opt          Options
	clock        Clock
	pieceSamples int

	inbound  chan []int16
	controls chan Control
	played   chan string
	kick     chan struct{} // a mark was queued
	gone     chan struct{} // closed when the line starts closing
	done     chan struct{} // closed once the conn is closed

	wmu      sync.Mutex // one write at a time
	playMu   sync.Mutex // one Play at a time, so pieces never interleave
	reportMu sync.Mutex // held while a mark is being handed to Played

	mu      sync.Mutex // the fields below
	epoch   int64
	playEnd time.Time     // when the phone will have played everything sent
	abort   chan struct{} // closed by Clear, to end waits of the old epoch
	marks   []pendingMark
	nextID  uint64

	started atomic.Bool
	paused  atomic.Bool
	hungUp  sync.Once
	shutOne sync.Once

	droppedFrames   atomic.Int64
	droppedControls atomic.Int64
	malformed       atomic.Int64
}

type pendingMark struct {
	id   uint64
	at   time.Time
	mark string
}

var _ session.Line = (*Line)(nil)

// New starts a Line on conn. It reads conn from its own goroutine until the
// connection ends; don't read conn elsewhere.
func New(conn Conn, opt Options) *Line {
	opt = opt.withDefaults()
	l := &Line{
		conn:         conn,
		opt:          opt,
		clock:        opt.Clock,
		pieceSamples: max(1, int(int64(SampleRate)*int64(opt.Piece)/int64(time.Second))),
		inbound:      make(chan []int16, opt.QueueFrames),
		controls:     make(chan Control, controlBuffer),
		played:       make(chan string),
		kick:         make(chan struct{}, 1),
		gone:         make(chan struct{}),
		done:         make(chan struct{}),
		abort:        make(chan struct{}),
	}
	if rl, ok := conn.(ReadLimiter); ok {
		rl.SetReadLimit(opt.ReadLimit)
	}
	if ph, ok := conn.(PongHandlerSetter); ok {
		ph.SetPongHandler(func(string) error { l.extendRead(); return nil })
	}
	go l.run()
	go l.report()
	if p, ok := conn.(Pinger); ok {
		go l.ping(p)
	}
	return l
}

// SampleRate is 16000.
func (l *Line) SampleRate() int { return SampleRate }

// Ahead is how far reply audio is sent ahead of the phone's playback.
func (l *Line) Ahead() time.Duration { return l.opt.Ahead }

// Inbound delivers the phone's microphone in 20 ms frames, in order. Audio
// sent before start or while paused is dropped. It closes when the phone
// sends done or the connection ends.
func (l *Line) Inbound() <-chan []int16 { return l.inbound }

// Controls delivers the phone's control messages. It closes when the line
// stops reading: after done, or when the connection ends. Only the first
// start is delivered, and pause or resume only after it. When 64 are
// waiting unread, the oldest is dropped.
func (l *Line) Controls() <-chan Control { return l.controls }

// Played reports marks in the order the phone played them. It is never
// closed; select on Done as well.
func (l *Line) Played() <-chan string { return l.played }

// Done closes once the connection is closed, whoever ended it.
func (l *Line) Done() <-chan struct{} { return l.done }

// Epoch is the line's current epoch.
func (l *Line) Epoch() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.epoch
}

// Paused reports whether the phone has paused listening.
func (l *Line) Paused() bool { return l.paused.Load() }

// Stats reports what the line has dropped or ignored so far.
func (l *Line) Stats() Stats {
	return Stats{
		DroppedFrames:   l.droppedFrames.Load(),
		DroppedControls: l.droppedControls.Load(),
		Malformed:       l.malformed.Load(),
	}
}

// run reads the connection, then, if the phone sent done, gives the server
// DoneGrace to hang up before hanging up itself.
func (l *Line) run() {
	byPhone := l.read()
	close(l.inbound)
	close(l.controls)
	if !byPhone {
		l.shut()
		return
	}
	select {
	case <-l.clock.After(l.opt.DoneGrace):
		_ = l.Hangup(context.Background())
	case <-l.gone:
	}
}

// read handles messages until the connection ends or the phone sends done,
// and reports which.
func (l *Line) read() (done bool) {
	var partial []byte
	for {
		l.extendRead()
		kind, data, err := l.conn.ReadMessage()
		if err != nil {
			return false
		}
		switch kind {
		case BinaryMessage:
			partial = l.feed(partial, data)
		case TextMessage:
			c, ok := parseControl(data)
			if !ok {
				l.malformed.Add(1)
				continue
			}
			switch c.Type {
			case ControlStart:
				if !l.started.CompareAndSwap(false, true) {
					continue
				}
				l.mu.Lock()
				l.epoch++
				l.mu.Unlock()
			case ControlPause:
				if !l.started.Load() {
					continue
				}
				l.paused.Store(true)
				partial = partial[:0]
			case ControlResume:
				if !l.started.Load() {
					continue
				}
				l.paused.Store(false)
			}
			c.Epoch = l.Epoch()
			l.deliver(c)
			if c.Type == ControlDone {
				return true
			}
		}
	}
}

// feed cuts the phone's audio into frames and queues them, dropping the
// oldest when the queue is full. It returns the bytes of an unfinished
// frame.
func (l *Line) feed(partial, data []byte) []byte {
	if !l.started.Load() || l.paused.Load() {
		return partial[:0]
	}
	partial = append(partial, data...)
	for len(partial) >= FrameBytes {
		frame := make([]int16, FrameSamples)
		for i := range frame {
			frame[i] = int16(binary.LittleEndian.Uint16(partial[2*i:]))
		}
		partial = partial[FrameBytes:]
		select {
		case l.inbound <- frame:
		default:
			select {
			case <-l.inbound:
				l.droppedFrames.Add(1)
			default:
			}
			select {
			case l.inbound <- frame:
			default:
				l.droppedFrames.Add(1)
			}
		}
	}
	// Move the remainder to the front so the buffer doesn't grow.
	return append(partial[:0:0], partial...)
}

func (l *Line) deliver(c Control) {
	select {
	case l.controls <- c:
		return
	default:
	}
	select {
	case <-l.controls:
		l.droppedControls.Add(1)
	default:
	}
	select {
	case l.controls <- c:
	default:
		l.droppedControls.Add(1)
	}
}

func (l *Line) extendRead() {
	if d, ok := l.conn.(ReadDeadliner); ok {
		_ = d.SetReadDeadline(time.Now().Add(l.opt.ReadTimeout))
	}
}

func (l *Line) ping(p Pinger) {
	for {
		select {
		case <-l.gone:
			return
		case <-l.clock.After(l.opt.PingEvery):
		}
		if err := p.WriteControl(PingMessage, nil, time.Now().Add(l.opt.WriteTimeout)); err != nil {
			l.shut()
			return
		}
	}
}

// Play sends reply audio, 16 kHz, in pieces of at most Piece, each once
// the phone has at most Ahead left to play. It returns once the last piece
// is sent. Audio that Clear drops is not an error: Play returns nil and
// mark is never reported.
func (l *Line) Play(ctx context.Context, pcm []int16, mark string) error {
	l.playMu.Lock()
	defer l.playMu.Unlock()
	l.mu.Lock()
	epoch := l.epoch
	l.mu.Unlock()
	buf := make([]byte, 0, 2*l.pieceSamples)
	for len(pcm) > 0 {
		n := min(l.pieceSamples, len(pcm))
		ok, err := l.waitToSend(ctx, epoch)
		if err != nil || !ok {
			return err
		}
		buf = buf[:2*n]
		for i, s := range pcm[:n] {
			binary.LittleEndian.PutUint16(buf[2*i:], uint16(s))
		}
		if ok, err := l.sendPiece(epoch, buf, n); err != nil || !ok {
			return err
		}
		pcm = pcm[n:]
	}
	if mark == "" {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.epoch != epoch {
		return nil
	}
	at := l.playEnd
	if now := l.clock.Now(); at.Before(now) {
		at = now
	}
	l.nextID++
	l.marks = append(l.marks, pendingMark{id: l.nextID, at: at, mark: mark})
	select {
	case l.kick <- struct{}{}:
	default:
	}
	return nil
}

// waitToSend waits until the phone has at most Ahead left to play. It
// reports false when the epoch moved on.
func (l *Line) waitToSend(ctx context.Context, epoch int64) (bool, error) {
	for {
		l.mu.Lock()
		if l.epoch != epoch {
			l.mu.Unlock()
			return false, nil
		}
		// Subtract Ahead before Sub: Sub saturates, so a zero playEnd
		// minus Ahead afterwards would wrap round to a long wait.
		wait := l.playEnd.Add(-l.opt.Ahead).Sub(l.clock.Now())
		abort := l.abort
		l.mu.Unlock()
		if wait <= 0 {
			return true, nil
		}
		select {
		case <-l.clock.After(wait):
		case <-abort:
			return false, nil
		case <-ctx.Done():
			return false, ctx.Err()
		case <-l.gone:
			return false, ErrClosed
		}
	}
}

// sendPiece writes one piece of n samples, unless the epoch moved on, and
// moves the playback clock forward by it.
func (l *Line) sendPiece(epoch int64, data []byte, n int) (bool, error) {
	l.wmu.Lock()
	defer l.wmu.Unlock()
	l.mu.Lock()
	stale := l.epoch != epoch
	l.mu.Unlock()
	if stale {
		return false, nil
	}
	if err := l.writeLocked(BinaryMessage, data); err != nil {
		return false, err
	}
	l.mu.Lock()
	if now := l.clock.Now(); l.playEnd.Before(now) {
		l.playEnd = now
	}
	l.playEnd = l.playEnd.Add(time.Duration(n) * time.Second / SampleRate)
	l.mu.Unlock()
	return true, nil
}

// report hands each mark to Played once its time comes, unless Clear
// dropped it first.
func (l *Line) report() {
	for {
		l.mu.Lock()
		if len(l.marks) == 0 {
			l.mu.Unlock()
			select {
			case <-l.kick:
				continue
			case <-l.gone:
				return
			}
		}
		m := l.marks[0]
		wait := m.at.Sub(l.clock.Now())
		abort := l.abort
		l.mu.Unlock()
		if wait > 0 {
			select {
			case <-l.clock.After(wait):
			case <-abort:
			case <-l.gone:
				return
			}
			continue
		}
		// Clear takes reportMu after moving the epoch on, so a mark is
		// either handed over before Clear returns or not at all.
		l.reportMu.Lock()
		l.mu.Lock()
		if len(l.marks) == 0 || l.marks[0].id != m.id {
			l.mu.Unlock()
			l.reportMu.Unlock()
			continue
		}
		l.marks = l.marks[1:]
		abort = l.abort
		l.mu.Unlock()
		select {
		case l.played <- m.mark:
		case <-abort:
		case <-l.gone:
			l.reportMu.Unlock()
			return
		}
		l.reportMu.Unlock()
	}
}

// Clear tells the phone to drop reply audio it hasn't played
// ({"type":"stop"}), moves the epoch on and resets pacing. No audio given
// before Clear is sent after it, and no mark given before it is reported
// once it returns.
func (l *Line) Clear(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	l.wmu.Lock()
	l.mu.Lock()
	l.epoch++
	l.playEnd = time.Time{}
	l.marks = nil
	close(l.abort)
	l.abort = make(chan struct{})
	l.mu.Unlock()
	err := l.writeJSONLocked(bareMessage{Type: msgStop})
	l.wmu.Unlock()
	// Wait out a mark being handed over right now: the empty critical
	// section is the point.
	l.reportMu.Lock()
	l.reportMu.Unlock()
	return err
}

// Hangup sends ended, then a close frame when the conn can send one, and
// closes the connection. Later calls do nothing.
func (l *Line) Hangup(ctx context.Context) error {
	var err error
	l.hungUp.Do(func() {
		if ctx.Err() == nil {
			l.wmu.Lock()
			err = l.writeJSONLocked(bareMessage{Type: msgEnded})
			l.wmu.Unlock()
			if errors.Is(err, ErrClosed) {
				err = nil
			}
			if p, ok := l.conn.(Pinger); ok && err == nil {
				_ = p.WriteControl(CloseMessage, closeFrame(1000, "done"), time.Now().Add(time.Second))
			}
		} else {
			err = ctx.Err()
		}
		l.shut()
	})
	return err
}

// shut closes the connection once.
func (l *Line) shut() {
	l.shutOne.Do(func() {
		close(l.gone)
		_ = l.conn.Close()
		close(l.done)
	})
}

// SendReady says the conversation has started. name is the assistant's
// name, "" when it has none.
func (l *Line) SendReady(name string) error {
	return l.sendJSON(readyMessage{Type: msgReady, Name: name})
}

// SendListening says the server is ready for the person to talk.
func (l *Line) SendListening() error { return l.sendJSON(bareMessage{Type: msgListening}) }

// SendHeard gives the words of the turn being answered.
func (l *Line) SendHeard(text string) error {
	return l.sendJSON(textMessage{Type: msgHeard, Text: text})
}

// SendSpeaking gives the sentence about to play, to show while it plays.
// Send it before that sentence's audio.
func (l *Line) SendSpeaking(text string) error {
	return l.sendJSON(textMessage{Type: msgSpeaking, Text: text})
}

// SendPaused says listening has stopped, after the phone's pause. Call
// Clear first if reply audio may be playing.
func (l *Line) SendPaused() error { return l.sendJSON(bareMessage{Type: msgPaused}) }

// SendNotice gives a line to show in writing, such as one that couldn't be
// spoken.
func (l *Line) SendNotice(text string) error {
	return l.sendJSON(textMessage{Type: msgNotice, Text: text})
}

// SendSent says what the conversation sent on, one line per thing, after
// the phone's done and before Hangup.
func (l *Line) SendSent(text string) error {
	return l.sendJSON(textMessage{Type: msgSent, Text: text})
}

// SendJSON sends any other message as JSON text, for types an app adds.
// Give it a "type" field.
func (l *Line) SendJSON(v any) error { return l.sendJSON(v) }

func (l *Line) sendJSON(v any) error {
	l.wmu.Lock()
	defer l.wmu.Unlock()
	return l.writeJSONLocked(v)
}

func (l *Line) writeJSONLocked(v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return l.writeLocked(TextMessage, data)
}

// writeLocked writes one message; l.wmu must be held. A failed write closes
// the line: the phone is gone.
func (l *Line) writeLocked(kind int, data []byte) error {
	select {
	case <-l.gone:
		return ErrClosed
	default:
	}
	if d, ok := l.conn.(WriteDeadliner); ok {
		_ = d.SetWriteDeadline(time.Now().Add(l.opt.WriteTimeout))
	}
	if err := l.conn.WriteMessage(kind, data); err != nil {
		l.shut()
		return err
	}
	return nil
}

// closeFrame is the payload of a close frame: the code, big-endian, then
// the reason.
func closeFrame(code uint16, reason string) []byte {
	b := make([]byte, 2, 2+len(reason))
	binary.BigEndian.PutUint16(b, code)
	return append(b, reason...)
}
