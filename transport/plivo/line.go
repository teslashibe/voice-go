package plivo

import (
	"context"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/session"
)

// WebSocket message types, the same numbers gorilla/websocket and
// fasthttp/websocket use.
const (
	TextMessage   = 1
	BinaryMessage = 2
)

// SampleRate is the rate of every PCM frame a Line gives and takes.
const SampleRate = 8000

// ContentTypeMuLaw is the Stream contentType this package supports.
const ContentTypeMuLaw = "audio/x-mulaw;rate=8000"

const (
	defaultPiece = 100 * time.Millisecond
	defaultAhead = 200 * time.Millisecond
)

// Errors a Line returns.
var (
	ErrClosed            = errors.New("plivo: line closed")
	ErrNotStarted        = errors.New("plivo: stream has not started")
	ErrUnsupportedFormat = errors.New("plivo: unsupported media format")
)

// Conn is the part of a WebSocket connection a Line needs. A
// *websocket.Conn from github.com/fasthttp/websocket or
// github.com/gorilla/websocket satisfies it. Message types are 1 for text
// and 2 for binary.
type Conn interface {
	ReadMessage() (messageType int, p []byte, err error)
	WriteMessage(messageType int, data []byte) error
	Close() error
}

// Clock tells time and waits. Tests swap in a fake one so pacing runs
// without real sleeps.
type Clock interface {
	Now() time.Time
	// Sleep waits for d, or returns ctx.Err() as soon as ctx ends.
	Sleep(ctx context.Context, d time.Duration) error
}

type systemClock struct{}

func (systemClock) Now() time.Time { return time.Now() }

func (systemClock) Sleep(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// LineOptions tune a Line. The zero value works.
type LineOptions struct {
	// Piece is how much audio goes in one playAudio message. Default 100 ms.
	Piece time.Duration

	// Ahead is the most audio Play keeps queued at Plivo beyond where the
	// caller is estimated to be listening. Less means a faster stop when
	// the caller interrupts; more rides out network jitter. Default 200 ms.
	Ahead time.Duration

	// Hangup ends the call, usually through Client.Hangup with the call's
	// UUID. Without it, Line.Hangup only closes the WebSocket, and the call
	// goes on to the next XML element when the Stream has keepCallAlive.
	Hangup func(ctx context.Context) error

	// Clock is for tests. Default: the system clock.
	Clock Clock

	// InboundBuffer is how many inbound frames (about 20 ms each) wait for
	// the reader before the read loop blocks. Default 256.
	InboundBuffer int
}

// StartInfo is what Plivo's start event says about the stream.
type StartInfo struct {
	CallID     string
	StreamID   string
	AccountID  string
	Tracks     []string
	Encoding   string // for example "audio/x-mulaw"
	SampleRate int

	// ExtraHeaders is the Stream's extraHeaders as key-value pairs.
	ExtraHeaders map[string]string
	// RawExtraHeaders is extra_headers exactly as Plivo sent it.
	RawExtraHeaders string
}

// HeaderEquals reports whether extra header key is present and equals
// want, compared in constant time. Use it to check a per-call token.
func (s StartInfo) HeaderEquals(key, want string) bool {
	got, ok := s.ExtraHeaders[key]
	if !ok || want == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(got), []byte(want)) == 1
}

type pendingMark struct {
	wire string // checkpoint name sent to Plivo, unique per line
	mark string // the caller's mark
}

// Line is one Plivo audio stream. It implements session.Line.
//
// NewLine starts reading at once. Call Start to wait for the start event
// before playing audio.
type Line struct {
	conn  Conn
	piece time.Duration
	ahead time.Duration
	clock Clock
	hang  func(ctx context.Context) error

	inbound chan []int16
	played  chan string
	dtmf    chan string

	startCh   chan struct{} // closed once the start event is handled
	startInfo StartInfo
	startErr  error

	lineCtx    context.Context
	lineCancel context.CancelFunc
	done       chan struct{}
	closeOnce  sync.Once
	endMu      sync.Mutex
	endErr     error

	// mu guards every write to conn and the fields below, so a Clear can't
	// slip between a playAudio's epoch check and its write.
	mu          sync.Mutex
	started     bool
	streamID    string
	epoch       uint64
	epochCtx    context.Context
	epochCancel context.CancelFunc
	playStart   time.Time     // when the current run of queued audio began playing
	queued      time.Duration // audio sent since playStart
	seq         uint64
	pending     []pendingMark
}

var _ session.Line = (*Line)(nil)

// NewLine wraps conn and starts its read loop. The Line owns conn from
// here on: it closes it when the line ends.
func NewLine(conn Conn, opts LineOptions) *Line {
	if opts.Piece <= 0 {
		opts.Piece = defaultPiece
	}
	if opts.Ahead <= 0 {
		opts.Ahead = defaultAhead
	}
	if opts.Clock == nil {
		opts.Clock = systemClock{}
	}
	if opts.InboundBuffer <= 0 {
		opts.InboundBuffer = 256
	}
	ctx, cancel := context.WithCancel(context.Background())
	l := &Line{
		conn:       conn,
		piece:      opts.Piece,
		ahead:      opts.Ahead,
		clock:      opts.Clock,
		hang:       opts.Hangup,
		inbound:    make(chan []int16, opts.InboundBuffer),
		played:     make(chan string, 256),
		dtmf:       make(chan string, 64),
		startCh:    make(chan struct{}),
		lineCtx:    ctx,
		lineCancel: cancel,
		done:       make(chan struct{}),
	}
	l.epochCtx, l.epochCancel = context.WithCancel(ctx)
	go l.readLoop()
	return l
}

// SampleRate is 8000: every frame is 8 kHz mono PCM16.
func (l *Line) SampleRate() int { return SampleRate }

// Inbound delivers the caller's audio in order, decoded to PCM16. It
// closes when the stream ends.
func (l *Line) Inbound() <-chan []int16 { return l.inbound }

// Played reports marks in the order the caller heard them. It stays open
// after the line ends; watch Done.
func (l *Line) Played() <-chan string { return l.played }

// DTMF delivers each key the caller presses ("0"-"9", "*", "#", "A"-"D").
// If nobody reads it, the oldest digits are dropped after 64. It stays
// open after the line ends; watch Done.
func (l *Line) DTMF() <-chan string { return l.dtmf }

// Done closes once the line is gone: Plivo stopped the stream, the
// WebSocket failed, or Hangup was called.
func (l *Line) Done() <-chan struct{} { return l.done }

// Err says why the line ended: nil while it's open and after a stop event
// or Hangup, otherwise the error that ended it.
func (l *Line) Err() error {
	l.endMu.Lock()
	defer l.endMu.Unlock()
	return l.endErr
}

// Start waits for Plivo's start event and returns what it says. It returns
// ErrUnsupportedFormat (and ends the line) when the stream isn't μ-law at
// 8 kHz. Check your per-call token in StartInfo.ExtraHeaders before you
// play audio or act on the call.
func (l *Line) Start(ctx context.Context) (StartInfo, error) {
	select {
	case <-l.startCh:
		return l.startInfo, l.startErr
	default:
	}
	select {
	case <-l.startCh:
		return l.startInfo, l.startErr
	case <-l.done:
		select {
		case <-l.startCh:
			return l.startInfo, l.startErr
		default:
		}
		if err := l.Err(); err != nil {
			return StartInfo{}, fmt.Errorf("%w before start: %v", ErrClosed, err)
		}
		return StartInfo{}, fmt.Errorf("%w before start", ErrClosed)
	case <-ctx.Done():
		return StartInfo{}, ctx.Err()
	}
}

// Play sends pcm (8 kHz PCM16) to the caller as μ-law playAudio messages
// of LineOptions.Piece each, then a checkpoint when mark isn't empty.
// It blocks to keep no more than LineOptions.Ahead of audio queued beyond
// the caller's estimated position. If Clear runs while Play is sending,
// Play drops the rest of pcm and the mark and returns nil.
func (l *Line) Play(ctx context.Context, pcm []int16, mark string) error {
	if l.isDone() {
		return ErrClosed
	}
	l.mu.Lock()
	if !l.started {
		l.mu.Unlock()
		return ErrNotStarted
	}
	epoch, ectx := l.epoch, l.epochCtx
	l.mu.Unlock()

	// Wake from a pacing wait when ctx ends, Clear runs or the line ends.
	wctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(ectx, cancel)
	defer stop()

	pieceSamples := int(int64(l.piece) * SampleRate / int64(time.Second))
	if pieceSamples < 1 {
		pieceSamples = 1
	}
	for off := 0; off < len(pcm); {
		n := min(pieceSamples, len(pcm)-off)
		dur := time.Duration(n) * time.Second / SampleRate
		msg, err := json.Marshal(playAudioMsg{
			Event: "playAudio",
			Media: playMedia{
				ContentType: "audio/x-mulaw",
				SampleRate:  SampleRate,
				Payload:     base64.StdEncoding.EncodeToString(audio.MuLawEncode(pcm[off : off+n])),
			},
		})
		if err != nil {
			return err
		}
		for {
			if l.isDone() {
				return ErrClosed
			}
			l.mu.Lock()
			if l.epoch != epoch {
				l.mu.Unlock()
				return nil
			}
			wait := l.waitLocked(dur)
			if wait <= 0 {
				err := l.conn.WriteMessage(TextMessage, msg)
				if err == nil {
					l.queued += dur
				}
				l.mu.Unlock()
				if err != nil {
					l.end(fmt.Errorf("plivo: write: %w", err))
					return err
				}
				break
			}
			l.mu.Unlock()
			if err := l.clock.Sleep(wctx, wait); err != nil && ctx.Err() != nil {
				return ctx.Err()
			}
		}
		off += n
	}
	if mark == "" {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.epoch != epoch {
		return nil
	}
	if l.isDone() {
		return ErrClosed
	}
	l.seq++
	wire := "vg" + strconv.FormatUint(l.seq, 10)
	msg, err := json.Marshal(streamMsg{Event: "checkpoint", StreamID: l.streamID, Name: wire})
	if err != nil {
		return err
	}
	if err := l.conn.WriteMessage(TextMessage, msg); err != nil {
		l.end(fmt.Errorf("plivo: write: %w", err))
		return err
	}
	l.pending = append(l.pending, pendingMark{wire: wire, mark: mark})
	return nil
}

// waitLocked returns how long to wait before sending dur more audio, or 0
// to send now. It resets the playhead when the queue has drained.
func (l *Line) waitLocked(dur time.Duration) time.Duration {
	now := l.clock.Now()
	if l.queued == 0 {
		l.playStart = now
		return 0
	}
	ahead := l.queued - now.Sub(l.playStart)
	if ahead <= 0 {
		l.playStart, l.queued = now, 0
		return 0
	}
	if ahead+dur <= l.ahead {
		return 0
	}
	return min(ahead, ahead+dur-l.ahead)
}

// Clear tells Plivo to drop queued audio (clearAudio) and resets pacing.
// Marks queued before Clear are forgotten: a late playedStream for one is
// dropped, and marks still unread in Played are discarded, so nothing
// queued before Clear is reported after it returns.
func (l *Line) Clear(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if l.isDone() {
		return ErrClosed
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.epoch++
	l.epochCancel()
	l.epochCtx, l.epochCancel = context.WithCancel(l.lineCtx)
	l.playStart, l.queued = time.Time{}, 0
	l.pending = nil
	for drained := false; !drained; {
		select {
		case <-l.played:
		default:
			drained = true
		}
	}
	if !l.started {
		return nil
	}
	msg, err := json.Marshal(streamMsg{Event: "clearAudio", StreamID: l.streamID})
	if err != nil {
		return err
	}
	if err := l.conn.WriteMessage(TextMessage, msg); err != nil {
		l.end(fmt.Errorf("plivo: write: %w", err))
		return err
	}
	return nil
}

// SendDTMF plays touch tones into the call, for example to work a remote
// phone menu. digits may contain 0-9, *, # and A-D.
func (l *Line) SendDTMF(ctx context.Context, digits string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if digits == "" {
		return errors.New("plivo: no DTMF digits")
	}
	for _, r := range digits {
		if !strings.ContainsRune("0123456789*#ABCD", r) {
			return fmt.Errorf("plivo: bad DTMF digit %q", r)
		}
	}
	if l.isDone() {
		return ErrClosed
	}
	msg, err := json.Marshal(dtmfMsg{Event: "sendDTMF", DTMF: digits})
	if err != nil {
		return err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if !l.started {
		return ErrNotStarted
	}
	return l.conn.WriteMessage(TextMessage, msg)
}

// Hangup ends the call with LineOptions.Hangup when set, then closes the
// WebSocket either way. It returns the hang-up function's error.
func (l *Line) Hangup(ctx context.Context) error {
	var err error
	if l.hang != nil {
		err = l.hang(ctx)
	}
	l.end(nil)
	return err
}

func (l *Line) isDone() bool {
	select {
	case <-l.done:
		return true
	default:
		return false
	}
}

// end closes the line once. cause nil means a normal ending.
func (l *Line) end(cause error) {
	l.closeOnce.Do(func() {
		l.endMu.Lock()
		l.endErr = cause
		l.endMu.Unlock()
		l.lineCancel()
		_ = l.conn.Close()
		close(l.done)
	})
}

func (l *Line) readLoop() {
	defer close(l.inbound)
	for {
		typ, data, err := l.conn.ReadMessage()
		if err != nil {
			l.end(fmt.Errorf("plivo: read: %w", err))
			return
		}
		if typ != TextMessage {
			continue
		}
		var ev inEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			continue
		}
		switch ev.Event {
		case "start":
			l.handleStart(ev)
		case "media":
			if !l.handleMedia(ev) {
				return
			}
		case "dtmf":
			if ev.DTMF != nil && ev.DTMF.Digit != "" {
				pushDropOldest(l.dtmf, ev.DTMF.Digit)
			}
		case "playedStream":
			l.handlePlayed(ev.Name)
		case "stop":
			l.end(nil)
			return
		}
		if l.isDone() {
			return
		}
	}
}

func (l *Line) handleStart(ev inEvent) {
	select {
	case <-l.startCh:
		return // only the first start counts
	default:
	}
	var info StartInfo
	if ev.Start != nil {
		s := ev.Start
		info = StartInfo{
			CallID:     s.CallID,
			StreamID:   s.StreamID,
			AccountID:  s.AccountID,
			Tracks:     s.Tracks,
			Encoding:   s.MediaFormat.Encoding,
			SampleRate: int(s.MediaFormat.SampleRate),
		}
	}
	if info.StreamID == "" {
		info.StreamID = ev.StreamID
	}
	raw := ev.ExtraHeaders
	if len(raw) == 0 && ev.Start != nil {
		raw = ev.Start.ExtraHeaders
	}
	info.RawExtraHeaders, info.ExtraHeaders = extraHeadersFrom(raw)

	var err error
	if ev.Start == nil {
		err = fmt.Errorf("%w: start event has no start object", ErrUnsupportedFormat)
	} else if !isMuLaw8k(info.Encoding, info.SampleRate) {
		err = fmt.Errorf("%w: got encoding %q at %d Hz; this version supports only %s",
			ErrUnsupportedFormat, info.Encoding, info.SampleRate, ContentTypeMuLaw)
	}
	l.startInfo, l.startErr = info, err
	if err == nil {
		l.mu.Lock()
		l.started = true
		l.streamID = info.StreamID
		l.mu.Unlock()
	}
	close(l.startCh)
	if err != nil {
		l.end(err)
	}
}

// isMuLaw8k accepts "audio/x-mulaw" at 8000 Hz, with the rate either in
// sampleRate or as ";rate=8000" on the encoding.
func isMuLaw8k(encoding string, rate int) bool {
	parts := strings.Split(strings.ToLower(strings.ReplaceAll(encoding, " ", "")), ";")
	if parts[0] != "audio/x-mulaw" && parts[0] != "audio/pcmu" {
		return false
	}
	for _, p := range parts[1:] {
		if v, ok := strings.CutPrefix(p, "rate="); ok {
			n, err := strconv.Atoi(v)
			if err != nil {
				return false
			}
			if rate == 0 {
				rate = n
			} else if n != rate {
				return false
			}
		}
	}
	return rate == SampleRate
}

// handleMedia decodes and delivers one inbound chunk. It returns false
// when the line ended while waiting for the reader.
func (l *Line) handleMedia(ev inEvent) bool {
	l.mu.Lock()
	started := l.started
	l.mu.Unlock()
	if !started || ev.Media == nil || ev.Media.Payload == "" {
		return true
	}
	if ev.Media.Track != "" && ev.Media.Track != "inbound" {
		return true
	}
	b, err := base64.StdEncoding.DecodeString(ev.Media.Payload)
	if err != nil || len(b) == 0 {
		return true
	}
	select {
	case l.inbound <- audio.MuLawDecode(b):
		return true
	case <-l.done:
		return false
	}
}

// handlePlayed reports the mark for a checkpoint Plivo finished playing,
// with any earlier marks still waiting. Unknown names, including names
// from before a Clear, are dropped.
func (l *Line) handlePlayed(wire string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	idx := -1
	for i, p := range l.pending {
		if p.wire == wire {
			idx = i
			break
		}
	}
	if idx < 0 {
		return
	}
	for _, p := range l.pending[:idx+1] {
		pushDropOldest(l.played, p.mark)
	}
	l.pending = append([]pendingMark(nil), l.pending[idx+1:]...)
}

// pushDropOldest sends v without blocking, dropping the oldest value when
// ch is full.
func pushDropOldest[T any](ch chan T, v T) {
	for {
		select {
		case ch <- v:
			return
		default:
		}
		select {
		case <-ch:
		default:
		}
	}
}
