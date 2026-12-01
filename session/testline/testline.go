// Package testline is an in-memory phone line for tests and examples. It
// takes the caller's audio from Feed, records what the agent plays and the
// marks it asks for, and reports marks played on its clock: in real time
// with the system clock, or as a test moves a Clock forward. With
// ManualMarks a test reports each mark itself with Ack.
//
// Clear works exactly as session.Line says: queued audio the caller hasn't
// heard is dropped, and a mark queued before Clear is never reported after
// Clear returns, even if it is acknowledged late.
package testline

import (
	"context"
	"errors"
	"math"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/turn"
)

// ErrClosed is returned by Play once the line is gone.
var ErrClosed = errors.New("testline: line closed")

// Options set up a Line.
type Options struct {
	Rate  int        // sample rate of every frame; 8000 when zero
	Clock turn.Clock // the system clock when nil
	// Frame is the length of each inbound frame Feed sends; 20 ms when zero.
	Frame time.Duration
	// ManualMarks reports marks only when the test calls Ack.
	ManualMarks bool
	// Settle, when set, runs after Feed moves a test Clock and before it
	// sends the frame, to let other goroutines catch up (pass
	// testing/synctest.Wait from inside a synctest bubble).
	Settle func()
}

// Segment is one Play call as the caller would hear it.
type Segment struct {
	Start, End time.Time // when it starts and stops playing on the line's clock
	Samples    int
	Mark       string
	Cleared    bool // cut short (or dropped) by Clear
}

// Line is an in-memory session.Line.
type Line struct {
	opt   Options
	clock turn.Clock

	inbound chan []int16
	played  chan string
	done    chan struct{}
	once    sync.Once
	inOnce  sync.Once

	mu       sync.Mutex
	gen      int
	queueEnd time.Time
	segments []Segment
	manual   []manualMark
	queued   []string
	reported []string
	clears   []time.Time
	hangups  int
}

type manualMark struct {
	mark string
	gen  int
}

// New returns a Line.
func New(opt Options) *Line {
	if opt.Rate == 0 {
		opt.Rate = 8000
	}
	if opt.Frame == 0 {
		opt.Frame = 20 * time.Millisecond
	}
	clock := opt.Clock
	if clock == nil {
		clock = turn.SystemClock{}
	}
	return &Line{
		opt: opt, clock: clock,
		inbound: make(chan []int16),
		played:  make(chan string, 4096),
		done:    make(chan struct{}),
	}
}

// SampleRate is the line's rate.
func (l *Line) SampleRate() int { return l.opt.Rate }

// Inbound delivers what Feed sends. It is unbuffered, so each send returns
// once the session has taken the frame.
func (l *Line) Inbound() <-chan []int16 { return l.inbound }

// Played reports marks in the order they were heard.
func (l *Line) Played() <-chan string { return l.played }

// Done closes when the line is gone.
func (l *Line) Done() <-chan struct{} { return l.done }

// Play queues agent audio and, with a mark, schedules its report for when
// the audio queued so far has played.
func (l *Line) Play(ctx context.Context, pcm []int16, mark string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case <-l.done:
		return ErrClosed
	default:
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.clock.Now()
	start := l.queueEnd
	if start.Before(now) {
		start = now
	}
	end := start.Add(time.Duration(len(pcm)) * time.Second / time.Duration(l.opt.Rate))
	l.queueEnd = end
	l.segments = append(l.segments, Segment{Start: start, End: end, Samples: len(pcm), Mark: mark})
	if mark == "" {
		return nil
	}
	l.queued = append(l.queued, mark)
	gen := l.gen
	if l.opt.ManualMarks {
		l.manual = append(l.manual, manualMark{mark: mark, gen: gen})
		return nil
	}
	l.clock.AfterFunc(end.Sub(now), func() { l.report(mark, gen) })
	return nil
}

// report sends a mark unless a Clear came after it was queued. It sends
// while holding the lock, so a Clear can never slip in between.
func (l *Line) report(mark string, gen int) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if gen != l.gen {
		return false
	}
	select {
	case <-l.done:
		return false
	default:
	}
	select {
	case l.played <- mark:
		l.reported = append(l.reported, mark)
		return true
	default:
		panic("testline: Played buffer full")
	}
}

// Ack reports a mark as the far end would. A mark queued before a Clear is
// dropped, and Ack returns false. Only for ManualMarks lines.
func (l *Line) Ack(mark string) bool {
	l.mu.Lock()
	gen := -1
	for i, m := range l.manual {
		if m.mark == mark {
			gen = m.gen
			l.manual = append(l.manual[:i], l.manual[i+1:]...)
			break
		}
	}
	l.mu.Unlock()
	if gen < 0 {
		return false
	}
	return l.report(mark, gen)
}

// Clear drops the audio the caller hasn't heard and every mark not yet reported.
func (l *Line) Clear(ctx context.Context) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.clock.Now()
	l.gen++
	for i := range l.segments {
		s := &l.segments[i]
		if s.End.After(now) {
			s.Cleared = true
			if s.Start.After(now) {
				s.Start = now
			}
			s.End = now
		}
	}
	l.queueEnd = now
	l.clears = append(l.clears, now)
	return nil
}

// Hangup ends the call from the agent's side.
func (l *Line) Hangup(ctx context.Context) error {
	l.mu.Lock()
	l.hangups++
	l.mu.Unlock()
	l.Close()
	return nil
}

// Close ends the call as if the far end hung up. Done closes; Inbound stays
// open (use CloseInbound for that).
func (l *Line) Close() { l.once.Do(func() { close(l.done) }) }

// CloseInbound ends the caller's audio. Don't call it while Feed is running.
func (l *Line) CloseInbound() { l.inOnce.Do(func() { close(l.inbound) }) }

// Feed sends the caller's audio in frames. With a Clock it moves the clock
// forward one frame before each send; with the system clock it paces the
// frames in real time. It returns false if the line closed first.
func (l *Line) Feed(pcm []int16) bool {
	per := int(l.opt.Frame * time.Duration(l.opt.Rate) / time.Second)
	adv, manual := l.clock.(interface{ Advance(time.Duration) })
	for i := 0; i < len(pcm); i += per {
		j := min(i+per, len(pcm))
		frame := append([]int16(nil), pcm[i:j]...)
		d := time.Duration(len(frame)) * time.Second / time.Duration(l.opt.Rate)
		if manual {
			adv.Advance(d)
			if l.opt.Settle != nil {
				l.opt.Settle()
			}
		} else {
			time.Sleep(d)
		}
		select {
		case l.inbound <- frame:
		case <-l.done:
			return false
		}
	}
	return true
}

// Queued lists every mark the agent asked for, in order.
func (l *Line) Queued() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.queued...)
}

// Reported lists every mark reported on Played, in order.
func (l *Line) Reported() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.reported...)
}

// Segments lists every Play call.
func (l *Line) Segments() []Segment {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]Segment(nil), l.segments...)
}

// Clears lists when Clear was called.
func (l *Line) Clears() []time.Time {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]time.Time(nil), l.clears...)
}

// Hangups counts Hangup calls.
func (l *Line) Hangups() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.hangups
}

// Speech makes d of synthetic "speech" at rate: a 200 Hz tone whose peak is
// level. A test's fake detector can call any loud frame speech, and a fake
// transcriber can tell phrases apart by level.
func Speech(rate int, d time.Duration, level int16) []int16 {
	n := int(d * time.Duration(rate) / time.Second)
	out := make([]int16, n)
	for i := range out {
		out[i] = int16(float64(level) * math.Sin(2*math.Pi*200*float64(i)/float64(rate)))
	}
	return out
}

// Silence makes d of silence at rate.
func Silence(rate int, d time.Duration) []int16 {
	return make([]int16, int(d*time.Duration(rate)/time.Second))
}

// Peak is the largest absolute sample, for fake transcribers.
func Peak(pcm []int16) int {
	p := 0
	for _, s := range pcm {
		v := int(s)
		if v < 0 {
			v = -v
		}
		if v > p {
			p = v
		}
	}
	return p
}
