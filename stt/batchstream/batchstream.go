// Package batchstream puts the silence-then-batch way of hearing a caller
// behind the streaming interface: a voice activity detector and the silence
// rule find the turn, and a batch stt.Transcriber transcribes it once it is
// over. It is what a session does on its own when it has no streaming
// recognizer, offered as an stt.StreamingTranscriber so code written against
// the streaming interface can run on a recognizer that cannot stream.
package batchstream

import (
	"context"
	"errors"
	"strings"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/vad"
)

// Preroll is the audio kept from before speech was detected, the same
// 300 ms a session keeps.
const Preroll = 300 * time.Millisecond

// maxUtterance caps the audio kept for one turn, as a session does.
const maxUtterance = 120 * time.Second

// Trigger is StreamEvent.Trigger for a turn the silence rule ended.
const Trigger = "silence"

// Recognizer finds turns with Detector and Endpointer and transcribes each
// with STT when the silence rule ends it. Given the detector and endpointer
// settings a session has, it ends each turn on the same frame the session
// would and hands STT the same samples.
type Recognizer struct {
	// STT transcribes each finished turn. Required.
	STT stt.Transcriber
	// Detector makes the stream's voice activity detector. Required.
	Detector func() (vad.Detector, error)
	// Endpointer reads the detector's scores. Its fields have no defaults
	// here: pass the settings the session uses.
	Endpointer vad.EndpointerConfig
	// PartialEvery, when above zero, transcribes the turn under way again
	// each time it has grown by this much and reports the words as a
	// StreamPartial, for a recognizer that cannot stream. Zero reports no
	// partials, as the batch path has none.
	PartialEvery time.Duration
	// Source is reported as StreamEvent.Source when STT's transcript names
	// no recognizer of its own.
	Source string
}

var _ stt.StreamingTranscriber = (*Recognizer)(nil)

// OpenStream starts a stream. The stream is up at once: nothing connects.
func (r *Recognizer) OpenStream(ctx context.Context, cfg stt.StreamConfig) (stt.Stream, error) {
	if r.STT == nil || r.Detector == nil {
		return nil, errors.New("batchstream: STT and Detector are required")
	}
	if cfg.SampleRate <= 0 {
		return nil, errors.New("batchstream: sample rate must be positive")
	}
	if r.Endpointer.Threshold <= 0 || r.Endpointer.Silence <= 0 {
		return nil, errors.New("batchstream: Endpointer.Threshold and Endpointer.Silence are required")
	}
	det, err := r.Detector()
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	s := &stream{
		r: r, lang: cfg.Language, ctx: ctx, cancel: cancel, det: det,
		ep:     vad.NewEndpointer(r.Endpointer),
		in:     audio.NewResampler(cfg.SampleRate, 16000),
		events: make(chan stt.StreamEvent, 64),
		wake:   make(chan struct{}, 1),
		done:   make(chan struct{}),
		turn:   -1,
		ended:  -1,
	}
	go s.run()
	return s, nil
}

type stream struct {
	r      *Recognizer
	lang   string
	ctx    context.Context
	cancel context.CancelFunc
	events chan stt.StreamEvent
	wake   chan struct{}
	done   chan struct{}
	wg     sync.WaitGroup

	mu      sync.Mutex
	pending [][]int16
	closed  bool

	// emitMu orders a turn's events: ended is the last turn whose end of
	// turn was reported, and no partial of it or an earlier one follows.
	emitMu sync.Mutex
	ended  int

	// Everything below belongs to run.
	det      vad.Detector
	ep       *vad.Endpointer
	in       *audio.Resampler
	frame    []int16
	pos      time.Duration
	rec      []int16
	recStart time.Duration
	turn     int           // the turn under way, -1 when none
	turns    int           // turns started so far
	start    time.Duration // where the turn under way began
	lastPart time.Duration
	partBusy bool
	partDone chan struct{}
}

func (s *stream) Write(pcm []int16) error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errors.New("batchstream: stream closed")
	}
	s.pending = append(s.pending, append([]int16(nil), pcm...))
	s.mu.Unlock()
	select {
	case s.wake <- struct{}{}:
	default:
	}
	return nil
}

func (s *stream) Events() <-chan stt.StreamEvent { return s.events }

func (s *stream) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	s.cancel()
	<-s.done
	return nil
}

func (s *stream) emit(e stt.StreamEvent) {
	select {
	case s.events <- e:
	case <-s.ctx.Done():
	}
}

func (s *stream) run() {
	defer close(s.done)
	defer close(s.events)
	defer s.det.Close()
	defer s.wg.Wait()
	s.partDone = make(chan struct{}, 1)
	s.emit(stt.StreamEvent{Kind: stt.StreamUp, Source: s.r.Source})
	for {
		select {
		case <-s.ctx.Done():
			return
		case <-s.partDone:
			s.partBusy = false
		case <-s.wake:
			s.mu.Lock()
			chunks := s.pending
			s.pending = nil
			s.mu.Unlock()
			for _, c := range chunks {
				s.push(c)
			}
		}
	}
}

func (s *stream) push(pcm []int16) {
	s.frame = append(s.frame, s.in.Process(pcm)...)
	n := 0
	for len(s.frame)-n >= vad.FrameSamples {
		s.onFrame(s.frame[n : n+vad.FrameSamples])
		n += vad.FrameSamples
	}
	s.frame = append(s.frame[:0], s.frame[n:]...)
}

func (s *stream) onFrame(f []int16) {
	prob, err := s.det.Prob(audio.ToFloat32(f))
	if err != nil {
		prob = 0
	}
	s.rec = append(s.rec, f...)
	ev := s.ep.Push(prob)
	s.pos += vad.FrameDuration
	switch ev.Kind {
	case vad.SpeechStart:
		s.turn, s.start, s.lastPart = s.turns, ev.At, ev.At
		s.turns++
		s.emit(stt.StreamEvent{Kind: stt.StreamStartOfTurn, Turn: s.turn, Start: ev.At, End: s.pos, Source: s.r.Source})
	case vad.TurnEnd:
		if s.turn >= 0 {
			turn, start := s.turn, s.start
			s.turn = -1
			s.det.Reset() // the next turn starts with fresh detector state, as in a session
			s.transcribe(turn, start, ev.At, s.between(start-Preroll, ev.At), true)
		}
	}
	if s.turn >= 0 && s.r.PartialEvery > 0 && !s.partBusy && s.pos-s.lastPart >= s.r.PartialEvery {
		s.partBusy, s.lastPart = true, s.pos
		s.transcribe(s.turn, s.start, s.pos, s.between(s.start-Preroll, s.pos), false)
	}
	s.trim()
}

// transcribe sends one clip to the batch recognizer and reports the answer.
func (s *stream) transcribe(turn int, start, end time.Duration, pcm []int16, final bool) {
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		tr, err := s.r.STT.Transcribe(s.ctx, pcm, s.lang)
		e := stt.StreamEvent{Kind: stt.StreamPartial, Turn: turn, Start: start, End: end,
			Text: strings.TrimSpace(tr.Text), Language: tr.Language, Source: tr.Source}
		if e.Source == "" {
			e.Source = s.r.Source
		}
		if !final {
			select {
			case s.partDone <- struct{}{}:
			default:
			}
			if err != nil || e.Text == "" {
				return
			}
			// A partial slower than its turn's final transcription is
			// dropped: nothing is said of a turn after its end.
			s.emitMu.Lock()
			if turn > s.ended {
				s.emit(e)
			}
			s.emitMu.Unlock()
			return
		}
		e.Kind, e.Trigger, e.Err = stt.StreamEndOfTurn, Trigger, err
		s.emitMu.Lock()
		s.ended = max(s.ended, turn)
		s.emit(e)
		s.emitMu.Unlock()
	}()
}

func (s *stream) trim() {
	keepFrom := s.pos - Preroll
	if s.turn >= 0 {
		keepFrom = max(s.start-Preroll, s.pos-maxUtterance)
	}
	if keepFrom <= s.recStart {
		return
	}
	drop := min(int((keepFrom-s.recStart)*16000/time.Second), len(s.rec))
	s.rec = append(s.rec[:0], s.rec[drop:]...)
	s.recStart += time.Duration(drop) * time.Second / 16000
}

func (s *stream) between(a, b time.Duration) []int16 {
	idx := func(off time.Duration) int {
		i := int((off - s.recStart) * 16000 / time.Second)
		return min(max(i, 0), len(s.rec))
	}
	return append([]int16(nil), s.rec[idx(a):idx(b)]...)
}
