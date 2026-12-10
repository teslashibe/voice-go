package batchstream_test

import (
	"context"
	"errors"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/stt/batchstream"
	"github.com/teslashibe/voice-go/vad"
)

type loud struct{}

func (loud) Prob(f []float32) (float32, error) {
	for _, v := range f {
		if math.Abs(float64(v)) > 0.03 {
			return 0.9, nil
		}
	}
	return 0.05, nil
}
func (loud) Reset()       {}
func (loud) Close() error { return nil }

type recorder struct {
	mu    sync.Mutex
	clips []int // samples in each clip
	err   error
}

func (r *recorder) Transcribe(_ context.Context, pcm []int16, _ string) (stt.Transcript, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.clips = append(r.clips, len(pcm))
	if r.err != nil {
		return stt.Transcript{}, r.err
	}
	return stt.Transcript{Text: " hello there ", Language: "en"}, nil
}

func tone(rate int, d time.Duration, level int16) []int16 {
	out := make([]int16, int(d*time.Duration(rate)/time.Second))
	for i := range out {
		if i%2 == 0 {
			out[i] = level
		} else {
			out[i] = -level
		}
	}
	return out
}

func open(t *testing.T, r *batchstream.Recognizer) stt.Stream {
	t.Helper()
	if r.Detector == nil {
		r.Detector = func() (vad.Detector, error) { return loud{}, nil }
	}
	r.Endpointer = vad.EndpointerConfig{Threshold: 0.5, MinSpeech: 96 * time.Millisecond, Silence: 700 * time.Millisecond}
	s, err := r.OpenStream(context.Background(), stt.StreamConfig{SampleRate: 8000, Language: "en"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func next(t *testing.T, s stt.Stream) stt.StreamEvent {
	t.Helper()
	select {
	case e, ok := <-s.Events():
		if !ok {
			t.Fatal("events closed")
		}
		return e
	case <-time.After(3 * time.Second):
		t.Fatal("no event")
	}
	return stt.StreamEvent{}
}

func TestSilenceEndsTheTurnAndTheBatchRecognizerTranscribesIt(t *testing.T) {
	rec := &recorder{}
	s := open(t, &batchstream.Recognizer{STT: rec, Source: "qwen"})
	if e := next(t, s); e.Kind != stt.StreamUp {
		t.Fatalf("first %+v", e)
	}
	_ = s.Write(tone(8000, time.Second, 0))
	_ = s.Write(tone(8000, time.Second, 6000))
	start := next(t, s)
	if start.Kind != stt.StreamStartOfTurn || start.Turn != 0 || start.Start < 900*time.Millisecond || start.Start > 1100*time.Millisecond {
		t.Fatalf("start %+v", start)
	}
	_ = s.Write(tone(8000, time.Second, 0))
	end := next(t, s)
	if end.Kind != stt.StreamEndOfTurn || end.Text != "hello there" || end.Trigger != batchstream.Trigger ||
		end.Source != "qwen" || end.Err != nil || end.Language != "en" {
		t.Fatalf("end %+v", end)
	}
	// The turn ended 700 ms after the speech did.
	if end.End < 2650*time.Millisecond || end.End > 2800*time.Millisecond {
		t.Fatalf("ended at %s", end.End)
	}
	// One clip: the speech, 300 ms before it and the 700 ms of silence after.
	rec.mu.Lock()
	clips := append([]int(nil), rec.clips...)
	rec.mu.Unlock()
	if len(clips) != 1 || clips[0] < 31000 || clips[0] > 33000 {
		t.Fatalf("clips %v", clips)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	for range s.Events() {
	}
	if err := s.Write(nil); err == nil {
		t.Fatal("write after close accepted")
	}
}

func TestPartialsComeFromTranscribingTheGrowingTurn(t *testing.T) {
	rec := &recorder{}
	s := open(t, &batchstream.Recognizer{STT: rec, PartialEvery: 400 * time.Millisecond})
	next(t, s)
	for i := 0; i < 25; i++ { // 2 s of speech, paced so each partial can answer
		_ = s.Write(tone(8000, 80*time.Millisecond, 6000))
		time.Sleep(4 * time.Millisecond)
	}
	if e := next(t, s); e.Kind != stt.StreamStartOfTurn {
		t.Fatalf("%+v", e)
	}
	p := next(t, s)
	if p.Kind != stt.StreamPartial || p.Text != "hello there" || p.Turn != 0 {
		t.Fatalf("partial %+v", p)
	}
	_ = s.Write(tone(8000, time.Second, 0))
	for {
		e := next(t, s)
		if e.Kind == stt.StreamEndOfTurn {
			break
		}
		if e.Kind != stt.StreamPartial {
			t.Fatalf("%+v", e)
		}
	}
	rec.mu.Lock()
	n := len(rec.clips)
	rec.mu.Unlock()
	if n < 3 {
		t.Fatalf("%d transcriptions for 2 s of speech at one each 400 ms", n)
	}
}

func TestAFailedTranscriptIsReportedWithTheEndOfTurn(t *testing.T) {
	rec := &recorder{err: errors.New("recognizer down")}
	s := open(t, &batchstream.Recognizer{STT: rec})
	next(t, s)
	_ = s.Write(tone(8000, 500*time.Millisecond, 6000))
	_ = s.Write(tone(8000, time.Second, 0))
	if e := next(t, s); e.Kind != stt.StreamStartOfTurn {
		t.Fatalf("%+v", e)
	}
	if e := next(t, s); e.Kind != stt.StreamEndOfTurn || e.Err == nil || e.Text != "" {
		t.Fatalf("%+v", e)
	}
}

func TestSettingsAreRequired(t *testing.T) {
	det := func() (vad.Detector, error) { return loud{}, nil }
	ep := vad.EndpointerConfig{Threshold: 0.5, Silence: 700 * time.Millisecond}
	for name, r := range map[string]*batchstream.Recognizer{
		"no recognizer": {Detector: det, Endpointer: ep},
		"no detector":   {STT: &recorder{}, Endpointer: ep},
		"no endpointer": {STT: &recorder{}, Detector: det},
	} {
		if _, err := r.OpenStream(context.Background(), stt.StreamConfig{SampleRate: 8000}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	ok := &batchstream.Recognizer{STT: &recorder{}, Detector: det, Endpointer: ep}
	if _, err := ok.OpenStream(context.Background(), stt.StreamConfig{}); err == nil {
		t.Error("no sample rate: accepted")
	}
}

// slowFirst holds its first answer, a partial, until released; later
// answers return at once.
type slowFirst struct {
	n       atomic.Int32
	release chan struct{}
}

func (s *slowFirst) Transcribe(ctx context.Context, _ []int16, _ string) (stt.Transcript, error) {
	if s.n.Add(1) == 1 {
		select {
		case <-s.release:
		case <-ctx.Done():
			return stt.Transcript{}, ctx.Err()
		}
		return stt.Transcript{Text: "partial words"}, nil
	}
	return stt.Transcript{Text: "final words"}, nil
}

// A partial that answers after its turn's end of turn is dropped: nothing
// is said of a turn once it has ended.
func TestAPartialSlowerThanItsFinalIsDropped(t *testing.T) {
	rec := &slowFirst{release: make(chan struct{})}
	s := open(t, &batchstream.Recognizer{STT: rec, PartialEvery: 300 * time.Millisecond})
	if e := next(t, s); e.Kind != stt.StreamUp {
		t.Fatalf("first %+v", e)
	}
	_ = s.Write(tone(8000, 600*time.Millisecond, 6000))
	if e := next(t, s); e.Kind != stt.StreamStartOfTurn {
		t.Fatalf("start %+v", e)
	}
	_ = s.Write(tone(8000, time.Second, 0))
	if end := next(t, s); end.Kind != stt.StreamEndOfTurn || end.Text != "final words" {
		t.Fatalf("end %+v", end)
	}
	// A second turn begins, and only now does the first turn's partial answer.
	_ = s.Write(tone(8000, 300*time.Millisecond, 6000))
	if e := next(t, s); e.Kind != stt.StreamStartOfTurn || e.Turn != 1 {
		t.Fatalf("second start %+v", e)
	}
	close(rec.release)
	_ = s.Write(tone(8000, time.Second, 0))
	for {
		e := next(t, s)
		if e.Turn != 1 {
			t.Fatalf("after turn 0 ended: %s for turn %d, %q", e.Kind, e.Turn, e.Text)
		}
		if e.Kind == stt.StreamEndOfTurn {
			break
		}
	}
}
