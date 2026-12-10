package stt_test

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/stt"
)

// slowSTT answers after a delay, or fails.
type slowSTT struct {
	name  string
	delay time.Duration
	err   error
	calls int
}

func (s *slowSTT) Transcribe(ctx context.Context, _ []int16, _ string) (stt.Transcript, error) {
	s.calls++
	select {
	case <-time.After(s.delay):
	case <-ctx.Done():
		return stt.Transcript{}, ctx.Err()
	}
	if s.err != nil {
		return stt.Transcript{}, s.err
	}
	return stt.Transcript{Text: "from " + s.name, Source: s.name}, nil
}

func TestFallbackUsesThePrimaryWhenItAnswers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, b := &slowSTT{name: "first", delay: 100 * time.Millisecond}, &slowSTT{name: "second"}
		f := &stt.Fallback{Primary: p, Backup: b, PrimaryTimeout: time.Second}
		tr, err := f.Transcribe(context.Background(), make([]int16, 16000), "en")
		if err != nil || tr.Text != "from first" || tr.Backup || tr.Source != "first" || b.calls != 0 {
			t.Fatalf("%+v %v, backup asked %d times", tr, err, b.calls)
		}
	})
}

func TestFallbackAsksTheBackupWhenThePrimaryFails(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("status 503")
		p, b := &slowSTT{name: "first", err: boom}, &slowSTT{name: "second", delay: 50 * time.Millisecond}
		var why error
		f := &stt.Fallback{Primary: p, Backup: b, OnFallback: func(err error) { why = err }}
		tr, err := f.Transcribe(context.Background(), make([]int16, 16000), "en")
		if err != nil || tr.Text != "from second" || !tr.Backup || tr.Source != "second" {
			t.Fatalf("%+v %v", tr, err)
		}
		if !errors.Is(why, boom) || errors.Is(why, stt.ErrPrimaryTimeout) {
			t.Fatalf("OnFallback got %v", why)
		}
	})
}

// A stalled primary is given up in time for the backup to answer inside the
// deadline that was set around the pair.
func TestFallbackAnswersInsideTheDeadlineWhenThePrimaryStalls(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, b := &slowSTT{name: "first", delay: time.Hour}, &slowSTT{name: "second", delay: 300 * time.Millisecond}
		var why error
		f := &stt.Fallback{Primary: p, Backup: b, OnFallback: func(err error) { why = err }}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		start := time.Now()
		tr, err := f.Transcribe(ctx, make([]int16, 16000), "en")
		if err != nil || !tr.Backup || tr.Text != "from second" {
			t.Fatalf("%+v %v", tr, err)
		}
		// Half the deadline for the primary, then the backup's 300 ms.
		if took := time.Since(start); took != 1300*time.Millisecond {
			t.Fatalf("took %s", took)
		}
		if !errors.Is(why, stt.ErrPrimaryTimeout) {
			t.Fatalf("OnFallback got %v", why)
		}
	})
}

func TestFallbackPrimaryTimeoutGrowsWithTheClipAndStaysInsideTheDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, b := &slowSTT{name: "first", delay: time.Hour}, &slowSTT{name: "second"}
		f := &stt.Fallback{Primary: p, Backup: b, PrimaryTimeout: 400 * time.Millisecond, PrimaryTimeoutPerAudioSecond: 100 * time.Millisecond}
		start := time.Now()
		if _, err := f.Transcribe(context.Background(), make([]int16, 3*16000), "en"); err != nil {
			t.Fatal(err)
		}
		if took := time.Since(start); took != 700*time.Millisecond {
			t.Fatalf("with no deadline the primary had %s", took)
		}
		// An explicit timeout longer than the primary's share of the deadline is cut to it.
		f.PrimaryTimeout, f.PrimaryShare = 5*time.Second, 0.25
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		start = time.Now()
		if _, err := f.Transcribe(ctx, make([]int16, 16000), "en"); err != nil {
			t.Fatal(err)
		}
		if took := time.Since(start); took != 500*time.Millisecond {
			t.Fatalf("inside a 2 s deadline the primary had %s", took)
		}
	})
}

func TestFallbackDoesNotAskTheBackupForACancelledTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, b := &slowSTT{name: "first", delay: time.Hour}, &slowSTT{name: "second"}
		f := &stt.Fallback{Primary: p, Backup: b, PrimaryTimeout: time.Minute}
		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			time.Sleep(200 * time.Millisecond)
			cancel() // the caller spoke again
		}()
		if _, err := f.Transcribe(ctx, make([]int16, 16000), "en"); !errors.Is(err, context.Canceled) {
			t.Fatalf("err %v", err)
		}
		if b.calls != 0 {
			t.Fatal("the backup was asked for a cancelled turn")
		}
	})
}

func TestFallbackReportsBothFailures(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e1, e2 := errors.New("first down"), errors.New("second down")
		f := &stt.Fallback{Primary: &slowSTT{err: e1}, Backup: &slowSTT{err: e2}}
		_, err := f.Transcribe(context.Background(), nil, "en")
		if !errors.Is(err, e1) || !errors.Is(err, e2) {
			t.Fatalf("err %v", err)
		}
	})
}

func TestFallbackSilenceFromThePrimaryIsAnAnswer(t *testing.T) {
	p, b := stt.Streamed{}, &slowSTT{name: "second"}
	f := &stt.Fallback{Primary: p, Backup: b}
	tr, err := f.Transcribe(stt.WithStreamed(context.Background(), stt.Transcript{}), nil, "en")
	if err != nil || tr.Text != "" || tr.Backup || b.calls != 0 {
		t.Fatalf("%+v %v", tr, err)
	}
}
