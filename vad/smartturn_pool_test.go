package vad

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeTurn is a turnModel that fails the test if two calls use it at once.
type fakeTurn struct {
	t       *testing.T
	busy    atomic.Bool
	release chan struct{} // when set, Prob waits on it
	entered chan struct{} // gets a value each time Prob starts
	running *atomic.Int32
	peak    *atomic.Int32
	closed  atomic.Bool
}

func (f *fakeTurn) Prob(pcm []float32) (float32, error) {
	if !f.busy.CompareAndSwap(false, true) {
		f.t.Error("one session used by two calls at once")
	}
	defer f.busy.Store(false)
	if f.closed.Load() {
		f.t.Error("Prob on a closed session")
	}
	if f.running != nil {
		n := f.running.Add(1)
		defer f.running.Add(-1)
		for {
			p := f.peak.Load()
			if n <= p || f.peak.CompareAndSwap(p, n) {
				break
			}
		}
	}
	f.entered <- struct{}{}
	if f.release != nil {
		<-f.release
	}
	return float32(len(pcm)), nil
}

func (f *fakeTurn) Close() error {
	if f.busy.Load() {
		f.t.Error("session closed while in use")
	}
	f.closed.Store(true)
	return nil
}

// fakePool is a pool of n fakes. Each Prob signals on entered (buffered
// for 128 calls) once it holds a session, then waits on release if set.
func fakePool(t *testing.T, n int, release chan struct{}) (*SmartTurnPool, []*fakeTurn, *atomic.Int32, chan struct{}) {
	var running, peak atomic.Int32
	entered := make(chan struct{}, 128)
	fakes := make([]*fakeTurn, n)
	models := make([]turnModel, n)
	for i := range fakes {
		fakes[i] = &fakeTurn{t: t, release: release, entered: entered, running: &running, peak: &peak}
		models[i] = fakes[i]
	}
	return newSmartTurnPool(models), fakes, &peak, entered
}

func TestSmartTurnPoolGivesEachCallItsOwnSession(t *testing.T) {
	p, _, peak, _ := fakePool(t, 3, nil)
	defer p.Close()
	var wg sync.WaitGroup
	for i := range 64 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := p.Prob(make([]float32, i))
			if err != nil || got != float32(i) {
				t.Errorf("call %d: %v %v", i, got, err)
			}
		}()
	}
	wg.Wait()
	if peak.Load() > 3 {
		t.Fatalf("%d calls ran at once on 3 sessions", peak.Load())
	}
}

func TestSmartTurnPoolWaitsWhenAllSessionsAreBusy(t *testing.T) {
	release := make(chan struct{})
	p, _, _, entered := fakePool(t, 2, release)
	defer p.Close()
	done := make(chan struct{}, 3)
	for range 3 {
		go func() {
			p.Prob(nil)
			done <- struct{}{}
		}()
	}
	// Two calls hold both sessions; the third waits.
	<-entered
	<-entered
	select {
	case <-entered:
		t.Fatal("a third call got a session while both were held")
	case <-done:
		t.Fatal("a call finished while all sessions were held")
	case <-time.After(50 * time.Millisecond):
	}
	release <- struct{}{}
	<-done
	// The freed session goes to the waiting call.
	<-entered
	release <- struct{}{}
	release <- struct{}{}
	<-done
	<-done
}

func TestSmartTurnPoolProbContextStopsWaiting(t *testing.T) {
	release := make(chan struct{})
	p, _, _, entered := fakePool(t, 1, release)
	go p.Prob(nil) // holds the only session
	<-entered
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := p.ProbContext(ctx, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	close(release)
	p.Close()
}

func TestSmartTurnPoolCloseWaitsForCallsAndFreesEverySession(t *testing.T) {
	release := make(chan struct{})
	p, fakes, _, entered := fakePool(t, 2, release)
	go p.Prob(nil)
	<-entered // the call holds a session
	closed := make(chan error)
	go func() { closed <- p.Close() }()
	select {
	case <-closed:
		t.Fatal("Close returned while a call was scoring")
	case <-time.After(50 * time.Millisecond):
	}
	close(release)
	if err := <-closed; err != nil {
		t.Fatal(err)
	}
	for i, f := range fakes {
		if !f.closed.Load() {
			t.Fatalf("session %d not closed", i)
		}
	}
	if _, err := p.Prob(nil); !errors.Is(err, ErrPoolClosed) {
		t.Fatalf("after Close: %v", err)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestSmartTurnPoolCloseReleasesWaitingCalls(t *testing.T) {
	release := make(chan struct{})
	p, _, _, entered := fakePool(t, 1, release)
	go p.Prob(nil) // holds the only session
	<-entered
	waiting := make(chan error)
	go func() {
		_, err := p.Prob(nil)
		waiting <- err
	}()
	closed := make(chan error)
	go func() { closed <- p.Close() }()
	if err := <-waiting; !errors.Is(err, ErrPoolClosed) {
		t.Fatalf("waiting call: %v", err)
	}
	close(release)
	if err := <-closed; err != nil {
		t.Fatal(err)
	}
}

func TestSmartTurnPoolSizeMustBePositive(t *testing.T) {
	if _, err := NewSmartTurnPool("unused.onnx", 0); err == nil {
		t.Fatal("size 0 accepted")
	}
	p, _, _, _ := fakePool(t, 4, nil)
	defer p.Close()
	if p.Size() != 4 {
		t.Fatalf("Size %d", p.Size())
	}
}
