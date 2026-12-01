package vad

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// ErrPoolClosed is returned by a SmartTurnPool call made after, or waiting
// when, the pool was closed.
var ErrPoolClosed = errors.New("smartturn: pool closed")

// turnModel is what a SmartTurnPool hands out: a SmartTurn, or a fake in
// tests.
type turnModel interface {
	Prob(pcm []float32) (float32, error)
	Close() error
}

var _ turnModel = (*SmartTurn)(nil)

// SmartTurnPool is a Smart Turn detector that is safe for concurrent use.
// It holds a fixed number of SmartTurn sessions and lends each call its own,
// so calls run side by side up to that number; a call that finds them all
// busy waits for one to come back.
type SmartTurnPool struct {
	free chan turnModel
	size int

	closing   chan struct{}
	closeOnce sync.Once
	closeErr  error
}

// NewSmartTurnPool opens size sessions of the Smart Turn model at
// modelPath, as NewSmartTurn does. Each session holds its own copy of the
// model in memory, so size is a trade between memory and how many calls
// can score at once. Call InitRuntime first.
func NewSmartTurnPool(modelPath string, size int) (*SmartTurnPool, error) {
	if size < 1 {
		return nil, fmt.Errorf("smartturn: pool size %d, want at least 1", size)
	}
	models := make([]turnModel, 0, size)
	for range size {
		m, err := NewSmartTurn(modelPath)
		if err != nil {
			for _, open := range models {
				open.Close()
			}
			return nil, err
		}
		models = append(models, m)
	}
	return newSmartTurnPool(models), nil
}

// newSmartTurnPool makes a pool of the given sessions.
func newSmartTurnPool(models []turnModel) *SmartTurnPool {
	p := &SmartTurnPool{
		free:    make(chan turnModel, len(models)),
		size:    len(models),
		closing: make(chan struct{}),
	}
	for _, m := range models {
		p.free <- m
	}
	return p
}

// Size is how many sessions the pool holds: how many calls can score at
// once.
func (p *SmartTurnPool) Size() int { return p.size }

// Prob returns the probability that the turn is complete, as SmartTurn.Prob
// does, on a free session. When every session is busy it waits for one.
func (p *SmartTurnPool) Prob(pcm []float32) (float32, error) {
	return p.ProbContext(context.Background(), pcm)
}

// ProbContext is Prob that stops waiting for a free session when ctx ends,
// returning ctx's error. A call that has a session runs to the end.
func (p *SmartTurnPool) ProbContext(ctx context.Context, pcm []float32) (float32, error) {
	var m turnModel
	select {
	case <-p.closing:
		return 0, ErrPoolClosed
	case <-ctx.Done():
		return 0, ctx.Err()
	case m = <-p.free:
	}
	// Give the session back even when Close came in at the same moment:
	// Close waits for every session to return before freeing them.
	defer func() { p.free <- m }()
	select {
	case <-p.closing:
		return 0, ErrPoolClosed
	default:
	}
	return m.Prob(pcm)
}

// Close stops new calls, waits for the calls already scoring to finish, and
// frees every session. Calls waiting for a session get ErrPoolClosed. Later
// calls to Close return the first one's result.
func (p *SmartTurnPool) Close() error {
	p.closeOnce.Do(func() {
		close(p.closing)
		var errs []error
		for range p.size {
			if err := (<-p.free).Close(); err != nil {
				errs = append(errs, err)
			}
		}
		p.closeErr = errors.Join(errs...)
	})
	return p.closeErr
}
