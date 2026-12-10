package llm

import (
	"context"
	"reflect"
	"sync"
)

// Prefetch is a model request sent before the turn that would use it is
// known to be going ahead: a session sends one on an early end of turn, so
// the model is already writing when the end of turn is confirmed. Its
// answer is kept, not passed on, until a Prefetched model is asked for the
// very same request; a prefetch nobody takes is cancelled and its answer
// thrown away.
//
// The request goes straight to the model it is started on. A prefetch must
// be started on the provider's own client, not on a Model that acts on what
// it reads (speaks, looks something up, runs a clock), so that nothing but
// the request itself happens before the turn is confirmed.
type Prefetch struct {
	req    Request
	cancel context.CancelFunc
	ended  <-chan struct{} // the prefetch's context: closed once it is cancelled

	mu     sync.Mutex
	buf    []Event
	failed bool // the request failed, at once or in an event
	done   bool // the answer is complete
	taken  bool
	wake   chan struct{}
}

// StartPrefetch sends req to m at once and keeps the answer. Cancelling ctx
// cancels the request.
func StartPrefetch(ctx context.Context, m Model, req Request) *Prefetch {
	pctx, cancel := context.WithCancel(ctx)
	p := &Prefetch{req: req, cancel: cancel, ended: pctx.Done(), wake: make(chan struct{}, 1)}
	ch, err := m.Stream(pctx, req)
	if err != nil {
		p.failed, p.done = true, true
		cancel()
		return p
	}
	go func() {
		for ev := range ch {
			p.mu.Lock()
			p.buf = append(p.buf, ev)
			if ev.Err != nil {
				p.failed = true
			}
			p.mu.Unlock()
			p.signal()
		}
		p.mu.Lock()
		p.done = true
		p.mu.Unlock()
		p.signal()
	}()
	return p
}

func (p *Prefetch) signal() {
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

// Cancel gives the prefetch up if nobody has taken it. It does nothing to
// one that was taken: that answer now belongs to whoever is reading it.
func (p *Prefetch) Cancel() {
	p.mu.Lock()
	taken := p.taken
	p.mu.Unlock()
	if !taken {
		p.cancel()
	}
}

// Taken reports whether a Prefetched model used the prefetch's answer.
func (p *Prefetch) Taken() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.taken
}

// take hands over the answer if req is the request that was prefetched and
// the prefetch is still good: not taken, not failed, not cancelled.
func (p *Prefetch) take(ctx context.Context, req Request) (<-chan Event, bool) {
	p.mu.Lock()
	select {
	case <-p.ended:
		p.mu.Unlock()
		return nil, false
	default:
	}
	if p.taken || p.failed || !sameRequest(p.req, req) {
		p.mu.Unlock()
		return nil, false
	}
	p.taken = true
	p.mu.Unlock()
	out := make(chan Event)
	go func() {
		defer close(out)
		defer p.cancel() // the request ends with its reader
		next := 0
		for {
			p.mu.Lock()
			pending, done := p.buf[next:], p.done
			next = len(p.buf)
			p.mu.Unlock()
			for _, ev := range pending {
				select {
				case out <- ev:
				case <-ctx.Done():
					return
				}
			}
			if len(pending) > 0 {
				continue
			}
			if done {
				return
			}
			select {
			case <-p.wake:
			case <-ctx.Done():
				return
			}
		}
	}()
	return out, true
}

// sameRequest reports whether two requests would be sent as the same call.
func sameRequest(a, b Request) bool {
	if a.MaxTokens != b.MaxTokens || (a.Temperature == nil) != (b.Temperature == nil) ||
		a.Temperature != nil && *a.Temperature != *b.Temperature {
		return false
	}
	if len(a.Tools) != len(b.Tools) || len(a.Tools) > 0 && !reflect.DeepEqual(a.Tools, b.Tools) {
		return false
	}
	if len(a.Extra) != len(b.Extra) || len(a.Extra) > 0 && !reflect.DeepEqual(a.Extra, b.Extra) {
		return false
	}
	return reflect.DeepEqual(a.Messages, b.Messages)
}

type prefetchKey struct{}

// WithPrefetch returns a context that offers p to the first Prefetched
// model asked on it.
func WithPrefetch(ctx context.Context, p *Prefetch) context.Context {
	return context.WithValue(ctx, prefetchKey{}, p)
}

// Prefetched is a Model that answers from the context's prefetch when it is
// asked for exactly the request that was prefetched, and asks Base
// otherwise: when the context has none, when the request differs in any way
// (a wrapper above changed it), or when the prefetch failed, was cancelled
// or was already used.
//
// Put it directly around the provider's client, under every wrapper, and
// start prefetches on that same client. The wrappers above then see an
// ordinary request whose answer happens to be ready.
type Prefetched struct{ Base Model }

var _ Model = Prefetched{}

// Stream answers from the context's prefetch or asks Base.
func (m Prefetched) Stream(ctx context.Context, req Request) (<-chan Event, error) {
	if p, _ := ctx.Value(prefetchKey{}).(*Prefetch); p != nil {
		if ch, ok := p.take(ctx, req); ok {
			return ch, nil
		}
	}
	return m.Base.Stream(ctx, req)
}
