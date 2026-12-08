package turn

import (
	"context"
	"strings"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/llm"
)

type toolProgress struct {
	mu              sync.Mutex
	r               *run
	calls           []llm.ToolCall
	cfg             ToolProgress
	ctx             context.Context
	cancel          context.CancelFunc
	wake            chan struct{}
	timer           Timer
	active          bool
	deliveredAudio  bool
	began           time.Time
	otherQuietSince time.Time
}

func newToolProgress(r *run, calls []llm.ToolCall) *toolProgress {
	if r.d.ToolProgress == nil {
		return nil
	}
	cfg := r.d.ToolProgress(append([]llm.ToolCall(nil), calls...))
	if cfg == nil || strings.TrimSpace(cfg.Text) == "" || cfg.Quiet <= 0 {
		return nil
	}
	ctx, cancel := context.WithCancel(r.ctx)
	p := &toolProgress{r: r, cfg: *cfg, calls: append([]llm.ToolCall(nil), calls...), ctx: ctx, cancel: cancel, wake: make(chan struct{}, 1), active: true, began: r.clock.Now()}
	p.arm(cfg.Quiet)
	return p
}
func (p *toolProgress) signal() <-chan struct{} {
	if p == nil {
		return nil
	}
	return p.wake
}
func (p *toolProgress) arm(d time.Duration) {
	p.timer = p.r.clock.AfterFunc(d, func() {
		select {
		case p.wake <- struct{}{}:
		default:
		}
	})
}
func (p *toolProgress) stop() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active = false
	if p.timer != nil {
		p.timer.Stop()
	}
	if !p.deliveredAudio {
		p.cancel()
	}
}
func (p *toolProgress) callerSpoke() bool {
	d := p.r.d
	return d.CallerSpeaking != nil && d.CallerSpeaking() || d.LastCallerSpeech != nil && d.LastCallerSpeech().After(p.began)
}
func (p *toolProgress) ready() bool { return p.cfg.Ready == nil || p.cfg.Ready() }
func (p *toolProgress) fire() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.active || p.ctx.Err() != nil || p.callerSpoke() {
		return
	}
	now := p.r.clock.Now()
	if busy := p.r.busyFor(now); busy > 0 {
		p.otherQuietSince = now.Add(busy)
		p.arm(busy + p.cfg.Quiet)
		return
	}
	quiet := p.r.sp.quietFor(now)
	if !p.otherQuietSince.IsZero() {
		quiet = min(quiet, now.Sub(p.otherQuietSince))
	}
	if quiet < p.cfg.Quiet {
		p.arm(p.cfg.Quiet - quiet)
		return
	}
	if !p.ready() {
		p.arm(250 * time.Millisecond)
		return
	}
	if p.cfg.OnState != nil {
		p.cfg.OnState(ProgressReserved)
	}
	p.r.sp.enqueue(item{text: p.cfg.Text, kind: KindWaitFiller, msg: -1, round: -1, context: p.ctx, canStart: p.start, onDelivered: p.delivered, onDone: p.done})
}
func (p *toolProgress) start() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.active || p.ctx.Err() != nil || p.callerSpoke() || !p.ready() {
		return false
	}

	return true
}

func (p *toolProgress) delivered() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.deliveredAudio = true
	if p.cfg.OnState != nil {
		p.cfg.OnState(ProgressDelivered)
	}
}
func (p *toolProgress) done() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cancel()
	if !p.deliveredAudio && p.cfg.OnState != nil {
		p.cfg.OnState(ProgressAbandoned)
	}
}
