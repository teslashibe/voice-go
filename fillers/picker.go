package fillers

import (
	"math/rand/v2"
	"sync"
)

// Picker chooses the next filler phrase for a tool. It never returns the
// phrase it returned last, so a caller never hears the same filler twice in
// a row. A Picker lives for one call and is safe for concurrent use.
type Picker struct {
	cfg Config

	mu   sync.Mutex
	rnd  *rand.Rand
	last string
	next map[string]int // in-order position, by the tool whose phrase list is in use
}

// NewPicker returns a Picker for cfg. src seeds shuffling; nil uses a random
// seed.
func NewPicker(cfg Config, src rand.Source) *Picker {
	if src == nil {
		src = rand.NewPCG(rand.Uint64(), rand.Uint64())
	}
	return &Picker{cfg: cfg, rnd: rand.New(src), next: map[string]int{}}
}

// Settings returns the filler settings for a tool, or false when it gets no
// fillers. A nil Picker gives no fillers.
func (p *Picker) Settings(tool string) (Settings, bool) {
	if p == nil {
		return Settings{}, false
	}
	return p.cfg.For(tool)
}

// NewWait marks the start of a new tool wait for a tool. When that tool has
// a single phrase this lets it be said again; with more than one, the first
// filler of the new wait still differs from the last one of the previous wait.
func (p *Picker) NewWait(tool string) {
	s, ok := p.Settings(tool)
	if !ok || len(s.Lines) > 1 {
		return
	}
	p.mu.Lock()
	p.last = ""
	p.mu.Unlock()
}

// Next returns the next phrase for a tool, or false when fillers are off for
// it or the only phrase left would repeat the last one.
func (p *Picker) Next(tool string) (string, bool) {
	s, ok := p.Settings(tool)
	if !ok {
		return "", false
	}
	key := ""
	if t, ok := p.cfg.PerTool[tool]; ok && len(t.Lines) > 0 {
		key = tool
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	n := len(s.Lines)
	if s.Order == InOrder {
		start := p.next[key]
		for k := 0; k < n; k++ {
			i := (start + k) % n
			if s.Lines[i] != p.last {
				p.next[key] = (i + 1) % n
				p.last = s.Lines[i]
				return p.last, true
			}
		}
		return "", false
	}
	var cands []string
	for _, l := range s.Lines {
		if l != p.last {
			cands = append(cands, l)
		}
	}
	if len(cands) == 0 {
		return "", false
	}
	p.last = cands[p.rnd.IntN(len(cands))]
	return p.last, true
}
