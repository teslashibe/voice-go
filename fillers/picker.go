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
	peek map[string]pick
}

// pick is a chosen phrase not yet taken by Next.
type pick struct {
	text string
	key  string
	pos  int // the in-order position after it
}

// NewPicker returns a Picker for cfg. src seeds shuffling; nil uses a random
// seed.
func NewPicker(cfg Config, src rand.Source) *Picker {
	if src == nil {
		src = rand.NewPCG(rand.Uint64(), rand.Uint64())
	}
	return &Picker{cfg: cfg, rnd: rand.New(src), next: map[string]int{}, peek: map[string]pick{}}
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
// it or the only phrase left would repeat the last one. After Peek it
// returns the phrase Peek showed.
func (p *Picker) Next(tool string) (string, bool) {
	s, ok := p.Settings(tool)
	if !ok {
		return "", false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	c, ok := p.peek[tool]
	delete(p.peek, tool)
	if !ok || c.text == p.last {
		if c, ok = p.choose(tool, s); !ok {
			return "", false
		}
	}
	p.last = c.text
	if s.Order == InOrder {
		p.next[c.key] = c.pos
	}
	return c.text, true
}

// Peek returns the phrase the next call to Next will return for a tool,
// without taking it, so a caller can check how long it is before deciding
// to say it.
func (p *Picker) Peek(tool string) (string, bool) {
	s, ok := p.Settings(tool)
	if !ok {
		return "", false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if c, ok := p.peek[tool]; ok && c.text != p.last {
		return c.text, true
	}
	c, ok := p.choose(tool, s)
	if !ok {
		return "", false
	}
	p.peek[tool] = c
	return c.text, true
}

// choose picks a phrase other than the last one. p.mu is held.
func (p *Picker) choose(tool string, s Settings) (pick, bool) {
	key := ""
	if t, ok := p.cfg.PerTool[tool]; ok && len(t.Lines) > 0 {
		key = tool
	}
	n := len(s.Lines)
	if s.Order == InOrder {
		start := p.next[key]
		for k := 0; k < n; k++ {
			i := (start + k) % n
			if s.Lines[i] != p.last {
				return pick{text: s.Lines[i], key: key, pos: (i + 1) % n}, true
			}
		}
		return pick{}, false
	}
	var cands []string
	for _, l := range s.Lines {
		if l != p.last {
			cands = append(cands, l)
		}
	}
	if len(cands) == 0 {
		return pick{}, false
	}
	return pick{text: cands[p.rnd.IntN(len(cands))], key: key}, true
}
