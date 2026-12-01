package fillers

import (
	"math/rand/v2"
	"strings"
	"testing"
	"time"
)

func TestKeepAliveParsesAndValidates(t *testing.T) {
	y := []byte("lines: [One moment.]\nkeep_alive: 8s\nper_tool:\n  transfer:\n    keep_alive: 6.5s\n")
	j := []byte(`{"lines":["One moment."],"keep_alive":8,"per_tool":{"transfer":{"keep_alive":"6.5s"}}}`)
	for i, parse := range []func([]byte) (Config, error){Parse, ParseJSON} {
		in := y
		if i == 1 {
			in = j
		}
		c, err := parse(in)
		if err != nil {
			t.Fatal(err)
		}
		if time.Duration(c.KeepAlive) != 8*time.Second {
			t.Fatalf("keep_alive %v", c.KeepAlive)
		}
		if s, _ := c.For("transfer"); s.KeepAlive != 6500*time.Millisecond {
			t.Fatalf("per-tool keep_alive %v", s.KeepAlive)
		}
		if s, _ := c.For("lookup"); s.KeepAlive != 8*time.Second {
			t.Fatalf("default keep_alive %v", s.KeepAlive)
		}
	}
	if s, _ := (Config{Lines: []string{"Hi."}}).For("x"); s.KeepAlive != 0 {
		t.Fatalf("unset keep_alive %v", s.KeepAlive)
	}
	for in, want := range map[string]string{
		"lines: [Hi.]\nkeep_alive: -1s\n":                      "keep_alive: negative",
		"lines: [Hi.]\nkeep_alive: often\n":                    "duration",
		"lines: [Hi.]\nper_tool:\n  x:\n    keep_alive: -2s\n": "per_tool.x.keep_alive",
	} {
		if _, err := Parse([]byte(in)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: error %v, want it to mention %q", in, err, want)
		}
	}
}

func TestPeekShowsWhatNextReturns(t *testing.T) {
	for _, order := range []Order{Shuffled, InOrder} {
		p := NewPicker(Config{Lines: []string{"A.", "B.", "C."}, Order: order}, rand.NewPCG(3, 4))
		prev := ""
		for i := 0; i < 50; i++ {
			a, ok1 := p.Peek("x")
			b, ok2 := p.Peek("x")
			c, ok3 := p.Next("x")
			if !ok1 || !ok2 || !ok3 || a != b || b != c || c == prev {
				t.Fatalf("%s pick %d: peek %q %q next %q after %q", order, i, a, b, c, prev)
			}
			prev = c
		}
	}
	p := NewPicker(Config{Lines: []string{"Only."}}, nil)
	p.Next("x")
	if _, ok := p.Peek("x"); ok {
		t.Fatal("peek offered a repeat of the only phrase")
	}
}
