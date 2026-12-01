package fillers

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLoadExample(t *testing.T) {
	c, err := Load("example.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if len(c.Lines) != 3 || c.Order != Shuffled || time.Duration(c.First) != 2500*time.Millisecond ||
		time.Duration(c.Every) != 4*time.Second || c.Max != 3 {
		t.Fatalf("loaded %+v", c)
	}
	s, ok := c.For("check_availability")
	if !ok || s.First != 1500*time.Millisecond || s.Every != 4*time.Second || len(s.Lines) != 2 {
		t.Fatalf("per-tool settings %+v %v", s, ok)
	}
	if _, ok := c.For("end_call"); ok {
		t.Fatal("end_call should have fillers off")
	}
}

func TestParseYAMLAndJSONAgree(t *testing.T) {
	y := []byte("lines: [One moment.]\nfirst: 2s\nevery: 3.5s\nmax: 2\norder: in_order\n")
	j := []byte(`{"lines":["One moment."],"first":"2s","every":3.5,"max":2,"order":"in_order"}`)
	a, err := Parse(y)
	if err != nil {
		t.Fatal(err)
	}
	b, err := ParseJSON(j)
	if err != nil {
		t.Fatal(err)
	}
	if time.Duration(a.First) != 2*time.Second || time.Duration(b.Every) != 3500*time.Millisecond {
		t.Fatalf("durations %v %v", a.First, b.Every)
	}
	if a.Every != b.Every || a.First != b.First || a.Order != b.Order || a.Max != b.Max {
		t.Fatalf("yaml %+v json %+v", a, b)
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "f.json")
	if err := os.WriteFile(p, j, 0o600); err != nil {
		t.Fatal(err)
	}
	if c, err := Load(p); err != nil || c.Max != 2 {
		t.Fatalf("load json %+v %v", c, err)
	}
}

func TestParseErrors(t *testing.T) {
	cases := map[string]string{
		"lines: [Hi.]\nmaximum: 2\n":                               "maximum",
		"lines:\n  - Are you still there?\n":                       "question mark",
		"lines: [\"  \"]\n":                                        "empty phrase",
		"lines: [Hi.]\nmax: -1\n":                                  "max",
		"lines: [Hi.]\nfirst: soon\n":                              "duration",
		"lines: [Hi.]\norder: random\n":                            "order",
		"lines: [Hi.]\nper_tool:\n  x:\n    offf: true\n":          "offf",
		"lines: [Hi.]\nper_tool:\n  x:\n    lines:\n      - Ok?\n": "per_tool.x.lines[0]",
	}
	for in, want := range cases {
		_, err := Parse([]byte(in))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: error %v, want it to mention %q", in, err, want)
		}
	}
	if _, err := ParseJSON([]byte(`{"lines":["Hi."],"extra":1}`)); err == nil || !strings.Contains(err.Error(), "extra") {
		t.Errorf("json unknown key: %v", err)
	}
}

func TestDefaults(t *testing.T) {
	c := Config{Lines: []string{"One moment."}}.Defaults()
	if time.Duration(c.First) != DefaultFirst || time.Duration(c.Every) != DefaultEvery || c.Max != DefaultMax || c.Order != Shuffled {
		t.Fatalf("%+v", c)
	}
	if _, ok := (Config{}).For("x"); ok {
		t.Fatal("no lines should mean no fillers")
	}
}

func TestPickerNeverRepeats(t *testing.T) {
	cfg := Config{Lines: []string{"A.", "B.", "C."}, PerTool: map[string]Tool{"off": {Off: true}, "one": {Lines: []string{"Only."}}}}
	p := NewPicker(cfg, rand.NewPCG(1, 2))
	prev := ""
	for i := 0; i < 200; i++ {
		s, ok := p.Next("lookup")
		if !ok || s == prev {
			t.Fatalf("pick %d: %q after %q (%v)", i, s, prev, ok)
		}
		prev = s
	}
	if _, ok := p.Next("off"); ok {
		t.Fatal("tool with fillers off got one")
	}
	if s, ok := p.Next("one"); !ok || s != "Only." {
		t.Fatalf("one-line tool %q %v", s, ok)
	}
	if _, ok := p.Next("one"); ok {
		t.Fatal("single phrase repeated in a row")
	}
	p.NewWait("one")
	if _, ok := p.Next("one"); !ok {
		t.Fatal("single phrase not allowed again in a new wait")
	}

	in := NewPicker(Config{Lines: []string{"A.", "B."}, Order: InOrder}, nil)
	var got []string
	for i := 0; i < 4; i++ {
		s, _ := in.Next("x")
		got = append(got, s)
	}
	if strings.Join(got, " ") != "A. B. A. B." {
		t.Fatalf("in order %q", got)
	}
}
