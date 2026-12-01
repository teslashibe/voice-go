// Package fillers holds the short phrases an agent says while a tool call
// is taking a while ("One moment while I pull that up."), kept as a config
// file an app can edit without touching code.
//
// A file looks like this (YAML; JSON with the same keys works too):
//
//	lines:
//	  - One moment while I pull that up.
//	  - Okay, still checking on that for you.
//	order: shuffled
//	first: 2.5s
//	every: 4s
//	max: 3
//	keep_alive: 8s
//	per_tool:
//	  end_call:
//	    off: true
//
// The package only reads the file and picks phrases. When each phrase is
// spoken is up to the caller (the turn package times them against the tool
// wait).
package fillers

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"sigs.k8s.io/yaml"
)

// Defaults used by Defaults for settings left unset.
const (
	DefaultFirst = 2500 * time.Millisecond
	DefaultEvery = 4 * time.Second
	DefaultMax   = 3
)

// Order is how phrases are chosen.
type Order string

const (
	// Shuffled picks a random phrase each time. It is the default.
	Shuffled Order = "shuffled"
	// InOrder goes through the phrases in the order written, then starts over.
	InOrder Order = "in_order"
)

// Config is a set of wait fillers. An empty Lines means no fillers.
type Config struct {
	// Lines are the phrases, spoken as written.
	Lines []string `json:"lines,omitempty"`
	// Order is Shuffled (the default when empty) or InOrder.
	Order Order `json:"order,omitempty"`
	// First is how long a tool wait lasts, from the moment the request is
	// sent, before the first filler.
	First Duration `json:"first,omitempty"`
	// Every is the time between fillers after the first.
	Every Duration `json:"every,omitempty"`
	// Max is the most fillers in one tool wait.
	Max int `json:"max,omitempty"`
	// KeepAlive, when above zero, goes on past Max: once Max fillers have
	// been said, the next phrase is said whenever the agent's audio has been
	// quiet this long, until the tool answers, fails or times out. Zero stops
	// at Max.
	KeepAlive Duration `json:"keep_alive,omitempty"`
	// PerTool overrides any of the above for one tool, by tool name.
	PerTool map[string]Tool `json:"per_tool,omitempty"`
}

// Tool overrides the fillers for one tool. Unset fields keep the top-level
// value.
type Tool struct {
	// Off switches fillers off for this tool.
	Off   bool     `json:"off,omitempty"`
	Lines []string `json:"lines,omitempty"`
	Order Order    `json:"order,omitempty"`
	First Duration `json:"first,omitempty"`
	Every Duration `json:"every,omitempty"`
	Max   int      `json:"max,omitempty"`
	// KeepAlive overrides Config.KeepAlive for this tool.
	KeepAlive Duration `json:"keep_alive,omitempty"`
}

// UnmarshalJSON reads a per-tool override and rejects unknown keys. YAML 1.1
// reads a bare off key as the boolean false, so the key "false" is taken as
// off.
func (t *Tool) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	if v, ok := raw["false"]; ok {
		if _, dup := raw["off"]; dup {
			return errors.New("off given twice")
		}
		raw["off"] = v
		delete(raw, "false")
	}
	fixed, err := json.Marshal(raw)
	if err != nil {
		return err
	}
	type plain Tool
	var out plain
	d := json.NewDecoder(bytes.NewReader(fixed))
	d.DisallowUnknownFields()
	if err := d.Decode(&out); err != nil {
		return err
	}
	*t = Tool(out)
	return nil
}

// Settings are the fillers that apply to one tool, with overrides and
// defaults resolved.
type Settings struct {
	Lines []string
	Order Order
	First time.Duration
	Every time.Duration
	Max   int
	// KeepAlive is the quiet gap after which a phrase is said past Max;
	// zero means none past Max.
	KeepAlive time.Duration
}

// Defaults returns c with First, Every and Max filled in where unset, and
// Order set to Shuffled when empty.
func (c Config) Defaults() Config {
	if c.First == 0 {
		c.First = Duration(DefaultFirst)
	}
	if c.Every == 0 {
		c.Every = Duration(DefaultEvery)
	}
	if c.Max == 0 {
		c.Max = DefaultMax
	}
	if c.Order == "" {
		c.Order = Shuffled
	}
	return c
}

// For returns the settings for a tool call by name. It reports false when
// fillers are off for that tool or there are no phrases.
func (c Config) For(tool string) (Settings, bool) {
	c = c.Defaults()
	s := Settings{Lines: c.Lines, Order: c.Order, First: time.Duration(c.First), Every: time.Duration(c.Every), Max: c.Max,
		KeepAlive: time.Duration(c.KeepAlive)}
	if t, ok := c.PerTool[tool]; ok {
		if t.Off {
			return Settings{}, false
		}
		if len(t.Lines) > 0 {
			s.Lines = t.Lines
		}
		if t.Order != "" {
			s.Order = t.Order
		}
		if t.First != 0 {
			s.First = time.Duration(t.First)
		}
		if t.Every != 0 {
			s.Every = time.Duration(t.Every)
		}
		if t.Max != 0 {
			s.Max = t.Max
		}
		if t.KeepAlive != 0 {
			s.KeepAlive = time.Duration(t.KeepAlive)
		}
	}
	if len(s.Lines) == 0 || s.Max <= 0 {
		return Settings{}, false
	}
	return s, true
}

// Validate checks the config and names the key at fault.
func (c Config) Validate() error {
	if err := check("", c.Lines, c.Order, c.First, c.Every, c.KeepAlive, c.Max, c.Defaults().Every); err != nil {
		return err
	}
	for name, t := range c.PerTool {
		if strings.TrimSpace(name) == "" {
			return errors.New("fillers: per_tool: empty tool name")
		}
		every := t.Every
		if every == 0 {
			every = c.Defaults().Every
		}
		max := t.Max
		if max == 0 {
			max = c.Defaults().Max
		}
		if err := check("per_tool."+name+".", t.Lines, t.Order, t.First, t.Every, t.KeepAlive, t.Max, every); err != nil {
			return err
		}
		if max > 1 && every <= 0 {
			return fmt.Errorf("fillers: per_tool.%s.every: must be above zero when max is above 1", name)
		}
	}
	return nil
}

func check(prefix string, lines []string, order Order, first, every, keepAlive Duration, max int, effEvery Duration) error {
	for i, l := range lines {
		t := strings.TrimSpace(l)
		if t == "" {
			return fmt.Errorf("fillers: %slines[%d]: empty phrase", prefix, i)
		}
		if strings.HasSuffix(t, "?") {
			return fmt.Errorf("fillers: %slines[%d]: %q ends in a question mark; a filler must not ask the caller anything", prefix, i, l)
		}
	}
	switch order {
	case "", Shuffled, InOrder:
	default:
		return fmt.Errorf("fillers: %sorder: %q is not %q or %q", prefix, order, Shuffled, InOrder)
	}
	if first < 0 {
		return fmt.Errorf("fillers: %sfirst: negative", prefix)
	}
	if every < 0 {
		return fmt.Errorf("fillers: %severy: negative", prefix)
	}
	if keepAlive < 0 {
		return fmt.Errorf("fillers: %skeep_alive: negative", prefix)
	}
	if max < 0 {
		return fmt.Errorf("fillers: %smax: negative", prefix)
	}
	if max > 1 && effEvery <= 0 {
		return fmt.Errorf("fillers: %severy: must be above zero when max is above 1", prefix)
	}
	return nil
}

// Parse reads a config from YAML or JSON (JSON is valid YAML) and validates
// it. Unknown keys are an error.
func Parse(data []byte) (Config, error) {
	var c Config
	if err := yaml.UnmarshalStrict(data, &c); err != nil {
		return Config{}, fmt.Errorf("fillers: %w", err)
	}
	return c, c.Validate()
}

// ParseJSON reads a config from JSON only and validates it. Unknown keys
// are an error.
func ParseJSON(data []byte) (Config, error) {
	var c Config
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&c); err != nil {
		return Config{}, fmt.Errorf("fillers: %w", err)
	}
	return c, c.Validate()
}

// Load reads a config file: YAML for .yaml and .yml, JSON otherwise.
func Load(path string) (Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("fillers: %w", err)
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".yaml", ".yml":
		c, err := Parse(data)
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", path, err)
		}
		return c, nil
	default:
		c, err := ParseJSON(data)
		if err != nil {
			return Config{}, fmt.Errorf("%s: %w", path, err)
		}
		return c, nil
	}
}

// Duration is a time.Duration written in config files as a Go duration
// string such as "2.5s" or "750ms". A bare number is read as seconds.
type Duration time.Duration

// String formats d like time.Duration.
func (d Duration) String() string { return time.Duration(d).String() }

// MarshalText writes d as a duration string.
func (d Duration) MarshalText() ([]byte, error) { return []byte(d.String()), nil }

// UnmarshalText reads a duration string.
func (d *Duration) UnmarshalText(b []byte) error {
	v, err := time.ParseDuration(strings.TrimSpace(string(b)))
	if err != nil {
		return fmt.Errorf("duration %q: want a value like \"2.5s\"", b)
	}
	*d = Duration(v)
	return nil
}

// MarshalJSON writes d as a JSON string.
func (d Duration) MarshalJSON() ([]byte, error) { return json.Marshal(d.String()) }

// UnmarshalJSON reads a duration string, or a number of seconds.
func (d *Duration) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		return d.UnmarshalText([]byte(s))
	}
	var secs float64
	if err := json.Unmarshal(b, &secs); err != nil {
		return fmt.Errorf("duration %s: want a value like \"2.5s\"", b)
	}
	*d = Duration(secs * float64(time.Second))
	return nil
}
