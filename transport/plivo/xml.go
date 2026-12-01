package plivo

import (
	"encoding/xml"
	"errors"
	"fmt"
	"net/url"
	"sort"
	"strings"
)

// Verb is one element in a Response: *Stream, *Dial, *Hangup, *Wait,
// *Redirect or *Speak.
type Verb interface{ plivoVerb() }

// Response is a Plivo XML document. Marshal it with Response.XML, which
// checks it first.
type Response struct {
	XMLName xml.Name `xml:"Response"`
	Verbs   []Verb
}

// Stream opens a WebSocket audio stream for the call.
type Stream struct {
	XMLName xml.Name `xml:"Stream"`

	// Bidirectional lets the server send audio back. Default false.
	Bidirectional bool `xml:"bidirectional,attr,omitempty"`
	// AudioTrack is "inbound" (default), "outbound" or "both". A
	// bidirectional stream allows only inbound.
	AudioTrack string `xml:"audioTrack,attr,omitempty"`
	// StreamTimeout is the most seconds the stream may run. Default 86400.
	StreamTimeout int `xml:"streamTimeout,attr,omitempty"`
	// ContentType is "audio/x-l16;rate=8000" (Plivo's default),
	// "audio/x-l16;rate=16000" or "audio/x-mulaw;rate=8000". Line supports
	// only ContentTypeMuLaw.
	ContentType string `xml:"contentType,attr,omitempty"`
	// KeepCallAlive keeps the call on the stream; the next element runs
	// after the stream disconnects.
	KeepCallAlive bool `xml:"keepCallAlive,attr,omitempty"`
	// ExtraHeaders reaches the server in the start event. Build it with
	// FormatExtraHeaders.
	ExtraHeaders         string `xml:"extraHeaders,attr,omitempty"`
	StatusCallbackURL    string `xml:"statusCallbackUrl,attr,omitempty"`
	StatusCallbackMethod string `xml:"statusCallbackMethod,attr,omitempty"`
	// NoiseCancellation turns on Plivo's noise reduction. Default false.
	NoiseCancellation bool `xml:"noiseCancellation,attr,omitempty"`
	// NoiseCancellationLevel is 60 to 100; Plivo's default is 85.
	NoiseCancellationLevel int `xml:"noiseCancellationLevel,attr,omitempty"`

	// URL is the ws:// or wss:// address Plivo connects to.
	URL string `xml:",chardata"`
}

// Dial connects the caller to one or more numbers or SIP users.
type Dial struct {
	XMLName  xml.Name `xml:"Dial"`
	CallerID string   `xml:"callerId,attr,omitempty"`
	// Timeout is seconds to wait for an answer. Plivo's default is 30.
	Timeout int `xml:"timeout,attr,omitempty"`
	// Action receives DialStatus and related values when the dial ends.
	Action      string `xml:"action,attr,omitempty"`
	Method      string `xml:"method,attr,omitempty"`
	CallbackURL string `xml:"callbackUrl,attr,omitempty"`
	// Redirect, when set false, stops Plivo from fetching new XML from
	// Action. Nil leaves Plivo's default.
	Redirect *bool `xml:"redirect,attr,omitempty"`

	Targets []DialTarget
}

// DialTarget is a *Number or a *User inside a Dial.
type DialTarget interface{ plivoDialTarget() }

// Number is a phone number to dial.
type Number struct {
	XMLName xml.Name `xml:"Number"`
	Number  string   `xml:",chardata"`
}

// User is a SIP endpoint to dial, such as "sip:alice@example.com".
type User struct {
	XMLName xml.Name `xml:"User"`
	URI     string   `xml:",chardata"`
}

// DialStatus values Plivo posts to a Dial's action URL.
const (
	DialCompleted = "completed"
	DialBusy      = "busy"
	DialFailed    = "failed"
	DialCancel    = "cancel"
	DialTimeout   = "timeout"
	DialNoAnswer  = "no-answer"
)

// Hangup ends the call.
type Hangup struct {
	XMLName xml.Name `xml:"Hangup"`
	// Reason is empty, "rejected" or "busy".
	Reason string `xml:"reason,attr,omitempty"`
	// Schedule hangs up this many seconds later instead of now.
	Schedule int `xml:"schedule,attr,omitempty"`
}

// Wait pauses the call.
type Wait struct {
	XMLName xml.Name `xml:"Wait"`
	Length  int      `xml:"length,attr,omitempty"`
	Silence bool     `xml:"silence,attr,omitempty"`
	Beep    bool     `xml:"beep,attr,omitempty"`
}

// Redirect moves the call to the XML at URL.
type Redirect struct {
	XMLName xml.Name `xml:"Redirect"`
	Method  string   `xml:"method,attr,omitempty"`
	URL     string   `xml:",chardata"`
}

// Speak reads text to the caller with Plivo's text-to-speech.
type Speak struct {
	XMLName  xml.Name `xml:"Speak"`
	Voice    string   `xml:"voice,attr,omitempty"`
	Language string   `xml:"language,attr,omitempty"`
	Loop     int      `xml:"loop,attr,omitempty"`
	Text     string   `xml:",chardata"`
}

func (*Stream) plivoVerb()   {}
func (*Dial) plivoVerb()     {}
func (*Hangup) plivoVerb()   {}
func (*Wait) plivoVerb()     {}
func (*Redirect) plivoVerb() {}
func (*Speak) plivoVerb()    {}

func (*Number) plivoDialTarget() {}
func (*User) plivoDialTarget()   {}

// XML checks r and returns it as a complete XML document.
func (r Response) XML() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	b, err := xml.Marshal(r)
	if err != nil {
		return nil, err
	}
	return append([]byte(xml.Header), b...), nil
}

// Validate checks every element against the rules in Plivo's docs.
func (r Response) Validate() error {
	for i, v := range r.Verbs {
		var err error
		switch v := v.(type) {
		case *Stream:
			err = v.Validate()
		case *Dial:
			err = v.Validate()
		case *Hangup:
			err = v.Validate()
		case *Redirect:
			if v.URL == "" {
				err = errors.New("Redirect needs a URL")
			} else {
				err = checkMethod(v.Method)
			}
		case *Wait:
			if v.Length < 0 {
				err = errors.New("Wait length is negative")
			}
		case *Speak:
			if strings.TrimSpace(v.Text) == "" {
				err = errors.New("Speak needs text")
			}
		case nil:
			err = errors.New("nil element")
		}
		if err != nil {
			return fmt.Errorf("plivo xml: element %d: %w", i, err)
		}
	}
	return nil
}

// Validate checks a Stream's attributes.
func (s *Stream) Validate() error {
	u, err := url.Parse(s.URL)
	if err != nil || (u.Scheme != "ws" && u.Scheme != "wss") || u.Host == "" {
		return fmt.Errorf("Stream URL must be ws:// or wss://, got %q", s.URL)
	}
	switch s.AudioTrack {
	case "", "inbound":
	case "outbound", "both":
		if s.Bidirectional {
			return fmt.Errorf("Stream audioTrack %q is not allowed when bidirectional", s.AudioTrack)
		}
	default:
		return fmt.Errorf("Stream audioTrack %q: want inbound, outbound or both", s.AudioTrack)
	}
	switch s.ContentType {
	case "", "audio/x-l16;rate=8000", "audio/x-l16;rate=16000", ContentTypeMuLaw:
	default:
		return fmt.Errorf("Stream contentType %q is not one Plivo supports", s.ContentType)
	}
	if s.StreamTimeout < 0 {
		return errors.New("Stream streamTimeout is negative")
	}
	if s.NoiseCancellationLevel != 0 && (s.NoiseCancellationLevel < 60 || s.NoiseCancellationLevel > 100) {
		return fmt.Errorf("Stream noiseCancellationLevel %d: want 60 to 100", s.NoiseCancellationLevel)
	}
	if s.ExtraHeaders != "" {
		if err := ValidateExtraHeaders(s.ExtraHeaders); err != nil {
			return err
		}
	}
	return checkMethod(s.StatusCallbackMethod)
}

// Validate checks a Dial and its targets.
func (d *Dial) Validate() error {
	if len(d.Targets) == 0 {
		return errors.New("Dial needs a Number or User")
	}
	for _, t := range d.Targets {
		switch t := t.(type) {
		case *Number:
			if strings.TrimSpace(t.Number) == "" {
				return errors.New("Dial has an empty Number")
			}
		case *User:
			if !strings.HasPrefix(t.URI, "sip:") {
				return fmt.Errorf("Dial User %q must start with sip:", t.URI)
			}
		default:
			return errors.New("Dial target must be *Number or *User")
		}
	}
	if d.Timeout < 0 {
		return errors.New("Dial timeout is negative")
	}
	return checkMethod(d.Method)
}

// Validate checks a Hangup.
func (h *Hangup) Validate() error {
	switch h.Reason {
	case "", "rejected", "busy":
	default:
		return fmt.Errorf("Hangup reason %q: want rejected or busy", h.Reason)
	}
	if h.Schedule < 0 {
		return errors.New("Hangup schedule is negative")
	}
	return nil
}

func checkMethod(m string) error {
	switch m {
	case "", "GET", "POST":
		return nil
	}
	return fmt.Errorf("method %q: want GET or POST", m)
}

// MaxExtraHeaders is the longest extraHeaders value Plivo accepts, in bytes.
const MaxExtraHeaders = 512

// FormatExtraHeaders turns h into a Stream extraHeaders value,
// "key=value;key=value" with keys sorted. Plivo allows only letters and
// digits in keys and values, and 512 bytes in all.
func FormatExtraHeaders(h map[string]string) (string, error) {
	keys := make([]string, 0, len(h))
	for k := range h {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		if k == "" || h[k] == "" || !alnum(k) || !alnum(h[k]) {
			return "", fmt.Errorf("plivo: extraHeaders %q=%q: Plivo allows only letters and digits, and neither may be empty", k, h[k])
		}
		parts = append(parts, k+"="+h[k])
	}
	s := strings.Join(parts, ";")
	if err := ValidateExtraHeaders(s); err != nil {
		return "", err
	}
	return s, nil
}

// ValidateExtraHeaders checks an extraHeaders value: key=value pairs
// separated by ";", letters and digits only, at most 512 bytes.
func ValidateExtraHeaders(s string) error {
	if len(s) > MaxExtraHeaders {
		return fmt.Errorf("plivo: extraHeaders is %d bytes; Plivo allows %d", len(s), MaxExtraHeaders)
	}
	if s == "" {
		return errors.New("plivo: extraHeaders is empty")
	}
	for _, pair := range strings.Split(s, ";") {
		k, v, ok := strings.Cut(pair, "=")
		if !ok || k == "" || v == "" {
			return fmt.Errorf("plivo: extraHeaders pair %q: want key=value", pair)
		}
		if !alnum(k) || !alnum(v) {
			return fmt.Errorf("plivo: extraHeaders pair %q: Plivo allows only letters and digits", pair)
		}
	}
	return nil
}

// ParseExtraHeaders reads "key=value" pairs separated by ";" or ",", as
// Plivo's start event carries them. Spaces around keys and values are
// trimmed; a pair without "=" is skipped.
func ParseExtraHeaders(s string) map[string]string {
	m := map[string]string{}
	for _, pair := range strings.FieldsFunc(s, func(r rune) bool { return r == ';' || r == ',' }) {
		k, v, ok := strings.Cut(pair, "=")
		k = strings.TrimSpace(k)
		if !ok || k == "" {
			continue
		}
		m[k] = strings.TrimSpace(v)
	}
	return m
}

func alnum(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9') {
			return false
		}
	}
	return true
}
