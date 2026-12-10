package plivo

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// inEvent is any JSON event Plivo sends on the stream. Only the fields for
// the event's type are set.
type inEvent struct {
	Event        string          `json:"event"`
	StreamID     string          `json:"streamId"`
	Start        *startBody      `json:"start"`
	Media        *mediaBody      `json:"media"`
	DTMF         *dtmfBody       `json:"dtmf"`
	Name         string          `json:"name"`
	ExtraHeaders json.RawMessage `json:"extra_headers"`
}

type startBody struct {
	CallID       string          `json:"callId"`
	StreamID     string          `json:"streamId"`
	AccountID    string          `json:"accountId"`
	Tracks       []string        `json:"tracks"`
	MediaFormat  mediaFormat     `json:"mediaFormat"`
	ExtraHeaders json.RawMessage `json:"extra_headers"`
}

type mediaFormat struct {
	Encoding   string  `json:"encoding"`
	SampleRate flexInt `json:"sampleRate"`
}

type mediaBody struct {
	Track   string `json:"track"`
	Payload string `json:"payload"`
}

type dtmfBody struct {
	Digit string `json:"digit"`
}

// flexInt reads a JSON number or a number in a string. Plivo's docs show
// sampleRate both ways.
type flexInt int

func (f *flexInt) UnmarshalJSON(b []byte) error {
	s := strings.Trim(string(bytes.TrimSpace(b)), `"`)
	if s == "" || s == "null" {
		*f = 0
		return nil
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return err
	}
	*f = flexInt(n)
	return nil
}

// Outbound messages.

type playAudioMsg struct {
	Event    string    `json:"event"`
	StreamID string    `json:"streamId,omitempty"`
	Media    playMedia `json:"media"`
}

type playMedia struct {
	ContentType string `json:"contentType"`
	SampleRate  int    `json:"sampleRate"`
	Payload     string `json:"payload"`
}

type streamMsg struct {
	Event    string `json:"event"`
	StreamID string `json:"streamId"`
	Name     string `json:"name,omitempty"`
}

type dtmfMsg struct {
	Event string `json:"event"`
	DTMF  string `json:"dtmf"`
}

// extraHeadersFrom reads extra_headers whether Plivo sends it as a
// "k=v;k=v" string, a JSON object, or a JSON object encoded as a string.
func extraHeadersFrom(raw json.RawMessage) (string, map[string]string) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return "", map[string]string{}
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if !strings.HasPrefix(strings.TrimSpace(s), "{") {
			return s, ParseExtraHeaders(s)
		}
		// Some provider start events JSON-encode the object inside the
		// extra_headers string. Decode that one object layer as well.
		raw = json.RawMessage(s)
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err == nil {
		m := make(map[string]string, len(obj))
		for k, v := range obj {
			switch v := v.(type) {
			case string:
				m[k] = v
			default:
				b, _ := json.Marshal(v)
				m[k] = string(b)
			}
		}
		return string(raw), m
	}
	return string(raw), map[string]string{}
}
