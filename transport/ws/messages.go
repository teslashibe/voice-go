package ws

import (
	"bytes"
	"encoding/json"
	"strings"
)

// Control message types the phone sends.
const (
	ControlStart         = "start"          // the conversation begins; audio before it is ignored
	ControlPause         = "pause"          // stop listening until resume; audio meanwhile is dropped
	ControlResume        = "resume"         // listen again
	ControlDone          = "done"           // the person ended the conversation
	ControlClientTimings = "client_timings" // the phone's own timings of a turn
)

// Control is one control message from the phone.
type Control struct {
	// Type is one of the Control constants.
	Type string
	// Epoch is the line's epoch once the message was handled. A start
	// moves it on, as Clear does.
	Epoch int64
	// Timings is set for client_timings.
	Timings *ClientTimings
	// Raw is the message as the phone sent it, for fields an app adds of
	// its own, such as what a start is about. For a bare word ("pause")
	// it is that word.
	Raw []byte
}

// ClientTimings is what the phone measured of a turn, in whole
// milliseconds. A value the phone couldn't measure is nil. Each value the
// phone sends is between 0 and maxClientMS (reconnects between 0 and
// maxReconnects); a message with one outside that is ignored.
type ClientTimings struct {
	// TurnID names the turn, if the app gave turns ids of its own.
	TurnID string `json:"turn_id,omitempty"`
	// ListenMS is how long the phone listened before the turn ended.
	ListenMS *int64 `json:"listen_ms,omitempty"`
	// WaitMS is from the end of the person's speech to the first reply
	// audio playing.
	WaitMS *int64 `json:"wait_ms,omitempty"`
	// FirstReplyMS is from the end of the person's speech to the first
	// speaking message.
	FirstReplyMS *int64 `json:"first_reply_ms,omitempty"`
	// NetworkMS is the phone's own estimate of the network round trip.
	NetworkMS *int64 `json:"network_ms,omitempty"`
	// Reconnects is how many times the phone reconnected during the turn.
	Reconnects *int64 `json:"reconnects,omitempty"`
}

const (
	maxClientMS   = int64(60 * 60 * 1000) // an hour: anything longer is a clock gone wrong
	maxReconnects = int64(1000)
)

func (t *ClientTimings) valid() bool {
	for _, v := range []*int64{t.ListenMS, t.WaitMS, t.FirstReplyMS, t.NetworkMS} {
		if v != nil && (*v < 0 || *v > maxClientMS) {
			return false
		}
	}
	return t.Reconnects == nil || (*t.Reconnects >= 0 && *t.Reconnects <= maxReconnects)
}

// parseControl reads one text message from the phone. It reports false for
// anything that isn't a known control: bad JSON, no type, an unknown type,
// or timings out of range.
func parseControl(data []byte) (Control, bool) {
	text := bytes.TrimSpace(data)
	var kind string
	var timings *ClientTimings
	if len(text) > 0 && text[0] == '{' {
		var m struct {
			Type string `json:"type"`
			ClientTimings
		}
		if err := json.Unmarshal(text, &m); err != nil {
			return Control{}, false
		}
		kind = m.Type
		t := m.ClientTimings
		timings = &t
	} else {
		kind = string(text)
	}
	kind = strings.ToLower(strings.TrimSpace(kind))
	c := Control{Type: kind, Raw: append([]byte(nil), data...)}
	switch kind {
	case ControlStart, ControlPause, ControlResume, ControlDone:
		return c, true
	case ControlClientTimings:
		if timings == nil || !timings.valid() {
			return Control{}, false
		}
		c.Timings = timings
		return c, true
	}
	return Control{}, false
}

// Server message types.
const (
	msgReady     = "ready"
	msgListening = "listening"
	msgHeard     = "heard"
	msgSpeaking  = "speaking"
	msgStop      = "stop"
	msgPaused    = "paused"
	msgNotice    = "notice"
	msgSent      = "sent"
	msgEnded     = "ended"
)

type bareMessage struct {
	Type string `json:"type"`
}

type textMessage struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type readyMessage struct {
	Type string `json:"type"`
	Name string `json:"name"`
}
