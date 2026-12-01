package ws

import "time"

// WebSocket message types, with the numbers RFC 6455 gives them (the same
// constants fasthttp/websocket and gorilla/websocket export).
const (
	TextMessage   = 1
	BinaryMessage = 2
	CloseMessage  = 8
	PingMessage   = 9
)

// Conn is the WebSocket a Line runs on. *websocket.Conn from
// github.com/fasthttp/websocket, Fiber v3's contrib/v3/websocket, or any
// gorilla-compatible library satisfies it.
//
// The line reads from one goroutine and serializes its own writes, so a
// conn that allows one reader and one writer at a time is enough.
type Conn interface {
	ReadMessage() (messageType int, data []byte, err error)
	WriteMessage(messageType int, data []byte) error
	Close() error
}

// The optional parts of a conn. A Line uses each one its Conn has.
type (
	// ReadDeadliner lets the line give up on a phone that has gone silent.
	ReadDeadliner interface {
		SetReadDeadline(t time.Time) error
	}

	// PongHandlerSetter lets a pong push the read deadline back, so a
	// phone that sends nothing but answers pings stays connected.
	PongHandlerSetter interface {
		SetPongHandler(h func(appData string) error)
	}

	// ReadLimiter caps the size of one message from the phone.
	ReadLimiter interface {
		SetReadLimit(limit int64)
	}

	// WriteDeadliner bounds how long one write may block.
	WriteDeadliner interface {
		SetWriteDeadline(t time.Time) error
	}

	// Pinger sends control frames: pings, and the close frame on hangup.
	// It may be called while another write is in progress, as gorilla's
	// WriteControl may.
	Pinger interface {
		WriteControl(messageType int, data []byte, deadline time.Time) error
	}
)

// Clock is the time a Line paces reply audio and reports marks by. Tests
// pass a fake one; nil means the system clock.
type Clock interface {
	Now() time.Time
	// After sends the time on the channel once d has passed.
	After(d time.Duration) <-chan time.Time
}

type systemClock struct{}

func (systemClock) Now() time.Time                         { return time.Now() }
func (systemClock) After(d time.Duration) <-chan time.Time { return time.After(d) }
