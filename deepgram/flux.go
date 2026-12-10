package deepgram

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/stt"
)

// Flux model names.
const (
	FluxEnglish      = "flux-general-en"
	FluxMultilingual = "flux-general-multi"
)

// Flux defaults. The end-of-turn ones are Deepgram's own.
const (
	DefaultEOTThreshold = 0.7
	DefaultEOTTimeout   = 5 * time.Second
	// DefaultFluxChunk is the audio sent per WebSocket message. Deepgram
	// recommends 80 ms.
	DefaultFluxChunk       = 80 * time.Millisecond
	DefaultFluxDialTimeout = 3 * time.Second
	// DefaultFluxStallAfter is how long Flux may say nothing in the middle
	// of a turn, while audio is still being sent, before the stream is
	// called stalled. Flux documents an update about every 0.25 s of audio.
	DefaultFluxStallAfter = 2 * time.Second
	DefaultFluxPingEvery  = 5 * time.Second
	// DefaultFluxReconnects is how many times in a row a connection may
	// fail before the stream gives up for the rest of the call.
	DefaultFluxReconnects = 3
	DefaultFluxBackoff    = 250 * time.Millisecond
	DefaultFluxCloseWait  = 300 * time.Millisecond
)

// fluxSteady is how long a connection must last for an earlier run of
// failures to be forgotten.
const fluxSteady = 10 * time.Second

// fluxMaxBuffered is how much unsent audio a connection may hold before it
// is called stalled.
const fluxMaxBuffered = 5 * time.Second

// ErrFluxStalled means Flux stopped answering on an open connection.
var ErrFluxStalled = errors.New("deepgram: flux stalled")

// ErrFluxRefused means Flux refused the connection for a reason another
// attempt will not change: the key, or the request's parameters.
var ErrFluxRefused = errors.New("deepgram: flux refused the connection")

// Flux is Deepgram's streaming recognizer with end-of-turn detection, over
// a WebSocket to /v2/listen. One Flux serves any number of calls; each
// OpenStream is one call's connection.
//
// Audio at 8 kHz is sent as μ-law, the telephone line's own encoding, so
// nothing is resampled; other rates are sent as 16-bit linear PCM. A
// connection that fails or stalls is reported as stt.StreamDown and dialled
// again with a doubling pause, Reconnects times in a row at most; audio
// written meanwhile is dropped, so the turn under way has to be ended and
// transcribed by other means (a session uses its silence rule and batch
// recognizer).
type Flux struct {
	// APIKey is sent as "Authorization: Token <key>" and nowhere else.
	APIKey Key
	// BaseURL is the API's base, DefaultBaseURL when empty. http and https
	// bases are dialled as ws and wss.
	BaseURL string
	// Model is FluxEnglish when empty. FluxMultilingual also takes
	// LanguageHints.
	Model string
	// EOTThreshold is the confidence at which Flux ends a turn, 0.5 to 1.
	// Zero uses DefaultEOTThreshold (0.7).
	EOTThreshold float64
	// EOTTimeout ends a turn after this much silence whatever the
	// confidence, 500 ms to 60 s. Zero uses DefaultEOTTimeout (5 s).
	EOTTimeout time.Duration
	// EagerEOTThreshold, when above zero, asks for early ends of turn at
	// this lower confidence, 0.3 to 0.9 and no higher than EOTThreshold:
	// stt.StreamEarlyEndOfTurn, then stt.StreamEndOfTurn or
	// stt.StreamTurnResumed. Zero asks for none.
	EagerEOTThreshold float64
	// KeyTerms are names and terms to listen for, MaxKeyTerms at most.
	KeyTerms []string
	// LanguageHints bias FluxMultilingual toward these language codes.
	LanguageHints []string

	// Chunk is the audio sent per message. Zero uses DefaultFluxChunk.
	Chunk time.Duration
	// DialTimeout bounds connecting and Flux's first message.
	DialTimeout time.Duration
	// StallAfter is how long Flux may be silent mid-turn before the
	// connection is given up. Zero uses DefaultFluxStallAfter; negative
	// turns the check off.
	StallAfter time.Duration
	// PingEvery is how often the connection is pinged. A connection that
	// answers nothing for two pings is given up.
	PingEvery time.Duration
	// Reconnects is how many connections in a row may fail before the
	// stream gives up. Zero uses DefaultFluxReconnects; negative never
	// reconnects.
	Reconnects int
	// Backoff is the pause before the first reconnect; it doubles each time.
	Backoff time.Duration
	// CloseWait is how long Close waits for Flux to hang up after it is told
	// the audio is over.
	CloseWait time.Duration
}

var _ stt.StreamingTranscriber = (*Flux)(nil)

// Source is the name Flux's transcripts carry in stt.Transcript.Source.
func (f *Flux) Source() string { return "deepgram-" + f.model() }

func (f *Flux) model() string {
	if f.Model == "" {
		return FluxEnglish
	}
	return f.Model
}

// Validate checks the settings without connecting.
func (f *Flux) Validate() error {
	_, err := f.listenURL(8000)
	if err == nil && f.APIKey == "" {
		err = ErrNoKey
	}
	return err
}

// listenURL builds the connection URL for audio at rate.
func (f *Flux) listenURL(rate int) (string, error) {
	u, err := baseURL(f.BaseURL, "wss")
	if err != nil {
		return "", err
	}
	model := f.model()
	if !strings.HasPrefix(model, "flux-") {
		return "", fmt.Errorf("deepgram: %q is not a Flux model", model)
	}
	eot := f.EOTThreshold
	if eot == 0 {
		eot = DefaultEOTThreshold
	}
	if eot < 0.5 || eot > 1 {
		return "", errors.New("deepgram: EOTThreshold must be between 0.5 and 1")
	}
	timeout := f.EOTTimeout
	if timeout == 0 {
		timeout = DefaultEOTTimeout
	}
	if timeout < 500*time.Millisecond || timeout > 60*time.Second {
		return "", errors.New("deepgram: EOTTimeout must be between 500 ms and 60 s")
	}
	if e := f.EagerEOTThreshold; e != 0 && (e < 0.3 || e > 0.9 || e > eot) {
		return "", errors.New("deepgram: EagerEOTThreshold must be between 0.3 and 0.9 and no higher than EOTThreshold")
	}
	terms, err := keyTerms(f.KeyTerms)
	if err != nil {
		return "", err
	}
	if len(f.LanguageHints) > 0 && model != FluxMultilingual {
		return "", fmt.Errorf("deepgram: language hints need %s", FluxMultilingual)
	}
	q := url.Values{}
	q.Set("model", model)
	switch rate {
	case 8000:
		q.Set("encoding", "mulaw")
	case 16000, 24000, 44100, 48000:
		q.Set("encoding", "linear16")
	default:
		return "", fmt.Errorf("deepgram: flux takes 8, 16, 24, 44.1 or 48 kHz audio, not %d Hz", rate)
	}
	q.Set("sample_rate", strconv.Itoa(rate))
	q.Set("eot_threshold", formatFloat(eot))
	q.Set("eot_timeout_ms", strconv.FormatInt(timeout.Milliseconds(), 10))
	if f.EagerEOTThreshold > 0 {
		q.Set("eager_eot_threshold", formatFloat(f.EagerEOTThreshold))
	}
	for _, t := range terms {
		q.Add("keyterm", t)
	}
	for _, h := range f.LanguageHints {
		if h = strings.TrimSpace(h); h != "" {
			q.Add("language_hint", h)
		}
	}
	listenPrivacy(q)
	u.Path += "/v2/listen"
	u.RawQuery = q.Encode()
	return u.String(), nil
}

// OpenStream starts one call's stream. It returns at once; the stream
// reports stt.StreamUp when Flux is listening.
func (f *Flux) OpenStream(ctx context.Context, cfg stt.StreamConfig) (stt.Stream, error) {
	if f.APIKey == "" {
		return nil, ErrNoKey
	}
	target, err := f.listenURL(cfg.SampleRate)
	if err != nil {
		return nil, err
	}
	pick := func(d, def time.Duration) time.Duration {
		if d == 0 {
			return def
		}
		return d
	}
	ctx, cancel := context.WithCancel(ctx)
	s := &fluxStream{
		url: target, key: f.APIKey, source: f.Source(), rate: cfg.SampleRate, mulaw: cfg.SampleRate == 8000,
		chunk:      pick(f.Chunk, DefaultFluxChunk),
		dialWait:   pick(f.DialTimeout, DefaultFluxDialTimeout),
		stallAfter: pick(f.StallAfter, DefaultFluxStallAfter),
		pingEvery:  pick(f.PingEvery, DefaultFluxPingEvery),
		backoff:    pick(f.Backoff, DefaultFluxBackoff),
		closeWait:  pick(f.CloseWait, DefaultFluxCloseWait),
		reconnects: f.Reconnects,
		ctx:        ctx, cancel: cancel,
		events: make(chan stt.StreamEvent, 64),
		wake:   make(chan struct{}, 1),
		stop:   make(chan struct{}),
		done:   make(chan struct{}),
	}
	if s.reconnects == 0 {
		s.reconnects = DefaultFluxReconnects
	}
	s.dialCtx, s.dialStop = context.WithCancel(ctx)
	go s.run()
	return s, nil
}

type fluxStream struct {
	url, source string
	key         Key
	rate        int
	mulaw       bool
	chunk       time.Duration
	dialWait    time.Duration
	stallAfter  time.Duration
	pingEvery   time.Duration
	backoff     time.Duration
	closeWait   time.Duration
	reconnects  int

	ctx      context.Context
	cancel   context.CancelFunc
	dialCtx  context.Context // ends when the stream is closed, so Close never waits on a dial
	dialStop context.CancelFunc
	events   chan stt.StreamEvent
	wake     chan struct{}
	stop     chan struct{} // closed by Close
	stopOnce sync.Once
	done     chan struct{}

	mu    sync.Mutex
	live  bool   // a connection is taking audio
	buf   []byte // encoded audio not yet sent on it
	total int64  // samples written since the stream opened
	base  int64  // samples written before the live connection's first

	lastMsg   atomic.Int64 // unix nanoseconds of Flux's last message
	lastAlive atomic.Int64 // of its last message or pong
	lastSent  atomic.Int64 // of the last audio sent
	inTurn    atomic.Bool
	nextTurn  atomic.Int64 // the Turn the next connection's turn 0 gets
	cameUp    atomic.Bool  // the connection reported StreamUp

	connMu sync.Mutex
	conn   *websocket.Conn // the connection being served, for Close
}

func (s *fluxStream) Events() <-chan stt.StreamEvent { return s.events }

func (s *fluxStream) Write(pcm []int16) error {
	select {
	case <-s.stop:
		return errors.New("deepgram: stream closed")
	default:
	}
	s.mu.Lock()
	s.total += int64(len(pcm))
	if s.live {
		if s.mulaw {
			s.buf = append(s.buf, audio.MuLawEncode(pcm)...)
		} else {
			for _, v := range pcm {
				s.buf = binary.LittleEndian.AppendUint16(s.buf, uint16(v))
			}
		}
	}
	s.mu.Unlock()
	select {
	case s.wake <- struct{}{}:
	default:
	}
	return nil
}

// Close tells Flux the audio is over, closes the connection and waits for
// the stream to stop.
func (s *fluxStream) Close() error {
	s.stopOnce.Do(func() { close(s.stop) })
	s.dialStop()
	// A write blocked on a peer that has stopped reading would hold the
	// close up for its own deadline; the hang-up has only CloseWait.
	s.connMu.Lock()
	if s.conn != nil {
		_ = s.conn.UnderlyingConn().SetWriteDeadline(time.Now().Add(s.closeWait))
	}
	s.connMu.Unlock()
	<-s.done
	return nil
}

func (s *fluxStream) stopped() bool {
	select {
	case <-s.stop:
		return true
	case <-s.ctx.Done():
		return true
	default:
		return false
	}
}

func (s *fluxStream) emit(e stt.StreamEvent) {
	e.Source = s.source
	select {
	case s.events <- e:
	case <-s.stop:
	case <-s.ctx.Done():
	}
}

// run dials, serves and redials until the stream is closed or gives up.
func (s *fluxStream) run() {
	defer close(s.done)
	defer close(s.events)
	defer s.cancel()
	defer s.dialStop()
	fails, pause, reported := 0, s.backoff, false
	for !s.stopped() {
		started := time.Now()
		conn, err := s.dial()
		if err == nil {
			err = s.serve(conn)
			if s.stopped() {
				return
			}
			if time.Since(started) >= fluxSteady {
				fails, pause = 0, s.backoff
			}
			if s.cameUp.Swap(false) {
				reported = false // it was up: this outage is new
			}
		}
		fails++
		final := errors.Is(err, ErrFluxRefused) || s.reconnects < 0 || fails > s.reconnects
		if !reported || final {
			s.emit(stt.StreamEvent{Kind: stt.StreamDown, Err: err, Final: final})
			reported = true
		}
		if final {
			return
		}
		t := time.NewTimer(pause)
		select {
		case <-t.C:
		case <-s.stop:
			t.Stop()
			return
		case <-s.ctx.Done():
			t.Stop()
			return
		}
		pause = min(2*pause, 5*time.Second)
	}
}

func (s *fluxStream) dial() (*websocket.Conn, error) {
	d := websocket.Dialer{HandshakeTimeout: s.dialWait}
	h := http.Header{}
	authorize(h, s.key)
	conn, resp, err := d.DialContext(s.dialCtx, s.url, h)
	if resp != nil && resp.Body != nil {
		resp.Body.Close()
	}
	if err == nil {
		return conn, nil
	}
	if resp != nil {
		// Only the status is kept: the body is Deepgram's prose.
		switch code := resp.StatusCode; {
		case code == http.StatusBadRequest || code == http.StatusUnauthorized || code == http.StatusForbidden ||
			code == http.StatusPaymentRequired || code == http.StatusNotFound:
			return nil, fmt.Errorf("%w: status %d", ErrFluxRefused, code)
		default:
			return nil, &StatusError{Code: code}
		}
	}
	if s.dialCtx.Err() != nil {
		return nil, s.dialCtx.Err()
	}
	return nil, errors.New("deepgram: flux connection failed")
}

// fluxMessage is the part of Flux's server messages this client reads.
type fluxMessage struct {
	Type        string    `json:"type"`
	Event       string    `json:"event"`
	TurnIndex   int       `json:"turn_index"`
	WindowStart flexFloat `json:"audio_window_start"`
	WindowEnd   flexFloat `json:"audio_window_end"`
	Transcript  string    `json:"transcript"`
	Words       []struct {
		Start *flexFloat `json:"start"`
	} `json:"words"`
	EndOfTurnConfidence *flexFloat `json:"end_of_turn_confidence"`
	Trigger             string     `json:"trigger"`
	Languages           []string   `json:"languages"`
	Code                string     `json:"code"`
}

// serve runs one connection until it ends. It returns nil only when the
// stream was closed.
func (s *fluxStream) serve(conn *websocket.Conn) error {
	readDone := make(chan struct{})
	defer func() {
		// The reader has stopped before serve returns, so no event of this
		// connection follows the StreamDown that reports its end.
		conn.Close()
		<-readDone
	}()
	s.connMu.Lock()
	s.conn = conn
	s.connMu.Unlock()
	defer func() {
		s.connMu.Lock()
		s.conn = nil
		s.connMu.Unlock()
	}()
	now := time.Now().UnixNano()
	s.lastMsg.Store(now)
	s.lastAlive.Store(now)
	s.lastSent.Store(0)
	s.inTurn.Store(false)
	s.mu.Lock()
	s.live, s.buf, s.base = true, nil, s.total
	base := s.base
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.live, s.buf = false, nil
		s.mu.Unlock()
	}()
	conn.SetPongHandler(func(string) error {
		s.lastAlive.Store(time.Now().UnixNano())
		return nil
	})

	connected := make(chan struct{})
	readErr := make(chan error, 1)
	go func() {
		defer close(readDone)
		readErr <- s.read(conn, base, connected)
	}()

	wait := time.NewTimer(s.dialWait)
	defer wait.Stop()
	select {
	case <-connected:
	case err := <-readErr:
		return err
	case <-wait.C:
		return fmt.Errorf("%w: no first message", ErrFluxStalled)
	case <-s.stop:
		return s.hangUp(conn, readErr)
	case <-s.ctx.Done():
		return s.hangUp(conn, readErr)
	}
	s.cameUp.Store(true)
	s.emit(stt.StreamEvent{Kind: stt.StreamUp})

	per := s.rate * int(s.chunk/time.Millisecond) / 1000
	if !s.mulaw {
		per *= 2
	}
	per = max(per, 2)
	maxBuf := per * int(fluxMaxBuffered/s.chunk)
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	lastPing := time.Now()
	for {
		select {
		case <-s.stop:
			return s.hangUp(conn, readErr)
		case <-s.ctx.Done():
			return s.hangUp(conn, readErr)
		case err := <-readErr:
			return err
		case <-s.wake:
			for {
				s.mu.Lock()
				if len(s.buf) > maxBuf {
					s.mu.Unlock()
					return fmt.Errorf("%w: audio backed up", ErrFluxStalled)
				}
				if len(s.buf) < per {
					s.mu.Unlock()
					break
				}
				out := append([]byte(nil), s.buf[:per]...)
				s.buf = append(s.buf[:0], s.buf[per:]...)
				s.mu.Unlock()
				conn.SetWriteDeadline(time.Now().Add(2 * time.Second))
				if err := conn.WriteMessage(websocket.BinaryMessage, out); err != nil {
					return errors.New("deepgram: flux write failed")
				}
				s.lastSent.Store(time.Now().UnixNano())
			}
		case t := <-tick.C:
			if s.stallAfter > 0 && s.inTurn.Load() {
				last := s.lastMsg.Load()
				if s.lastSent.Load() > last && t.Sub(time.Unix(0, last)) > s.stallAfter {
					return fmt.Errorf("%w: no update for %s in a turn", ErrFluxStalled, s.stallAfter)
				}
			}
			if t.Sub(time.Unix(0, s.lastAlive.Load())) > 2*s.pingEvery+time.Second {
				return fmt.Errorf("%w: no answer to pings", ErrFluxStalled)
			}
			if t.Sub(lastPing) >= s.pingEvery {
				lastPing = t
				if err := conn.WriteControl(websocket.PingMessage, nil, t.Add(2*time.Second)); err != nil {
					return errors.New("deepgram: flux write failed")
				}
			}
		}
	}
}

// hangUp ends a connection cleanly: CloseStream, a close frame, a short
// wait for Flux to hang up.
func (s *fluxStream) hangUp(conn *websocket.Conn, readErr <-chan error) error {
	deadline := time.Now().Add(s.closeWait)
	conn.SetWriteDeadline(deadline)
	_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"CloseStream"}`))
	_ = conn.WriteControl(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""), deadline)
	t := time.NewTimer(s.closeWait)
	defer t.Stop()
	select {
	case <-readErr:
	case <-t.C:
	}
	return nil
}

// read turns Flux's messages into events until the connection ends.
func (s *fluxStream) read(conn *websocket.Conn, base int64, connected chan<- struct{}) error {
	turnBase, up := int(s.nextTurn.Load()), false
	at := func(sec flexFloat) time.Duration {
		return time.Duration(base)*time.Second/time.Duration(s.rate) + time.Duration(float64(sec)*float64(time.Second))
	}
	for {
		kind, raw, err := conn.ReadMessage()
		if err != nil {
			if s.stopped() {
				return nil
			}
			return errors.New("deepgram: flux connection lost")
		}
		now := time.Now().UnixNano()
		s.lastAlive.Store(now)
		if kind != websocket.TextMessage {
			continue
		}
		s.lastMsg.Store(now)
		var m fluxMessage
		if json.Unmarshal(raw, &m) != nil {
			continue // not a message this client knows
		}
		switch m.Type {
		case "Connected":
			if !up {
				up = true
				close(connected)
			}
		case "Error":
			// The description is Deepgram's prose; the code is enough.
			code := m.Code
			if code == "" {
				code = "unknown"
			}
			return fmt.Errorf("deepgram: flux error %s", sanitizeCode(code))
		case "TurnInfo":
			if !up { // Flux always greets first; without it the offsets have no start
				continue
			}
			e := stt.StreamEvent{Turn: turnBase + m.TurnIndex, Text: strings.TrimSpace(m.Transcript),
				Start: at(m.WindowStart), End: at(m.WindowEnd), Trigger: m.Trigger}
			if len(m.Words) > 0 && m.Words[0].Start != nil {
				e.Start = at(*m.Words[0].Start)
			}
			if len(m.Languages) > 0 {
				e.Language = m.Languages[0]
			}
			if m.EndOfTurnConfidence != nil {
				c := float64(*m.EndOfTurnConfidence)
				e.EndConfidence = &c
			}
			if next := int64(e.Turn + 1); next > s.nextTurn.Load() {
				s.nextTurn.Store(next)
			}
			switch m.Event {
			case "StartOfTurn":
				e.Kind = stt.StreamStartOfTurn
				s.inTurn.Store(true)
			case "Update":
				if e.Text == "" {
					continue // between turns, or nothing heard yet
				}
				e.Kind = stt.StreamPartial
			case "EagerEndOfTurn":
				e.Kind = stt.StreamEarlyEndOfTurn
			case "TurnResumed":
				e.Kind = stt.StreamTurnResumed
			case "EndOfTurn":
				e.Kind = stt.StreamEndOfTurn
				s.inTurn.Store(false)
			default:
				continue
			}
			s.emit(e)
		}
	}
}

// sanitizeCode keeps an error code to the SCREAMING_SNAKE_CASE Deepgram
// documents, so nothing else a server sent can ride along in an error.
func sanitizeCode(code string) string {
	var b strings.Builder
	for _, r := range code {
		if b.Len() >= 64 {
			break
		}
		if r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '_' {
			b.WriteRune(r)
		}
	}
	if b.Len() == 0 {
		return "unknown"
	}
	return b.String()
}
