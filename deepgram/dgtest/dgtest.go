// Package dgtest is a fake Deepgram for tests: a local server that speaks
// enough of Flux streaming (/v2/listen), the pre-recorded API (/v1/listen)
// and Flux text to speech (/v2/speak) to replay scripted answers, and that
// records what it was sent. It never contacts Deepgram.
package dgtest

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

// Step is one thing a scripted Flux connection does. Steps run in order;
// each waits until the connection has received At of audio, then Delay of
// real time.
type Step struct {
	// At is how much audio must have arrived on this connection first.
	At time.Duration
	// Delay is real time waited after that audio is in.
	Delay time.Duration

	// Event, when set, sends a TurnInfo message with this event name:
	// StartOfTurn, Update, EagerEndOfTurn, TurnResumed or EndOfTurn.
	Event string
	// Text is the TurnInfo transcript.
	Text string
	// Trigger is the EndOfTurn trigger, "model" when empty.
	Trigger string
	// Confidence is end_of_turn_confidence.
	Confidence float64
	// Start is audio_window_start. Zero uses the At of the turn's first step.
	Start time.Duration

	// Drop closes the TCP connection with no close frame.
	Drop bool
	// Stall stops the script: the connection stays open and keeps reading
	// audio and answering pings, but says nothing more.
	Stall bool
	// Fatal sends an Error message with this code and closes.
	Fatal string
	// Raw sends this text frame as it is.
	Raw string
}

// Start, Update, Eager, Resumed and End build TurnInfo steps.
func Start(at time.Duration, text string) Step  { return Step{At: at, Event: "StartOfTurn", Text: text} }
func Update(at time.Duration, text string) Step { return Step{At: at, Event: "Update", Text: text} }
func Eager(at time.Duration, text string) Step {
	return Step{At: at, Event: "EagerEndOfTurn", Text: text}
}
func Resumed(at time.Duration, text string) Step {
	return Step{At: at, Event: "TurnResumed", Text: text}
}
func End(at time.Duration, text string) Step { return Step{At: at, Event: "EndOfTurn", Text: text} }

// Drop, Stall and Fatal build the failure steps.
func Drop(at time.Duration) Step               { return Step{At: at, Drop: true} }
func Stall(at time.Duration) Step              { return Step{At: at, Stall: true} }
func Fatal(at time.Duration, code string) Step { return Step{At: at, Fatal: code} }

// Conn is what one Flux connection was sent.
type Conn struct {
	Query url.Values
	// Audio is how much audio arrived, by the connection's encoding and rate.
	Audio time.Duration
	// Bytes is the audio's size.
	Bytes int
	// Data is the audio as it arrived, up to its first megabyte.
	Data []byte
	// Texts are the client's text messages, such as {"type":"CloseStream"}.
	Texts []string
	// Pings counts the pings the client sent.
	Pings int
	// CloseFrame is true once the client sent a WebSocket close frame.
	CloseFrame bool
	// Ended is true once the connection is over.
	Ended bool
}

// BatchReply is one scripted answer of the pre-recorded API.
type BatchReply struct {
	// Status is the HTTP status, 200 when zero.
	Status int
	// Text is the transcript.
	Text string
	// Language is reported as the detected language when set.
	Language string
	// Confidence is the transcript's confidence.
	Confidence float64
	// Delay is waited before answering.
	Delay time.Duration
	// Body, when set, is sent instead of the usual JSON.
	Body string
}

// BatchRequest is one pre-recorded request as it arrived.
type BatchRequest struct {
	Query       url.Values
	ContentType string
	Body        []byte
}

// SpeakReply is one scripted answer of text to speech.
type SpeakReply struct {
	// Status is the HTTP status, 200 when zero.
	Status int
	// Audio is how much audio to send, half a second when zero.
	Audio time.Duration
	// FirstByte is waited before the first audio is sent.
	FirstByte time.Duration
	// Chunks is how many pieces the audio is sent in, 4 when zero.
	Chunks int
	// ChunkGap is waited between pieces.
	ChunkGap time.Duration
	// CutAfter, when above zero, drops the connection after that many pieces.
	CutAfter int
	// Odd splits the pieces on odd byte counts, as a network may.
	Odd bool
}

// SpeakRequest is one text-to-speech request as it arrived.
type SpeakRequest struct {
	Query url.Values
	Text  string
}

// Server is the fake. Make one with New and Close it when done.
type Server struct {
	key string
	srv *httptest.Server

	mu       sync.Mutex
	scripts  [][]Step
	conns    []*conn
	refuse   []int // handshake statuses for the next Flux connections
	wrongKey int
	batch    []BatchReply
	batchN   int
	batchReq []BatchRequest
	speak    []SpeakReply
	speakN   int
	speakReq []SpeakRequest
}

// New starts a fake that accepts only key.
func New(key string) *Server {
	s := &Server{key: key}
	mux := http.NewServeMux()
	mux.HandleFunc("/v2/listen", s.listen)
	mux.HandleFunc("/v1/listen", s.prerecorded)
	mux.HandleFunc("/v2/speak", s.speech)
	s.srv = httptest.NewServer(mux)
	return s
}

// URL is the server's base URL, for a client's BaseURL.
func (s *Server) URL() string { return s.srv.URL }

// Close stops the server and drops its connections.
func (s *Server) Close() {
	s.mu.Lock()
	conns := append([]*conn(nil), s.conns...)
	s.mu.Unlock()
	for _, c := range conns {
		c.drop()
	}
	s.srv.CloseClientConnections()
	s.srv.Close()
}

// Script sets what the next Flux connections do: the first connection made
// after the call follows the first script, the second the second, and any
// further ones only greet and listen.
func (s *Server) Script(scripts ...[]Step) {
	s.mu.Lock()
	s.scripts = append(s.scripts[:0], scripts...)
	s.mu.Unlock()
}

// Refuse makes the next Flux connections fail their handshake with these
// HTTP statuses, one each, before any script is used.
func (s *Server) Refuse(statuses ...int) {
	s.mu.Lock()
	s.refuse = append(s.refuse, statuses...)
	s.mu.Unlock()
}

// Conns reports every Flux connection so far, in the order they were made.
func (s *Server) Conns() []Conn {
	s.mu.Lock()
	conns := append([]*conn(nil), s.conns...)
	s.mu.Unlock()
	out := make([]Conn, len(conns))
	for i, c := range conns {
		c.mu.Lock()
		out[i] = c.rec
		out[i].Texts = append([]string(nil), c.rec.Texts...)
		out[i].Data = append([]byte(nil), c.rec.Data...)
		c.mu.Unlock()
	}
	return out
}

// WrongKeys counts the requests refused for carrying another key or none.
func (s *Server) WrongKeys() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.wrongKey
}

// Batch sets the pre-recorded API's next answers. Once they are used up the
// last one repeats; with none it answers an empty transcript.
func (s *Server) Batch(replies ...BatchReply) {
	s.mu.Lock()
	s.batch, s.batchN = append([]BatchReply(nil), replies...), 0
	s.mu.Unlock()
}

// BatchRequests reports the pre-recorded requests so far.
func (s *Server) BatchRequests() []BatchRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]BatchRequest(nil), s.batchReq...)
}

// Speak sets text to speech's next answers, used like Batch's.
func (s *Server) Speak(replies ...SpeakReply) {
	s.mu.Lock()
	s.speak, s.speakN = append([]SpeakReply(nil), replies...), 0
	s.mu.Unlock()
}

// SpeakRequests reports the text-to-speech requests so far.
func (s *Server) SpeakRequests() []SpeakRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]SpeakRequest(nil), s.speakReq...)
}

func (s *Server) authorized(w http.ResponseWriter, r *http.Request) bool {
	if r.Header.Get("Authorization") == "Token "+s.key {
		return true
	}
	s.mu.Lock()
	s.wrongKey++
	s.mu.Unlock()
	http.Error(w, `{"err_code":"INVALID_AUTH","err_msg":"Invalid credentials."}`, http.StatusUnauthorized)
	return false
}

// ---- Flux streaming ----

type conn struct {
	ws      *websocket.Conn
	perSec  int // bytes of audio per second
	mu      sync.Mutex
	cond    *sync.Cond
	rec     Conn
	over    bool
	writeMu sync.Mutex
}

func (c *conn) drop() { _ = c.ws.UnderlyingConn().Close() }

func (c *conn) send(v any) {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	_ = c.ws.SetWriteDeadline(time.Now().Add(2 * time.Second))
	switch v := v.(type) {
	case string:
		_ = c.ws.WriteMessage(websocket.TextMessage, []byte(v))
	default:
		_ = c.ws.WriteJSON(v)
	}
}

var upgrader = websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}

func (s *Server) listen(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(w, r) {
		return
	}
	s.mu.Lock()
	if len(s.refuse) > 0 {
		code := s.refuse[0]
		s.refuse = s.refuse[1:]
		s.mu.Unlock()
		http.Error(w, `{"err_code":"REFUSED"}`, code)
		return
	}
	var script []Step
	if len(s.scripts) > 0 {
		script, s.scripts = s.scripts[0], s.scripts[1:]
	}
	s.mu.Unlock()

	q := r.URL.Query()
	rate, _ := strconv.Atoi(q.Get("sample_rate"))
	perSec := rate
	if q.Get("encoding") == "linear16" {
		perSec *= 2
	}
	if perSec <= 0 || q.Get("model") == "" {
		http.Error(w, `{"err_code":"BAD_REQUEST"}`, http.StatusBadRequest)
		return
	}
	ws, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	c := &conn{ws: ws, perSec: perSec, rec: Conn{Query: q}}
	c.cond = sync.NewCond(&c.mu)
	s.mu.Lock()
	s.conns = append(s.conns, c)
	s.mu.Unlock()
	ws.SetPingHandler(func(data string) error {
		c.mu.Lock()
		c.rec.Pings++
		c.mu.Unlock()
		return ws.WriteControl(websocket.PongMessage, []byte(data), time.Now().Add(time.Second))
	})
	c.send(map[string]any{"type": "Connected", "request_id": "00000000-0000-4000-8000-000000000000", "sequence_id": 0})

	scriptDone := make(chan struct{})
	go func() {
		defer close(scriptDone)
		c.play(script)
	}()
	for {
		kind, data, err := ws.ReadMessage()
		if err != nil {
			c.mu.Lock()
			if ce, ok := err.(*websocket.CloseError); ok && ce.Code == websocket.CloseNormalClosure {
				c.rec.CloseFrame = true
			}
			c.over, c.rec.Ended = true, true
			c.cond.Broadcast()
			c.mu.Unlock()
			break
		}
		c.mu.Lock()
		switch kind {
		case websocket.BinaryMessage:
			c.rec.Bytes += len(data)
			if room := 1<<20 - len(c.rec.Data); room > 0 {
				c.rec.Data = append(c.rec.Data, data[:min(room, len(data))]...)
			}
			c.rec.Audio = time.Duration(c.rec.Bytes) * time.Second / time.Duration(c.perSec)
		case websocket.TextMessage:
			c.rec.Texts = append(c.rec.Texts, string(data))
		}
		c.cond.Broadcast()
		c.mu.Unlock()
	}
	<-scriptDone
	ws.Close()
}

// play runs a connection's script.
func (c *conn) play(script []Step) {
	turn, turnStart, inTurn := 0, time.Duration(0), false
	for _, st := range script {
		c.mu.Lock()
		for c.rec.Audio < st.At && !c.over {
			c.cond.Wait()
		}
		over := c.over
		c.mu.Unlock()
		if over {
			return
		}
		if st.Delay > 0 {
			time.Sleep(st.Delay)
		}
		switch {
		case st.Stall:
			return
		case st.Drop:
			c.drop()
			return
		case st.Fatal != "":
			c.send(map[string]any{"type": "Error", "sequence_id": 0, "code": st.Fatal, "description": "scripted failure"})
			c.drop()
			return
		case st.Raw != "":
			c.send(st.Raw)
		case st.Event != "":
			if !inTurn {
				inTurn, turnStart = true, st.At
			}
			start := turnStart
			if st.Start > 0 {
				start = st.Start
			}
			msg := map[string]any{
				"type": "TurnInfo", "request_id": "00000000-0000-4000-8000-000000000000", "sequence_id": 0,
				"event": st.Event, "turn_index": turn,
				"audio_window_start": start.Seconds(), "audio_window_end": st.At.Seconds(),
				"transcript": st.Text, "words": words(st.Text, start, st.At),
				"end_of_turn_confidence": st.Confidence,
			}
			if st.Event == "EndOfTurn" {
				trigger := st.Trigger
				if trigger == "" {
					trigger = "model"
				}
				msg["trigger"] = trigger
				turn++
				inTurn = false
			}
			c.send(msg)
		}
	}
}

func words(text string, start, end time.Duration) []map[string]any {
	fs := strings.Fields(text)
	out := make([]map[string]any, 0, len(fs))
	if len(fs) == 0 {
		return out
	}
	per := (end - start) / time.Duration(len(fs))
	for i, w := range fs {
		ws := start + time.Duration(i)*per
		out = append(out, map[string]any{"word": w, "confidence": 0.9, "start": ws.Seconds(), "end": (ws + per).Seconds()})
	}
	return out
}

// ---- pre-recorded ----

func (s *Server) prerecorded(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(w, r) {
		return
	}
	body, _ := io.ReadAll(io.LimitReader(r.Body, 64<<20))
	s.mu.Lock()
	s.batchReq = append(s.batchReq, BatchRequest{Query: r.URL.Query(), ContentType: r.Header.Get("Content-Type"), Body: body})
	var rep BatchReply
	if n := len(s.batch); n > 0 {
		rep = s.batch[min(s.batchN, n-1)]
		s.batchN++
	}
	s.mu.Unlock()
	if rep.Delay > 0 {
		select {
		case <-time.After(rep.Delay):
		case <-r.Context().Done():
			return
		}
	}
	if rep.Status != 0 && rep.Status != http.StatusOK {
		http.Error(w, `{"err_code":"SCRIPTED","err_msg":"scripted failure with the caller's words in it"}`, rep.Status)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if rep.Body != "" {
		_, _ = io.WriteString(w, rep.Body)
		return
	}
	alt := map[string]any{"transcript": rep.Text, "confidence": rep.Confidence, "words": []any{}}
	ch := map[string]any{"alternatives": []any{alt}}
	if rep.Language != "" {
		ch["detected_language"] = rep.Language
		alt["languages"] = []string{rep.Language}
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"metadata": map[string]any{"request_id": "00000000-0000-4000-8000-000000000001"},
		"results":  map[string]any{"channels": []any{ch}},
	})
}

// ---- text to speech ----

func (s *Server) speech(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(w, r) {
		return
	}
	var in struct {
		Text string `json:"text"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&in)
	q := r.URL.Query()
	s.mu.Lock()
	s.speakReq = append(s.speakReq, SpeakRequest{Query: q, Text: in.Text})
	var rep SpeakReply
	if n := len(s.speak); n > 0 {
		rep = s.speak[min(s.speakN, n-1)]
		s.speakN++
	}
	s.mu.Unlock()
	if rep.Status != 0 && rep.Status != http.StatusOK {
		http.Error(w, `{"err_code":"SCRIPTED","err_msg":"scripted failure with the reply's words in it"}`, rep.Status)
		return
	}
	if !strings.HasPrefix(q.Get("model"), "flux-") || q.Get("encoding") != "linear16" || q.Get("container") != "none" {
		http.Error(w, `{"err_code":"BAD_REQUEST"}`, http.StatusBadRequest)
		return
	}
	rate, _ := strconv.Atoi(q.Get("sample_rate"))
	if rate <= 0 {
		rate = 24000
	}
	length := rep.Audio
	if length <= 0 {
		length = 500 * time.Millisecond
	}
	pcm := Tone(rate, length)
	raw := make([]byte, 0, 2*len(pcm))
	for _, v := range pcm {
		raw = binary.LittleEndian.AppendUint16(raw, uint16(v))
	}
	chunks := rep.Chunks
	if chunks <= 0 {
		chunks = 4
	}
	if rep.FirstByte > 0 {
		select {
		case <-time.After(rep.FirstByte):
		case <-r.Context().Done():
			return
		}
	}
	w.Header().Set("Content-Type", "audio/l16")
	w.WriteHeader(http.StatusOK)
	fl, _ := w.(http.Flusher)
	per := len(raw) / chunks
	if rep.Odd {
		per |= 1
	} else {
		per &^= 1
	}
	per = max(per, 1)
	for i, sent := 0, 0; sent < len(raw); i++ {
		if rep.CutAfter > 0 && i >= rep.CutAfter {
			if hj, ok := w.(http.Hijacker); ok {
				if c, _, err := hj.Hijack(); err == nil {
					c.Close()
				}
			}
			return
		}
		end := min(sent+per, len(raw))
		if _, err := w.Write(raw[sent:end]); err != nil {
			return
		}
		sent = end
		if fl != nil {
			fl.Flush()
		}
		if rep.ChunkGap > 0 && sent < len(raw) {
			time.Sleep(rep.ChunkGap)
		}
	}
}

// Tone is d of a quiet 220 Hz tone at rate, the audio the fake voice sends.
func Tone(rate int, d time.Duration) []int16 {
	n := int(d * time.Duration(rate) / time.Second)
	out := make([]int16, n)
	for i := range out {
		out[i] = int16(3000 * math.Sin(2*math.Pi*220*float64(i)/float64(rate)))
	}
	return out
}
