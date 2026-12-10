package plivo

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/audio"
)

// fakeClock moves time only when Sleep is called.
type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock() *fakeClock { return &fakeClock{now: time.Unix(1_700_000_000, 0)} }

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Sleep(ctx context.Context, d time.Duration) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	c.advance(d)
	return nil
}

func (c *fakeClock) advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

// stuckClock never lets a wait finish; only ctx ends it.
type stuckClock struct{ fakeClock }

func (c *stuckClock) Sleep(ctx context.Context, d time.Duration) error {
	<-ctx.Done()
	return ctx.Err()
}

type written struct {
	at  time.Time
	msg map[string]any
}

type fakeConn struct {
	in      chan []byte
	readErr chan error
	clock   Clock
	closed  chan struct{}
	once    sync.Once

	mu     sync.Mutex
	writes []written
}

func newFakeConn(clock Clock) *fakeConn {
	return &fakeConn{
		in:      make(chan []byte, 64),
		readErr: make(chan error, 1),
		clock:   clock,
		closed:  make(chan struct{}),
	}
}

func (c *fakeConn) ReadMessage() (int, []byte, error) {
	select {
	case b := <-c.in:
		return TextMessage, b, nil
	case err := <-c.readErr:
		return 0, nil, err
	case <-c.closed:
		return 0, nil, errors.New("use of closed connection")
	}
}

func (c *fakeConn) WriteMessage(typ int, data []byte) error {
	select {
	case <-c.closed:
		return errors.New("use of closed connection")
	default:
	}
	if typ != TextMessage {
		return fmt.Errorf("unexpected message type %d", typ)
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		return err
	}
	var at time.Time
	if c.clock != nil {
		at = c.clock.Now()
	}
	c.mu.Lock()
	c.writes = append(c.writes, written{at: at, msg: m})
	c.mu.Unlock()
	return nil
}

func (c *fakeConn) Close() error {
	c.once.Do(func() { close(c.closed) })
	return nil
}

func (c *fakeConn) isClosed() bool {
	select {
	case <-c.closed:
		return true
	default:
		return false
	}
}

func (c *fakeConn) send(t *testing.T, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	c.in <- b
}

func (c *fakeConn) sent() []written {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]written(nil), c.writes...)
}

func (c *fakeConn) events(name string) []map[string]any {
	var out []map[string]any
	for _, w := range c.sent() {
		if w.msg["event"] == name {
			out = append(out, w.msg)
		}
	}
	return out
}

func startEvent(encoding string, rate any, extra string) map[string]any {
	return map[string]any{
		"event":          "start",
		"sequenceNumber": 1,
		"start": map[string]any{
			"callId":      "call-0001",
			"streamId":    "stream-0001",
			"accountId":   "MA0000000000000000",
			"tracks":      []string{"inbound"},
			"mediaFormat": map[string]any{"encoding": encoding, "sampleRate": rate},
		},
		"extra_headers": extra,
	}
}

func mediaEvent(track string, ulaw []byte) map[string]any {
	return map[string]any{
		"event":    "media",
		"streamId": "stream-0001",
		"media": map[string]any{
			"track":     track,
			"timestamp": "1700000000000",
			"chunk":     1,
			"payload":   base64.StdEncoding.EncodeToString(ulaw),
		},
	}
}

func played(wire string) map[string]any {
	return map[string]any{"event": "playedStream", "streamId": "stream-0001", "name": wire}
}

// startedLine returns a Line whose stream has started with μ-law 8 kHz.
func startedLine(t *testing.T, opts LineOptions) (*Line, *fakeConn) {
	t.Helper()
	if opts.Clock == nil {
		opts.Clock = newFakeClock()
	}
	conn := newFakeConn(opts.Clock)
	l := NewLine(conn, opts)
	t.Cleanup(func() { _ = l.Hangup(context.Background()) })
	conn.send(t, startEvent("audio/x-mulaw", 8000, "call=abc;token=s3cret"))
	if _, err := l.Start(ctxT(t)); err != nil {
		t.Fatal(err)
	}
	return l, conn
}

func ctxT(t *testing.T) context.Context {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func tone(n int) []int16 {
	pcm := make([]int16, n)
	for i := range pcm {
		pcm[i] = int16(8000 * math.Sin(2*math.Pi*440*float64(i)/SampleRate))
	}
	return pcm
}

func TestStartParsesInfoAndToken(t *testing.T) {
	conn := newFakeConn(nil)
	l := NewLine(conn, LineOptions{})
	defer l.Hangup(context.Background())

	conn.send(t, startEvent("audio/x-mulaw", 8000, "call=abc;token=s3cret"))
	info, err := l.Start(ctxT(t))
	if err != nil {
		t.Fatal(err)
	}
	if info.CallID != "call-0001" || info.StreamID != "stream-0001" || info.AccountID != "MA0000000000000000" {
		t.Fatalf("ids: %+v", info)
	}
	if info.Encoding != "audio/x-mulaw" || info.SampleRate != 8000 || len(info.Tracks) != 1 || info.Tracks[0] != "inbound" {
		t.Fatalf("format: %+v", info)
	}
	if info.ExtraHeaders["call"] != "abc" || info.RawExtraHeaders != "call=abc;token=s3cret" {
		t.Fatalf("extra headers: %+v", info)
	}
	if !info.HeaderEquals("token", "s3cret") {
		t.Fatal("token should match")
	}
	if info.HeaderEquals("token", "other") || info.HeaderEquals("missing", "") || info.HeaderEquals("nope", "s3cret") {
		t.Fatal("token check too loose")
	}
	if l.SampleRate() != 8000 {
		t.Fatal("sample rate")
	}
}

// The provider can encode the extra_headers object inside a JSON string.
// Exercise Start so decoding is verified through the public transport API.
func TestStartExtraHeadersRepresentations(t *testing.T) {
	for _, tc := range []struct {
		name   string
		extra  any
		nested bool
		want   string
	}{
		{"pairs", "call=abc;token=s3cret", false, "abc"},
		{"object", map[string]string{"call": "abc", "token": "s3cret"}, false, "abc"},
		{"object string", `{"call":"abc","token":"s3cret"}`, false, "abc"},
		{"nested object string", ` {"call":"abc","token":"s3cret"} `, true, "abc"},
		{"empty object string", `{}`, false, ""},
		{"malformed object string", `{"call":"abc"`, false, ""},
		{"null", nil, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			conn := newFakeConn(nil)
			line := NewLine(conn, LineOptions{})
			defer line.Hangup(context.Background())
			event := startEvent("audio/x-mulaw", 8000, "")
			if tc.nested {
				delete(event, "extra_headers")
				event["start"].(map[string]any)["extra_headers"] = tc.extra
			} else {
				event["extra_headers"] = tc.extra
			}
			conn.send(t, event)
			info, err := line.Start(ctxT(t))
			if err != nil {
				t.Fatal(err)
			}
			if info.CallID != "call-0001" || info.StreamID != "stream-0001" {
				t.Fatal("start event identifiers changed")
			}
			if info.ExtraHeaders["call"] != tc.want {
				t.Fatalf("call header = %q, want %q", info.ExtraHeaders["call"], tc.want)
			}
			if info.HeaderEquals("call", "wrong") || info.HeaderEquals("missing", "") {
				t.Fatal("header validation accepted a mismatch or missing header")
			}
			if tc.want != "" && !info.HeaderEquals("call", tc.want) {
				t.Fatal("decoded token does not match")
			}
			if value, ok := tc.extra.(string); ok && info.RawExtraHeaders != value {
				t.Fatal("raw string header was changed")
			}
		})
	}
}

func TestStartAcceptsStringSampleRate(t *testing.T) {
	conn := newFakeConn(nil)
	l := NewLine(conn, LineOptions{})
	defer l.Hangup(context.Background())
	conn.send(t, startEvent("audio/x-mulaw;rate=8000", "8000", ""))
	info, err := l.Start(ctxT(t))
	if err != nil {
		t.Fatal(err)
	}
	if len(info.ExtraHeaders) != 0 {
		t.Fatalf("want no headers, got %v", info.ExtraHeaders)
	}
}

func TestUnsupportedFormatRefused(t *testing.T) {
	for _, tc := range []struct {
		enc  string
		rate any
	}{
		{"audio/x-l16", 8000},
		{"audio/x-l16", 16000},
		{"audio/x-mulaw", 16000},
		{"audio/x-mulaw;rate=16000", 0},
	} {
		conn := newFakeConn(nil)
		l := NewLine(conn, LineOptions{})
		conn.send(t, startEvent(tc.enc, tc.rate, ""))
		_, err := l.Start(ctxT(t))
		if !errors.Is(err, ErrUnsupportedFormat) {
			t.Fatalf("%s@%v: want ErrUnsupportedFormat, got %v", tc.enc, tc.rate, err)
		}
		select {
		case <-l.Done():
		case <-time.After(3 * time.Second):
			t.Fatal("line should end on an unsupported format")
		}
		if !conn.isClosed() {
			t.Fatal("conn should be closed")
		}
		if err := l.Play(context.Background(), tone(80), ""); !errors.Is(err, ErrClosed) {
			t.Fatalf("Play after refusal: %v", err)
		}
	}
}

func TestPlayBeforeStart(t *testing.T) {
	conn := newFakeConn(nil)
	l := NewLine(conn, LineOptions{})
	defer l.Hangup(context.Background())
	if err := l.Play(context.Background(), tone(80), "m"); !errors.Is(err, ErrNotStarted) {
		t.Fatalf("want ErrNotStarted, got %v", err)
	}
}

func TestInboundMuLawRoundTrip(t *testing.T) {
	l, conn := startedLine(t, LineOptions{})
	pcm := tone(320)
	first, second := audio.MuLawEncode(pcm[:160]), audio.MuLawEncode(pcm[160:])

	conn.send(t, mediaEvent("inbound", first))
	conn.send(t, mediaEvent("outbound", first)) // not the caller: skipped
	conn.send(t, mediaEvent("inbound", second))

	var got []int16
	for range 2 {
		select {
		case f := <-l.Inbound():
			if len(f) != 160 {
				t.Fatalf("frame of %d samples, want 160", len(f))
			}
			got = append(got, f...)
		case <-time.After(3 * time.Second):
			t.Fatal("no inbound frame")
		}
	}
	want := audio.MuLawDecode(append(append([]byte(nil), first...), second...))
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sample %d: got %d want %d", i, got[i], want[i])
		}
		// μ-law keeps each sample within a few percent of the original.
		if d := math.Abs(float64(got[i]) - float64(pcm[i])); d > 300 {
			t.Fatalf("sample %d: decoded %d is far from original %d", i, got[i], pcm[i])
		}
	}
	select {
	case f := <-l.Inbound():
		t.Fatalf("unexpected extra frame of %d samples", len(f))
	case <-time.After(20 * time.Millisecond):
	}
}

func TestPlaySendsPiecesThenCheckpoint(t *testing.T) {
	l, conn := startedLine(t, LineOptions{Ahead: 10 * time.Second})
	pcm := tone(2000) // 250 ms
	if err := l.Play(ctxT(t), pcm, "sentence-1"); err != nil {
		t.Fatal(err)
	}
	ws := conn.sent()
	if len(ws) != 4 {
		t.Fatalf("want 3 playAudio and 1 checkpoint, got %d messages", len(ws))
	}
	off := 0
	for i, n := range []int{800, 800, 400} {
		m := ws[i].msg
		if m["event"] != "playAudio" || m["streamId"] != "stream-0001" {
			t.Fatalf("message %d: %v %v", i, m["event"], m["streamId"])
		}
		media := m["media"].(map[string]any)
		if media["contentType"] != "audio/x-mulaw" || media["sampleRate"] != float64(8000) {
			t.Fatalf("media header: %v", media)
		}
		b, err := base64.StdEncoding.DecodeString(media["payload"].(string))
		if err != nil {
			t.Fatal(err)
		}
		if string(b) != string(audio.MuLawEncode(pcm[off:off+n])) {
			t.Fatalf("piece %d payload differs", i)
		}
		off += n
	}
	cp := ws[3].msg
	if cp["event"] != "checkpoint" || cp["streamId"] != "stream-0001" || cp["name"] == "" {
		t.Fatalf("checkpoint: %v", cp)
	}
}

func TestPlayPacingWithFakeClock(t *testing.T) {
	clock := newFakeClock()
	l, conn := startedLine(t, LineOptions{Clock: clock, Piece: 100 * time.Millisecond, Ahead: 200 * time.Millisecond})
	t0 := clock.Now()
	if err := l.Play(ctxT(t), tone(8000), ""); err != nil { // 1 s
		t.Fatal(err)
	}
	ws := conn.events("playAudio")
	if len(ws) != 10 {
		t.Fatalf("want 10 pieces, got %d", len(ws))
	}
	sent := conn.sent()
	wantMS := []int{0, 0, 100, 200, 300, 400, 500, 600, 700, 800}
	for i, w := range sent {
		at := w.at.Sub(t0)
		if at != time.Duration(wantMS[i])*time.Millisecond {
			t.Fatalf("piece %d sent at %v, want %dms", i, at, wantMS[i])
		}
		// Never more than Ahead queued beyond the playhead.
		queued := time.Duration(i+1)*100*time.Millisecond - at
		if queued > 200*time.Millisecond {
			t.Fatalf("piece %d leaves %v queued", i, queued)
		}
	}

	// Once the queue has drained, the next Play starts at once.
	clock.advance(5 * time.Second)
	before := clock.Now()
	if err := l.Play(ctxT(t), tone(1600), ""); err != nil {
		t.Fatal(err)
	}
	if clock.Now() != before {
		t.Fatalf("Play after drain waited %v", clock.Now().Sub(before))
	}
}

func TestPlayedReportsMarksInOrder(t *testing.T) {
	l, conn := startedLine(t, LineOptions{Ahead: 10 * time.Second})
	for _, m := range []string{"a", "b", "c"} {
		if err := l.Play(ctxT(t), tone(160), m); err != nil {
			t.Fatal(err)
		}
	}
	cps := conn.events("checkpoint")
	if len(cps) != 3 {
		t.Fatalf("want 3 checkpoints, got %d", len(cps))
	}
	// Plivo reports b first: a was heard before it, so a comes first.
	conn.send(t, played(cps[1]["name"].(string)))
	conn.send(t, played(cps[2]["name"].(string)))
	var got []string
	for range 3 {
		select {
		case m := <-l.Played():
			got = append(got, m)
		case <-time.After(3 * time.Second):
			t.Fatalf("marks so far: %v", got)
		}
	}
	if fmt.Sprint(got) != "[a b c]" {
		t.Fatalf("got %v", got)
	}
}

func TestClearSendsClearAudioAndDropsLateMark(t *testing.T) {
	l, conn := startedLine(t, LineOptions{Ahead: 10 * time.Second})
	if err := l.Play(ctxT(t), tone(800), "old"); err != nil {
		t.Fatal(err)
	}
	oldWire := conn.events("checkpoint")[0]["name"].(string)

	if err := l.Clear(ctxT(t)); err != nil {
		t.Fatal(err)
	}
	clr := conn.events("clearAudio")
	if len(clr) != 1 || clr[0]["streamId"] != "stream-0001" {
		t.Fatalf("clearAudio: %v", clr)
	}

	// Plivo acknowledges the old checkpoint late; then a new one plays.
	conn.send(t, played(oldWire))
	conn.send(t, map[string]any{"event": "clearedAudio", "streamId": "stream-0001"})
	if err := l.Play(ctxT(t), tone(160), "new"); err != nil {
		t.Fatal(err)
	}
	newWire := conn.events("checkpoint")[1]["name"].(string)
	if newWire == oldWire {
		t.Fatal("checkpoint names must not repeat")
	}
	conn.send(t, played(newWire))
	select {
	case m := <-l.Played():
		if m != "new" {
			t.Fatalf("got %q; the mark from before Clear leaked", m)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no mark")
	}
}

func TestClearKeepsMarksAlreadyHeard(t *testing.T) {
	l, conn := startedLine(t, LineOptions{Ahead: 10 * time.Second})
	if err := l.Play(ctxT(t), tone(160), "heard"); err != nil {
		t.Fatal(err)
	}
	conn.send(t, played(conn.events("checkpoint")[0]["name"].(string)))
	waitFor(t, "mark in Played", func() bool { return len(l.Played()) == 1 })
	if err := l.Play(ctxT(t), tone(160), "not-heard"); err != nil {
		t.Fatal(err)
	}
	notHeard := conn.events("checkpoint")[1]["name"].(string)
	if err := l.Clear(ctxT(t)); err != nil {
		t.Fatal(err)
	}
	// Plivo confirmed "heard" before Clear: the caller heard it, so it stays.
	select {
	case m := <-l.Played():
		if m != "heard" {
			t.Fatalf("got %q", m)
		}
	default:
		t.Fatal("a mark the caller heard was dropped by Clear")
	}
	// "not-heard" is confirmed only after Clear: never reported.
	conn.send(t, played(notHeard))
	select {
	case m := <-l.Played():
		t.Fatalf("mark %q reported after Clear", m)
	case <-time.After(200 * time.Millisecond):
	}
}

func TestClearStopsAPacedPlay(t *testing.T) {
	clock := &stuckClock{fakeClock: fakeClock{now: time.Unix(1_700_000_000, 0)}}
	l, conn := startedLine(t, LineOptions{Clock: clock, Piece: 100 * time.Millisecond, Ahead: 200 * time.Millisecond})

	done := make(chan error, 1)
	go func() { done <- l.Play(context.Background(), tone(8000), "never") }()
	waitFor(t, "two pieces", func() bool { return len(conn.events("playAudio")) == 2 })

	if err := l.Clear(ctxT(t)); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Play after Clear: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Play kept waiting after Clear")
	}
	ws := conn.sent()
	if last := ws[len(ws)-1].msg["event"]; last != "clearAudio" {
		t.Fatalf("last message %v; nothing may follow clearAudio", last)
	}
	if n := len(conn.events("checkpoint")); n != 0 {
		t.Fatalf("checkpoint sent for cleared audio")
	}
}

func TestPlayReturnsWhenContextEnds(t *testing.T) {
	clock := &stuckClock{fakeClock: fakeClock{now: time.Unix(1_700_000_000, 0)}}
	l, _ := startedLine(t, LineOptions{Clock: clock})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- l.Play(ctx, tone(8000), "") }()
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Play ignored ctx")
	}
}

func TestDoneOnStop(t *testing.T) {
	l, conn := startedLine(t, LineOptions{})
	conn.send(t, map[string]any{"event": "stop", "streamId": "stream-0001"})
	select {
	case <-l.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("Done not closed on stop")
	}
	if l.Err() != nil {
		t.Fatalf("Err after stop: %v", l.Err())
	}
	waitFor(t, "inbound to close", func() bool {
		select {
		case _, ok := <-l.Inbound():
			return !ok
		default:
			return false
		}
	})
	if !conn.isClosed() {
		t.Fatal("conn should be closed")
	}
}

func TestDoneOnReadError(t *testing.T) {
	l, conn := startedLine(t, LineOptions{})
	conn.readErr <- errors.New("connection reset")
	select {
	case <-l.Done():
	case <-time.After(3 * time.Second):
		t.Fatal("Done not closed on read error")
	}
	if l.Err() == nil {
		t.Fatal("Err should report the read error")
	}
	if err := l.Clear(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatalf("Clear after end: %v", err)
	}
}

func TestStartFailsWhenStreamEndsFirst(t *testing.T) {
	conn := newFakeConn(nil)
	l := NewLine(conn, LineOptions{})
	conn.readErr <- errors.New("eof")
	if _, err := l.Start(ctxT(t)); !errors.Is(err, ErrClosed) {
		t.Fatalf("want ErrClosed, got %v", err)
	}
}

func TestHangup(t *testing.T) {
	called := 0
	l, conn := startedLine(t, LineOptions{Hangup: func(context.Context) error { called++; return errors.New("api down") }})
	if err := l.Hangup(ctxT(t)); err == nil || err.Error() != "api down" {
		t.Fatalf("Hangup error: %v", err)
	}
	if called != 1 {
		t.Fatalf("hang-up function called %d times", called)
	}
	<-l.Done()
	if !conn.isClosed() {
		t.Fatal("conn should be closed")
	}

	l2, conn2 := startedLine(t, LineOptions{})
	if err := l2.Hangup(ctxT(t)); err != nil {
		t.Fatal(err)
	}
	<-l2.Done()
	if !conn2.isClosed() {
		t.Fatal("conn should be closed without a hang-up function")
	}
}

func TestDTMF(t *testing.T) {
	l, conn := startedLine(t, LineOptions{})
	conn.send(t, map[string]any{
		"event": "dtmf", "streamId": "stream-0001",
		"dtmf": map[string]any{"track": "inbound", "digit": "5", "timestamp": "1700000000000"},
	})
	select {
	case d := <-l.DTMF():
		if d != "5" {
			t.Fatalf("digit %q", d)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no digit")
	}
	if err := l.SendDTMF(ctxT(t), "12#"); err != nil {
		t.Fatal(err)
	}
	if ev := conn.events("sendDTMF"); len(ev) != 1 || ev[0]["dtmf"] != "12#" {
		t.Fatalf("sendDTMF: %v", ev)
	}
	if err := l.SendDTMF(ctxT(t), "1x"); err == nil {
		t.Fatal("bad digit accepted")
	}
}

func TestConcurrentUse(t *testing.T) {
	l, conn := startedLine(t, LineOptions{Ahead: 10 * time.Second})
	var wg sync.WaitGroup
	for i := range 4 {
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = l.Play(context.Background(), tone(1600), fmt.Sprint("m", i))
		}()
		go func() {
			defer wg.Done()
			_ = l.Clear(context.Background())
		}()
	}
	for range 20 {
		conn.send(t, mediaEvent("inbound", audio.MuLawEncode(tone(160))))
	}
	wg.Wait()
	go func() {
		for range l.Inbound() {
		}
	}()
}
