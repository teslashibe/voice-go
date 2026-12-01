package ws

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"sync"
	"testing"
	"time"
)

// fakeConn is an in-memory WebSocket: the test pushes what the phone sends
// and reads back what the line wrote.
type fakeConn struct {
	in     chan msg
	closed chan struct{}
	once   sync.Once

	mu       sync.Mutex
	out      []msg
	controls []msg
}

type msg struct {
	kind int
	data []byte
}

func newFakeConn() *fakeConn {
	return &fakeConn{in: make(chan msg, 1024), closed: make(chan struct{})}
}

var errFakeClosed = errors.New("fake: closed")

func (c *fakeConn) ReadMessage() (int, []byte, error) {
	select {
	case m, ok := <-c.in:
		if !ok {
			return 0, nil, errors.New("fake: read error")
		}
		return m.kind, m.data, nil
	case <-c.closed:
		return 0, nil, errFakeClosed
	}
}

func (c *fakeConn) WriteMessage(kind int, data []byte) error {
	select {
	case <-c.closed:
		return errFakeClosed
	default:
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.out = append(c.out, msg{kind, append([]byte(nil), data...)})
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

func (c *fakeConn) sendText(s string)   { c.in <- msg{TextMessage, []byte(s)} }
func (c *fakeConn) sendBinary(b []byte) { c.in <- msg{BinaryMessage, b} }

func (c *fakeConn) written() []msg {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]msg(nil), c.out...)
}

func (c *fakeConn) binaries() []msg {
	var out []msg
	for _, m := range c.written() {
		if m.kind == BinaryMessage {
			out = append(out, m)
		}
	}
	return out
}

func (c *fakeConn) texts() []string {
	var out []string
	for _, m := range c.written() {
		if m.kind == TextMessage {
			out = append(out, string(m.data))
		}
	}
	return out
}

// pingConn is a fakeConn that can send control frames.
type pingConn struct {
	*fakeConn
}

func (c pingConn) WriteControl(kind int, data []byte, _ time.Time) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.controls = append(c.controls, msg{kind, append([]byte(nil), data...)})
	return nil
}

// fakeClock moves only when the test advances it.
type fakeClock struct {
	mu      sync.Mutex
	now     time.Time
	waiters []waiter
}

type waiter struct {
	at time.Time
	ch chan time.Time
}

func newFakeClock() *fakeClock { return &fakeClock{now: time.Unix(1_000_000, 0)} }

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) After(d time.Duration) <-chan time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	ch := make(chan time.Time, 1)
	if d <= 0 {
		ch <- c.now
		return ch
	}
	c.waiters = append(c.waiters, waiter{c.now.Add(d), ch})
	return ch
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	kept := c.waiters[:0]
	for _, w := range c.waiters {
		if !w.at.After(c.now) {
			w.ch <- c.now
		} else {
			kept = append(kept, w)
		}
	}
	c.waiters = kept
}

func (c *fakeClock) pending() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.waiters)
}

// eventually fails the test unless cond turns true within two seconds.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func pcmBytes(samples []int16) []byte {
	b := make([]byte, 2*len(samples))
	for i, s := range samples {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(s))
	}
	return b
}

func ramp(n int, from int16) []int16 {
	out := make([]int16, n)
	for i := range out {
		out[i] = from + int16(i)
	}
	return out
}

func recv[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		var zero T
		return zero
	}
}

func setup(t *testing.T, opt Options) (*Line, *fakeConn, *fakeClock) {
	t.Helper()
	conn := newFakeConn()
	clock := newFakeClock()
	opt.Clock = clock
	l := New(conn, opt)
	t.Cleanup(func() { _ = l.Hangup(context.Background()) })
	return l, conn, clock
}

func startLine(t *testing.T, l *Line, conn *fakeConn) {
	t.Helper()
	conn.sendText(`{"type":"start"}`)
	if c := recv(t, l.Controls(), "start"); c.Type != ControlStart {
		t.Fatalf("control = %q, want start", c.Type)
	}
}

func TestInboundRecutsOddSizedMessages(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	conn.sendBinary(pcmBytes(ramp(100, 0))) // before start: dropped
	startLine(t, l, conn)

	want := ramp(3*FrameSamples, 1000)
	wire := pcmBytes(want)
	// 1001 bytes, then 3 bytes, then the rest: splits mid-sample and mid-frame.
	conn.sendBinary(wire[:1001])
	conn.sendBinary(wire[1001:1004])
	conn.sendBinary(wire[1004:])

	var got []int16
	for range 3 {
		f := recv(t, l.Inbound(), "frame")
		if len(f) != FrameSamples {
			t.Fatalf("frame has %d samples, want %d", len(f), FrameSamples)
		}
		got = append(got, f...)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sample %d = %d, want %d", i, got[i], want[i])
		}
	}
	select {
	case f := <-l.Inbound():
		t.Fatalf("unexpected extra frame starting %d", f[0])
	default:
	}
}

func TestInboundDropsWhilePaused(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	startLine(t, l, conn)
	conn.sendBinary(pcmBytes(ramp(FrameSamples/2, 0))) // half a frame, then pause: thrown away
	conn.sendText("pause")
	if c := recv(t, l.Controls(), "pause"); c.Type != ControlPause {
		t.Fatalf("control = %q, want pause", c.Type)
	}
	if !l.Paused() {
		t.Fatal("Paused() = false after pause")
	}
	conn.sendBinary(pcmBytes(ramp(FrameSamples, 0)))
	conn.sendText(`{"type":"resume"}`)
	recv(t, l.Controls(), "resume")
	conn.sendBinary(pcmBytes(ramp(FrameSamples, 500)))
	f := recv(t, l.Inbound(), "frame")
	if f[0] != 500 {
		t.Fatalf("first frame after resume starts %d, want 500", f[0])
	}
}

func TestInboundDropsOldestWhenFull(t *testing.T) {
	l, conn, _ := setup(t, Options{QueueFrames: 3})
	startLine(t, l, conn)
	for i := range 5 {
		conn.sendBinary(pcmBytes(ramp(FrameSamples, int16(i*1000))))
	}
	eventually(t, "two dropped frames", func() bool { return l.Stats().DroppedFrames == 2 })
	for _, want := range []int16{2000, 3000, 4000} {
		if f := recv(t, l.Inbound(), "frame"); f[0] != want {
			t.Fatalf("frame starts %d, want %d", f[0], want)
		}
	}
}

func TestPlayPiecesAndPacing(t *testing.T) {
	l, conn, clock := setup(t, Options{})
	pcm := ramp(SampleRate+800, 0) // 1.05 s: ten 100 ms pieces and one of 50 ms
	errc := make(chan error, 1)
	go func() { errc <- l.Play(context.Background(), pcm, "") }()

	// 300 ms ahead plus the piece being played: four pieces go at once.
	eventually(t, "four pieces", func() bool { return len(conn.binaries()) == 4 })
	eventually(t, "Play to wait", func() bool { return clock.pending() == 1 })
	if n := len(conn.binaries()); n != 4 {
		t.Fatalf("sent %d pieces before any playback, want 4", n)
	}
	for i := 5; i <= 11; i++ {
		clock.Advance(100 * time.Millisecond)
		eventually(t, "next piece", func() bool { return len(conn.binaries()) == i })
	}
	if err := recv(t, errc, "Play"); err != nil {
		t.Fatalf("Play: %v", err)
	}
	var got []int16
	for i, m := range conn.binaries() {
		want := 3200
		if i == 10 {
			want = 1600
		}
		if len(m.data) != want {
			t.Fatalf("piece %d is %d bytes, want %d", i, len(m.data), want)
		}
		for j := 0; j < len(m.data); j += 2 {
			got = append(got, int16(binary.LittleEndian.Uint16(m.data[j:])))
		}
	}
	for i := range pcm {
		if got[i] != pcm[i] {
			t.Fatalf("sample %d = %d, want %d", i, got[i], pcm[i])
		}
	}
}

func TestPlayAheadIsConfigurable(t *testing.T) {
	l, conn, clock := setup(t, Options{Ahead: 100 * time.Millisecond, Piece: 50 * time.Millisecond})
	go func() { _ = l.Play(context.Background(), ramp(SampleRate, 0), "") }()
	// 100 ms ahead plus a 50 ms piece: three 50 ms pieces at once.
	eventually(t, "Play to wait", func() bool { return clock.pending() == 1 })
	b := conn.binaries()
	if len(b) != 3 {
		t.Fatalf("sent %d pieces, want 3", len(b))
	}
	if len(b[0].data) != 1600 {
		t.Fatalf("piece is %d bytes, want 1600", len(b[0].data))
	}
}

func TestPlayedWhenPacingClockSaysPlayed(t *testing.T) {
	l, _, clock := setup(t, Options{})
	if err := l.Play(context.Background(), ramp(SampleRate/5, 0), "a"); err != nil { // 200 ms
		t.Fatal(err)
	}
	if err := l.Play(context.Background(), ramp(SampleRate/10, 0), "b"); err != nil { // 100 ms more
		t.Fatal(err)
	}
	clock.Advance(199 * time.Millisecond)
	select {
	case m := <-l.Played():
		t.Fatalf("mark %q reported at 199 ms", m)
	case <-time.After(20 * time.Millisecond):
	}
	clock.Advance(time.Millisecond)
	if m := recv(t, l.Played(), "mark a"); m != "a" {
		t.Fatalf("mark = %q, want a", m)
	}
	clock.Advance(100 * time.Millisecond)
	if m := recv(t, l.Played(), "mark b"); m != "b" {
		t.Fatalf("mark = %q, want b", m)
	}
}

func TestClearSendsStopAndDropsEarlierMarks(t *testing.T) {
	l, conn, clock := setup(t, Options{})
	errc := make(chan error, 1)
	go func() { errc <- l.Play(context.Background(), ramp(SampleRate, 0), "old") }()
	eventually(t, "Play to wait", func() bool { return clock.pending() == 1 })
	before := l.Epoch()

	if err := l.Clear(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := recv(t, errc, "Play"); err != nil {
		t.Fatalf("cleared Play returned %v, want nil", err)
	}
	if l.Epoch() != before+1 {
		t.Fatalf("epoch = %d, want %d", l.Epoch(), before+1)
	}
	w := conn.written()
	last := w[len(w)-1]
	if last.kind != TextMessage || string(last.data) != `{"type":"stop"}` {
		t.Fatalf("last message = %d %q, want stop", last.kind, last.data)
	}
	sentBefore := len(conn.binaries())

	clock.Advance(2 * time.Second)
	select {
	case m := <-l.Played():
		t.Fatalf("mark %q reported after Clear", m)
	case <-time.After(20 * time.Millisecond):
	}
	if n := len(conn.binaries()); n != sentBefore {
		t.Fatalf("%d pieces sent after stop", n-sentBefore)
	}

	// Pacing starts again from nothing: a new reply goes at once.
	if err := l.Play(context.Background(), ramp(SampleRate/10, 0), "new"); err != nil {
		t.Fatal(err)
	}
	clock.Advance(100 * time.Millisecond)
	if m := recv(t, l.Played(), "mark new"); m != "new" {
		t.Fatalf("mark = %q, want new", m)
	}
}

func TestClearDropsMarkAlreadyDue(t *testing.T) {
	l, _, clock := setup(t, Options{})
	if err := l.Play(context.Background(), ramp(SampleRate/10, 0), "due"); err != nil {
		t.Fatal(err)
	}
	clock.Advance(time.Second) // due, but nobody is reading Played yet
	time.Sleep(10 * time.Millisecond)
	if err := l.Clear(context.Background()); err != nil {
		t.Fatal(err)
	}
	select {
	case m := <-l.Played():
		t.Fatalf("mark %q reported after Clear returned", m)
	case <-time.After(20 * time.Millisecond):
	}
}

func TestHangupSendsEndedAndCloses(t *testing.T) {
	conn := newFakeConn()
	pc := pingConn{conn}
	l := New(pc, Options{Clock: newFakeClock()})
	if err := l.Hangup(context.Background()); err != nil {
		t.Fatal(err)
	}
	recv(t, l.Done(), "Done")
	if !conn.isClosed() {
		t.Fatal("conn not closed")
	}
	if texts := conn.texts(); len(texts) != 1 || texts[0] != `{"type":"ended"}` {
		t.Fatalf("texts = %q, want ended", texts)
	}
	conn.mu.Lock()
	ctl := conn.controls
	conn.mu.Unlock()
	if len(ctl) != 1 || ctl[0].kind != CloseMessage || binary.BigEndian.Uint16(ctl[0].data) != 1000 {
		t.Fatalf("controls = %v, want one normal close frame", ctl)
	}
	if _, ok := <-l.Inbound(); ok {
		t.Fatal("Inbound still open")
	}
	if err := l.Play(context.Background(), ramp(10, 0), ""); !errors.Is(err, ErrClosed) {
		t.Fatalf("Play after Hangup = %v, want ErrClosed", err)
	}
	if err := l.Hangup(context.Background()); err != nil {
		t.Fatalf("second Hangup = %v", err)
	}
}

func TestDoneOnReadError(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	close(conn.in)
	recv(t, l.Done(), "Done")
	if _, ok := <-l.Inbound(); ok {
		t.Fatal("Inbound still open")
	}
	if len(conn.texts()) != 0 {
		t.Fatalf("sent %q to a lost connection", conn.texts())
	}
}

func TestDoneFromPhoneEndsAfterGrace(t *testing.T) {
	l, conn, clock := setup(t, Options{DoneGrace: 5 * time.Second})
	startLine(t, l, conn)
	conn.sendText(`{"type":"done"}`)
	if c := recv(t, l.Controls(), "done"); c.Type != ControlDone {
		t.Fatalf("control = %q, want done", c.Type)
	}
	if _, ok := <-l.Inbound(); ok {
		t.Fatal("Inbound still open after done")
	}
	eventually(t, "grace timer", func() bool { return clock.pending() == 1 })
	select {
	case <-l.Done():
		t.Fatal("Done before the grace passed")
	default:
	}
	clock.Advance(5 * time.Second)
	recv(t, l.Done(), "Done")
	if texts := conn.texts(); len(texts) != 1 || texts[0] != `{"type":"ended"}` {
		t.Fatalf("texts = %q, want ended", texts)
	}
}

func TestDoneFromPhoneLetsServerSendFirst(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	startLine(t, l, conn)
	conn.sendText("done")
	recv(t, l.Controls(), "done")
	if err := l.SendSent("Filed as issue 7."); err != nil {
		t.Fatal(err)
	}
	if err := l.Hangup(context.Background()); err != nil {
		t.Fatal(err)
	}
	recv(t, l.Done(), "Done")
	want := []string{`{"type":"sent","text":"Filed as issue 7."}`, `{"type":"ended"}`}
	got := conn.texts()
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("texts = %q, want %q", got, want)
	}
}

func TestControlsParsed(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	conn.sendText(`pause`) // before start: ignored
	conn.sendText(`{"type":"start","topic":"x"}`)
	conn.sendText(`{"type":"start"}`) // a second start: ignored
	conn.sendText(` PAUSE `)
	conn.sendText(`{"type":"resume"}`)
	conn.sendText(`{"type":"client_timings","turn_id":"t1","listen_ms":1200,"wait_ms":640,"reconnects":0}`)

	c := recv(t, l.Controls(), "start")
	if c.Type != ControlStart || c.Epoch != 1 {
		t.Fatalf("got %q epoch %d, want start epoch 1", c.Type, c.Epoch)
	}
	var raw struct{ Topic string }
	if err := json.Unmarshal(c.Raw, &raw); err != nil || raw.Topic != "x" {
		t.Fatalf("Raw = %q, want the start as sent", c.Raw)
	}
	for _, want := range []string{ControlPause, ControlResume} {
		if c := recv(t, l.Controls(), want); c.Type != want {
			t.Fatalf("control = %q, want %q", c.Type, want)
		}
	}
	c = recv(t, l.Controls(), "client_timings")
	if c.Type != ControlClientTimings || c.Timings == nil {
		t.Fatalf("got %+v, want client_timings", c)
	}
	tm := c.Timings
	if tm.TurnID != "t1" || tm.ListenMS == nil || *tm.ListenMS != 1200 || *tm.WaitMS != 640 ||
		tm.FirstReplyMS != nil || tm.Reconnects == nil || *tm.Reconnects != 0 {
		t.Fatalf("timings = %+v", tm)
	}
}

func TestMalformedTextDoesNotKillLine(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	conn.sendText(`{"type":`)
	conn.sendText(`{"type":"shout"}`)
	conn.sendText(`{}`)
	conn.sendText(`{"type":"client_timings","wait_ms":-5}`)
	conn.sendText(`{"type":"start"}`)
	if c := recv(t, l.Controls(), "start"); c.Type != ControlStart {
		t.Fatalf("control = %q, want start", c.Type)
	}
	if n := l.Stats().Malformed; n != 4 {
		t.Fatalf("Malformed = %d, want 4", n)
	}
	select {
	case <-l.Done():
		t.Fatal("line closed on malformed text")
	default:
	}
	conn.sendBinary(pcmBytes(ramp(FrameSamples, 0)))
	recv(t, l.Inbound(), "frame")
}

func TestStatusMessages(t *testing.T) {
	l, conn, _ := setup(t, Options{})
	steps := []struct {
		send func() error
		want string
	}{
		{func() error { return l.SendReady("") }, `{"type":"ready","name":""}`},
		{l.SendListening, `{"type":"listening"}`},
		{func() error { return l.SendHeard("What's on today?") }, `{"type":"heard","text":"What's on today?"}`},
		{func() error { return l.SendSpeaking("Two things.") }, `{"type":"speaking","text":"Two things."}`},
		{l.SendPaused, `{"type":"paused"}`},
		{func() error { return l.SendNotice("Sorry, I couldn't hear that.") }, `{"type":"notice","text":"Sorry, I couldn't hear that."}`},
		{func() error { return l.SendSent("one line") }, `{"type":"sent","text":"one line"}`},
	}
	for _, s := range steps {
		if err := s.send(); err != nil {
			t.Fatal(err)
		}
	}
	got := conn.texts()
	for i, s := range steps {
		if got[i] != s.want {
			t.Fatalf("message %d = %s, want %s", i, got[i], s.want)
		}
	}
}

func TestPingsOnTheClock(t *testing.T) {
	conn := newFakeConn()
	clock := newFakeClock()
	l := New(pingConn{conn}, Options{Clock: clock})
	defer func() { _ = l.Hangup(context.Background()) }()
	eventually(t, "ping timer", func() bool { return clock.pending() == 1 })
	clock.Advance(DefaultPingEvery)
	eventually(t, "a ping", func() bool {
		conn.mu.Lock()
		defer conn.mu.Unlock()
		return len(conn.controls) == 1 && conn.controls[0].kind == PingMessage
	})
}

func TestPlayReturnsWhenContextEnds(t *testing.T) {
	l, _, clock := setup(t, Options{})
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() { errc <- l.Play(ctx, ramp(SampleRate, 0), "m") }()
	eventually(t, "Play to wait", func() bool { return clock.pending() == 1 })
	cancel()
	if err := recv(t, errc, "Play"); !errors.Is(err, context.Canceled) {
		t.Fatalf("Play = %v, want context.Canceled", err)
	}
}
