package deepgram_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/teslashibe/voice-go/audio"
	"github.com/teslashibe/voice-go/deepgram"
	"github.com/teslashibe/voice-go/deepgram/dgtest"
	"github.com/teslashibe/voice-go/stt"
)

const testKey = "dg-test-key-0123456789abcdef"

const ms = time.Millisecond

// speech is d of a tone at rate, standing in for a caller.
func speech(rate int, d time.Duration) []int16 { return dgtest.Tone(rate, d) }

// feed writes pcm in 20 ms frames, pause apart.
func feed(t *testing.T, s stt.Stream, rate int, pcm []int16, pause time.Duration) {
	t.Helper()
	per := rate / 50
	for i := 0; i < len(pcm); i += per {
		if err := s.Write(pcm[i:min(i+per, len(pcm))]); err != nil {
			t.Fatalf("write: %v", err)
		}
		if pause > 0 {
			time.Sleep(pause)
		}
	}
}

// next returns the stream's next event, failing the test if none comes.
func next(t *testing.T, s stt.Stream) stt.StreamEvent {
	t.Helper()
	select {
	case e, ok := <-s.Events():
		if !ok {
			t.Fatal("events closed")
		}
		return e
	case <-time.After(5 * time.Second):
		t.Fatal("no event in 5 s")
	}
	return stt.StreamEvent{}
}

// want reads events until one of kind comes, failing on a kind in never.
func want(t *testing.T, s stt.Stream, kind stt.StreamEventKind, never ...stt.StreamEventKind) stt.StreamEvent {
	t.Helper()
	for {
		e := next(t, s)
		if e.Kind == kind {
			return e
		}
		for _, n := range never {
			if e.Kind == n {
				t.Fatalf("got %s while waiting for %s", e.Kind, kind)
			}
		}
	}
}

func open(t *testing.T, f *deepgram.Flux, rate int) stt.Stream {
	t.Helper()
	s, err := f.OpenStream(context.Background(), stt.StreamConfig{SampleRate: rate, Language: "en"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func near(got, want, tol time.Duration) bool { return got >= want-tol && got <= want+tol }

func TestFluxNormalTurn(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Script([]dgtest.Step{
		dgtest.Start(500*ms, "I need"),
		dgtest.Update(1000*ms, "I need to change"),
		dgtest.Update(1100*ms, ""),
		dgtest.End(1500*ms, "I need to change my appointment"),
	})
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), KeyTerms: []string{"Dr. Okafor", "Lakeside  Dermatology", "dr. okafor", " "}}
	s := open(t, f, 8000)
	if e := next(t, s); e.Kind != stt.StreamUp || e.Source != "deepgram-flux-general-en" {
		t.Fatalf("first event %+v", e)
	}
	pcm := speech(8000, 2*time.Second)
	feed(t, s, 8000, pcm, 0)
	st := next(t, s)
	if st.Kind != stt.StreamStartOfTurn || st.Text != "I need" || st.Turn != 0 {
		t.Fatalf("start %+v", st)
	}
	if p := next(t, s); p.Kind != stt.StreamPartial || p.Text != "I need to change" {
		t.Fatalf("partial %+v", p)
	}
	end := next(t, s) // the empty update between is not reported
	if end.Kind != stt.StreamEndOfTurn || end.Text != "I need to change my appointment" || end.Trigger != "model" {
		t.Fatalf("end %+v", end)
	}
	if !near(end.Start, 500*ms, 10*ms) || !near(end.End, 1500*ms, 10*ms) {
		t.Fatalf("offsets %s to %s", end.Start, end.End)
	}
	if tr := end.Transcript(); tr.Text != end.Text || tr.Source != f.Source() {
		t.Fatalf("transcript %+v", tr)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	if _, ok := <-s.Events(); ok {
		// Anything still queued is fine; the channel must close.
		for range s.Events() {
		}
	}

	conns := srv.Conns()
	if len(conns) != 1 {
		t.Fatalf("%d connections", len(conns))
	}
	c := conns[0]
	q := c.Query
	for k, v := range map[string]string{
		"model": "flux-general-en", "encoding": "mulaw", "sample_rate": "8000",
		"eot_threshold": "0.7", "eot_timeout_ms": "5000", "mip_opt_out": "true", "redact_usage": "true",
	} {
		if q.Get(k) != v {
			t.Errorf("query %s = %q, want %q", k, q.Get(k), v)
		}
	}
	if q.Has("eager_eot_threshold") || q.Has("language_hint") {
		t.Errorf("query carries %v", q)
	}
	if got := strings.Join(q["keyterm"], "|"); got != "Dr. Okafor|Lakeside Dermatology" {
		t.Errorf("key terms %q", got)
	}
	// 8 kHz goes out as μ-law, a byte a sample, in 80 ms messages, untouched.
	if c.Bytes != 16000 || !bytes.Equal(c.Data, audio.MuLawEncode(pcm)) {
		t.Errorf("audio: %d bytes, equal to the μ-law of what was written: %v", c.Bytes, bytes.Equal(c.Data, audio.MuLawEncode(pcm)))
	}
	if len(c.Texts) != 1 || c.Texts[0] != `{"type":"CloseStream"}` || !c.CloseFrame || !c.Ended {
		t.Errorf("close: texts %q close frame %v ended %v", c.Texts, c.CloseFrame, c.Ended)
	}
}

func TestFluxEarlyEndThenResumed(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Script([]dgtest.Step{
		dgtest.Start(200*ms, "my number is"),
		dgtest.Eager(600*ms, "my number is five five five"),
		dgtest.Resumed(800*ms, "my number is five five five"),
		dgtest.Eager(1200*ms, "my number is five five five one two one two"),
		dgtest.End(1400*ms, "my number is five five five one two one two"),
	})
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), EagerEOTThreshold: 0.5, EOTThreshold: 0.8, EOTTimeout: 3 * time.Second}
	s := open(t, f, 8000)
	want(t, s, stt.StreamUp)
	feed(t, s, 8000, speech(8000, 2*time.Second), 0)
	var kinds []string
	for len(kinds) < 5 {
		kinds = append(kinds, next(t, s).Kind.String())
	}
	if got := strings.Join(kinds, " "); got != "start-of-turn early-end-of-turn turn-resumed early-end-of-turn end-of-turn" {
		t.Fatalf("events %s", got)
	}
	q := srv.Conns()[0].Query
	if q.Get("eager_eot_threshold") != "0.5" || q.Get("eot_threshold") != "0.8" || q.Get("eot_timeout_ms") != "3000" {
		t.Fatalf("query %v", q)
	}
}

func TestFluxSocketDropMidTurnReconnects(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Script(
		[]dgtest.Step{dgtest.Start(300*ms, "I would like"), dgtest.Drop(600 * ms)},
		[]dgtest.Step{dgtest.Start(300*ms, "next"), dgtest.End(600*ms, "next Tuesday")},
	)
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), Backoff: 20 * ms}
	s := open(t, f, 8000)
	want(t, s, stt.StreamUp)
	done := make(chan struct{})
	go func() {
		defer close(done)
		feed(t, s, 8000, speech(8000, 4*time.Second), 5*ms)
	}()
	if e := want(t, s, stt.StreamStartOfTurn); e.Turn != 0 {
		t.Fatalf("first turn %+v", e)
	}
	down := want(t, s, stt.StreamDown, stt.StreamEndOfTurn)
	if down.Final || down.Err == nil {
		t.Fatalf("down %+v", down)
	}
	want(t, s, stt.StreamUp, stt.StreamEndOfTurn)
	end := want(t, s, stt.StreamEndOfTurn)
	// The second connection's turns keep counting, and its offsets are in
	// the call's audio, not the connection's.
	if end.Turn != 1 || end.Text != "next Tuesday" || end.Start < 900*ms {
		t.Fatalf("end after reconnect %+v", end)
	}
	<-done
	if n := len(srv.Conns()); n != 2 {
		t.Fatalf("%d connections", n)
	}
}

func TestFluxStallMidTurnIsGivenUp(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Script([]dgtest.Step{dgtest.Start(100*ms, "hello"), dgtest.Stall(100 * ms)})
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), StallAfter: 200 * ms, Backoff: 20 * ms}
	s := open(t, f, 8000)
	want(t, s, stt.StreamUp)
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		frame := speech(8000, 20*ms)
		for {
			select {
			case <-stop:
				return
			case <-time.After(5 * ms):
				_ = s.Write(frame)
			}
		}
	}()
	want(t, s, stt.StreamStartOfTurn)
	began := time.Now()
	down := want(t, s, stt.StreamDown)
	if !errors.Is(down.Err, deepgram.ErrFluxStalled) || down.Final {
		t.Fatalf("down %+v", down)
	}
	if d := time.Since(began); d > 2*time.Second {
		t.Fatalf("the stall took %s to notice", d)
	}
	want(t, s, stt.StreamUp) // and it dials again
}

func TestFluxNoStallOutsideATurn(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), StallAfter: 100 * ms, PingEvery: 50 * ms}
	s := open(t, f, 8000)
	want(t, s, stt.StreamUp)
	feed(t, s, 8000, speech(8000, 500*ms), 2*ms)
	select {
	case e := <-s.Events():
		t.Fatalf("a quiet connection reported %+v", e)
	case <-time.After(600 * ms):
	}
	if c := srv.Conns()[0]; c.Pings == 0 {
		t.Fatal("no pings on an idle connection")
	}
}

func TestFluxRefusedKeyIsFinalAndNeverPrinted(t *testing.T) {
	srv := dgtest.New("another-key")
	defer srv.Close()
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), Backoff: 10 * ms}
	s := open(t, f, 8000)
	down := next(t, s)
	if down.Kind != stt.StreamDown || !down.Final || !errors.Is(down.Err, deepgram.ErrFluxRefused) {
		t.Fatalf("event %+v", down)
	}
	if strings.Contains(down.Err.Error(), testKey) {
		t.Fatal("the key is in the error")
	}
	if _, ok := <-s.Events(); ok {
		t.Fatal("events not closed after the final down")
	}
	if srv.WrongKeys() != 1 {
		t.Fatalf("%d attempts with a refused key, want 1", srv.WrongKeys())
	}
	if err := s.Write(speech(8000, 20*ms)); err != nil {
		t.Fatalf("write after giving up: %v", err)
	}
}

func TestFluxGivesUpAfterReconnects(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Refuse(http.StatusServiceUnavailable, http.StatusServiceUnavailable, http.StatusServiceUnavailable, http.StatusServiceUnavailable)
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), Reconnects: 2, Backoff: 5 * ms}
	s := open(t, f, 8000)
	first := next(t, s)
	if first.Kind != stt.StreamDown || first.Final {
		t.Fatalf("first %+v", first)
	}
	var se *deepgram.StatusError
	if !errors.As(first.Err, &se) || se.Code != http.StatusServiceUnavailable {
		t.Fatalf("error %v", first.Err)
	}
	last := next(t, s) // the outage is reported once, then once more when it is final
	if last.Kind != stt.StreamDown || !last.Final {
		t.Fatalf("last %+v", last)
	}
	if _, ok := <-s.Events(); ok {
		t.Fatal("events not closed")
	}
	if n := len(srv.Conns()); n != 0 {
		t.Fatalf("%d connections got through", n)
	}
}

func TestFluxFatalErrorKeepsOnlyTheCode(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	srv.Script([]dgtest.Step{dgtest.Fatal(100*ms, "INTERNAL_SERVER_ERROR")})
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), Backoff: 10 * ms}
	s := open(t, f, 8000)
	want(t, s, stt.StreamUp)
	feed(t, s, 8000, speech(8000, 300*ms), 0)
	down := want(t, s, stt.StreamDown)
	if msg := down.Err.Error(); !strings.Contains(msg, "INTERNAL_SERVER_ERROR") || strings.Contains(msg, "scripted failure") {
		t.Fatalf("error %q", msg)
	}
	want(t, s, stt.StreamUp)
}

func TestFluxSendsLinearPCMAboveTelephoneRate(t *testing.T) {
	srv := dgtest.New(testKey)
	defer srv.Close()
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL(), Model: deepgram.FluxMultilingual, LanguageHints: []string{"en", "es"}}
	s := open(t, f, 16000)
	want(t, s, stt.StreamUp)
	feed(t, s, 16000, speech(16000, time.Second), 0)
	// 16-bit samples in whole 80 ms messages: 12 of them fit in a second,
	// and the last 40 ms waits for more audio.
	deadline := time.Now().Add(3 * time.Second)
	for srv.Conns()[0].Bytes < 30720 && time.Now().Before(deadline) {
		time.Sleep(5 * ms)
	}
	c := srv.Conns()[0]
	if c.Bytes != 30720 || c.Query.Get("encoding") != "linear16" || c.Query.Get("sample_rate") != "16000" {
		t.Fatalf("%d bytes, query %v", c.Bytes, c.Query)
	}
	if c.Query.Get("model") != "flux-general-multi" || strings.Join(c.Query["language_hint"], ",") != "en,es" {
		t.Fatalf("query %v", c.Query)
	}
}

func TestFluxCloseDuringDialReturnsAtOnce(t *testing.T) {
	// Nothing listens here, and the address drops packets rather than refusing.
	f := &deepgram.Flux{APIKey: testKey, BaseURL: "http://10.255.255.1:9", DialTimeout: 5 * time.Second}
	s, err := f.OpenStream(context.Background(), stt.StreamConfig{SampleRate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(50 * ms)
	began := time.Now()
	s.Close()
	if d := time.Since(began); d > time.Second {
		t.Fatalf("Close took %s", d)
	}
}

func TestFluxSettingsAreChecked(t *testing.T) {
	many := make([]string, deepgram.MaxKeyTerms+1)
	for i := range many {
		many[i] = "term" + strings.Repeat("x", i)
	}
	for name, f := range map[string]*deepgram.Flux{
		"no key":              {},
		"low threshold":       {APIKey: testKey, EOTThreshold: 0.4},
		"high threshold":      {APIKey: testKey, EOTThreshold: 1.1},
		"short timeout":       {APIKey: testKey, EOTTimeout: 100 * ms},
		"eager above final":   {APIKey: testKey, EagerEOTThreshold: 0.8, EOTThreshold: 0.7},
		"eager too low":       {APIKey: testKey, EagerEOTThreshold: 0.1},
		"not a flux model":    {APIKey: testKey, Model: "nova-3"},
		"hints without multi": {APIKey: testKey, LanguageHints: []string{"es"}},
		"too many terms":      {APIKey: testKey, KeyTerms: many},
		"bad base":            {APIKey: testKey, BaseURL: "ftp://example.test"},
	} {
		if err := f.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		} else if strings.Contains(err.Error(), testKey) {
			t.Errorf("%s: the key is in the error", name)
		}
	}
	ok := &deepgram.Flux{APIKey: testKey, EagerEOTThreshold: 0.5}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
	if _, err := ok.OpenStream(context.Background(), stt.StreamConfig{SampleRate: 11025}); err == nil {
		t.Fatal("11.025 kHz accepted")
	}
}

// A socket that opens and never greets was never up: its failures are one
// outage, reported once when it begins and once when it is given up.
func TestFluxThatNeverGreetsIsReportedDownOnce(t *testing.T) {
	up := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ws, err := up.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer ws.Close()
		for {
			if _, _, err := ws.ReadMessage(); err != nil {
				return
			}
		}
	}))
	defer srv.Close()
	f := &deepgram.Flux{APIKey: testKey, BaseURL: srv.URL, DialTimeout: 100 * time.Millisecond,
		Backoff: 10 * time.Millisecond, Reconnects: 3}
	s, err := f.OpenStream(context.Background(), stt.StreamConfig{SampleRate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	var downs []stt.StreamEvent
	for e := range s.Events() {
		if e.Kind != stt.StreamDown {
			t.Fatalf("event %s from a socket that never greeted", e.Kind)
		}
		downs = append(downs, e)
	}
	if len(downs) != 2 || downs[0].Final || !downs[1].Final {
		t.Fatalf("down events %+v", downs)
	}
}

// A key prints as a redaction however it is printed, alone or inside the
// client that holds it; only the Authorization header carries it.
func TestKeyNeverPrints(t *testing.T) {
	k := deepgram.Key(testKey)
	flux := &deepgram.Flux{APIKey: k}
	for _, out := range printed(t, k, flux) {
		if strings.Contains(out, testKey) || strings.Contains(out, fmt.Sprintf("%x", testKey)) {
			t.Fatalf("the key was printed: %s", out)
		}
	}
	if !strings.Contains(fmt.Sprintf("%+v", flux), "[redacted]") || deepgram.Key("").String() != "" {
		t.Fatal("no redaction marker, or an empty key printed as one")
	}
}

// printed is a key, and a value holding it, in every form a program
// prints or logs one.
func printed(t *testing.T, k deepgram.Key, holder any) []string {
	t.Helper()
	var logs bytes.Buffer
	slog.New(slog.NewJSONHandler(&logs, nil)).Info("client", "key", k, "holder", holder)
	slog.New(slog.NewTextHandler(&logs, nil)).Info("client", "key", k, "holder", holder)
	js, err := json.Marshal(struct {
		Key    deepgram.Key
		Holder any
	}{k, holder})
	if err != nil {
		t.Fatal(err)
	}
	return []string{
		fmt.Sprint(k), fmt.Sprintf("%s %v %+v %#v %q %x %X %d", k, k, k, k, k, k, k, k),
		fmt.Sprintf("%v %+v %#v", holder, holder, holder), fmt.Sprintf("%+v", struct{ V any }{holder}),
		string(js), logs.String(), k.String(), errors.New("deepgram: " + k.String()).Error(),
	}
}
