package plivo

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

const (
	testAuthID    = "MA0000000000000000"
	testAuthToken = "token-for-tests-only"
)

type seenRequest struct {
	method, path, user, pass, contentType string
	body                                  map[string]any
}

type fakePlivo struct {
	mu     sync.Mutex
	seen   []seenRequest
	status int
	reply  string
}

func (f *fakePlivo) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	user, pass, _ := r.BasicAuth()
	s := seenRequest{method: r.Method, path: r.URL.EscapedPath(), user: user, pass: pass, contentType: r.Header.Get("Content-Type")}
	if b, _ := io.ReadAll(r.Body); len(b) > 0 {
		_ = json.Unmarshal(b, &s.body)
	}
	f.mu.Lock()
	f.seen = append(f.seen, s)
	status, reply := f.status, f.reply
	f.mu.Unlock()
	if status == 0 {
		status = http.StatusAccepted
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = io.WriteString(w, reply)
}

func (f *fakePlivo) requests() []seenRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]seenRequest(nil), f.seen...)
}

func newTestClient(t *testing.T, f *fakePlivo) *Client {
	t.Helper()
	srv := httptest.NewServer(f)
	t.Cleanup(srv.Close)
	return &Client{AuthID: testAuthID, AuthToken: testAuthToken, BaseURL: srv.URL + "/", HTTP: srv.Client()}
}

func TestClientTransfer(t *testing.T) {
	f := &fakePlivo{reply: `{"message":"call transferred","api_id":"x"}`}
	c := newTestClient(t, f)
	err := c.Transfer(context.Background(), "call-uuid-1", TransferRequest{ALegURL: "https://example.com/human", ALegMethod: "POST"})
	if err != nil {
		t.Fatal(err)
	}
	rs := f.requests()
	if len(rs) != 1 {
		t.Fatalf("%d requests", len(rs))
	}
	r := rs[0]
	if r.method != "POST" || r.path != "/v1/Account/"+testAuthID+"/Call/call-uuid-1/" {
		t.Fatalf("%s %s", r.method, r.path)
	}
	if r.user != testAuthID || r.pass != testAuthToken {
		t.Fatal("basic auth not set")
	}
	if r.contentType != "application/json" {
		t.Fatalf("content type %q", r.contentType)
	}
	if r.body["legs"] != "aleg" || r.body["aleg_url"] != "https://example.com/human" || r.body["aleg_method"] != "POST" {
		t.Fatalf("body %v", r.body)
	}
	if _, ok := r.body["bleg_url"]; ok {
		t.Fatal("empty bleg_url sent")
	}
}

func TestClientTransferChecksLegs(t *testing.T) {
	f := &fakePlivo{}
	c := newTestClient(t, f)
	for _, req := range []TransferRequest{
		{},
		{Legs: "bleg", ALegURL: "https://example.com/a"},
		{Legs: "both", ALegURL: "https://example.com/a"},
		{Legs: "cleg", ALegURL: "https://example.com/a"},
		{ALegURL: "https://example.com/a", ALegMethod: "PUT"},
	} {
		if err := c.Transfer(context.Background(), "call-uuid-1", req); err == nil {
			t.Errorf("accepted %+v", req)
		}
	}
	if n := len(f.requests()); n != 0 {
		t.Fatalf("%d requests sent for bad transfers", n)
	}
}

func TestClientHangupAndStopStreams(t *testing.T) {
	f := &fakePlivo{status: http.StatusNoContent}
	c := newTestClient(t, f)
	if err := c.Hangup(context.Background(), "call-uuid-1"); err != nil {
		t.Fatal(err)
	}
	if err := c.StopStreams(context.Background(), "call-uuid-1"); err != nil {
		t.Fatal(err)
	}
	rs := f.requests()
	if len(rs) != 2 {
		t.Fatalf("%d requests", len(rs))
	}
	base := "/v1/Account/" + testAuthID + "/Call/call-uuid-1/"
	if rs[0].method != "DELETE" || rs[0].path != base {
		t.Fatalf("hangup: %s %s", rs[0].method, rs[0].path)
	}
	if rs[1].method != "DELETE" || rs[1].path != base+"Stream/" {
		t.Fatalf("stop streams: %s %s", rs[1].method, rs[1].path)
	}
	for _, r := range rs {
		if r.user != testAuthID || r.pass != testAuthToken || r.body != nil {
			t.Fatalf("request %+v", r)
		}
	}
}

func TestClientRefusesBadCallUUIDWithoutSending(t *testing.T) {
	f := &fakePlivo{}
	c := newTestClient(t, f)
	ctx := context.Background()
	for _, id := range []string{"", " ", "\t\n", " call-uuid-1", "../..", "a/b", "a?b", "a b", "."} {
		if err := c.Hangup(ctx, id); !errors.Is(err, ErrBadCallUUID) {
			t.Errorf("Hangup(%q): %v", id, err)
		}
		if err := c.StopStreams(ctx, id); !errors.Is(err, ErrBadCallUUID) {
			t.Errorf("StopStreams(%q): %v", id, err)
		}
		if err := c.Transfer(ctx, id, TransferRequest{ALegURL: "https://example.com/a"}); !errors.Is(err, ErrBadCallUUID) {
			t.Errorf("Transfer(%q): %v", id, err)
		}
		if err := c.HandOff(ctx, id, "https://example.com/a"); !errors.Is(err, ErrBadCallUUID) {
			t.Errorf("HandOff(%q): %v", id, err)
		}
	}
	if n := len(f.requests()); n != 0 {
		t.Fatalf("%d requests reached Plivo", n)
	}
}

func TestClientErrorsCarryStatusAndMessageNotToken(t *testing.T) {
	f := &fakePlivo{status: http.StatusNotFound, reply: `{"api_id":"x","error":"call not found"}`}
	c := newTestClient(t, f)
	// A hang-up on a call Plivo no longer knows has already happened.
	if err := c.Hangup(context.Background(), "call-uuid-1"); err != nil {
		t.Fatalf("hangup of an ended call: %v", err)
	}
	err := c.StopStreams(context.Background(), "call-uuid-1")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != 404 || apiErr.Message != "call not found" || apiErr.Op != "stop streams" {
		t.Fatalf("got %#v", err)
	}
	if !strings.Contains(err.Error(), "404") || !strings.Contains(err.Error(), "call not found") {
		t.Fatalf("error text %q", err)
	}

	f.mu.Lock()
	f.status, f.reply = http.StatusUnauthorized, `{"error":"bad credentials `+testAuthToken+`"}`
	f.mu.Unlock()
	err = c.StopStreams(context.Background(), "call-uuid-1")
	if err == nil || strings.Contains(err.Error(), testAuthToken) {
		t.Fatalf("token leaked or no error: %v", err)
	}
}

func TestClientNeedsCredentials(t *testing.T) {
	f := &fakePlivo{}
	srv := httptest.NewServer(f)
	defer srv.Close()
	for _, c := range []*Client{
		{AuthToken: testAuthToken, BaseURL: srv.URL},
		{AuthID: testAuthID, BaseURL: srv.URL},
		{AuthID: "MA/../x", AuthToken: testAuthToken, BaseURL: srv.URL},
	} {
		if err := c.Hangup(context.Background(), "call-uuid-1"); err == nil {
			t.Errorf("client %q accepted", c.AuthID)
		}
	}
	if n := len(f.requests()); n != 0 {
		t.Fatalf("%d requests sent", n)
	}
}

func TestClientHandOffTransfersThenStopsStream(t *testing.T) {
	f := &fakePlivo{}
	c := newTestClient(t, f)
	if err := c.HandOff(context.Background(), "call-uuid-1", "https://example.com/human"); err != nil {
		t.Fatal(err)
	}
	rs := f.requests()
	if len(rs) != 2 || rs[0].method != "POST" || !strings.HasSuffix(rs[1].path, "/Stream/") || rs[1].method != "DELETE" {
		t.Fatalf("requests %+v", rs)
	}

	// A failed transfer leaves the stream running.
	f2 := &fakePlivo{status: http.StatusBadRequest, reply: `{"error":"invalid aleg_url"}`}
	c2 := newTestClient(t, f2)
	if err := c2.HandOff(context.Background(), "call-uuid-1", "https://example.com/human"); err == nil {
		t.Fatal("want error")
	}
	if n := len(f2.requests()); n != 1 {
		t.Fatalf("%d requests after failed transfer", n)
	}
}
