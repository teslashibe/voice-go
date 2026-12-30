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

func TestClientCreateCallHappyPath(t *testing.T) {
	f := &fakePlivo{
		status: http.StatusCreated,
		reply:  `{"message":"call fired","request_uuid":"req-uuid-123","api_id":"api-456"}`,
	}
	c := newTestClient(t, f)
	resp, err := c.CreateCall(context.Background(), CreateCallRequest{
		From:        "+15551000001",
		To:          "+15552000002",
		AnswerURL:   "https://example.com/plivo/answer",
		HangupURL:   "https://example.com/plivo/hangup",
		RingTimeout: 30,
		TimeLimit:   600,
		SipHeaders:  map[string]string{"X-PH-CallToken": "tok1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.RequestUUID != "req-uuid-123" || resp.APIID != "api-456" || resp.Message != "call fired" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	rs := f.requests()
	if len(rs) != 1 {
		t.Fatalf("%d requests", len(rs))
	}
	r := rs[0]
	if r.method != "POST" || r.path != "/v1/Account/"+testAuthID+"/Call/" {
		t.Fatalf("%s %s", r.method, r.path)
	}
	if r.user != testAuthID || r.pass != testAuthToken {
		t.Fatal("basic auth not set")
	}
	if r.contentType != "application/json" {
		t.Fatalf("content type %q", r.contentType)
	}
	if r.body["from"] != "+15551000001" || r.body["to"] != "+15552000002" {
		t.Fatalf("from/to %v", r.body)
	}
	if r.body["answer_url"] != "https://example.com/plivo/answer" || r.body["answer_method"] != "POST" {
		t.Fatalf("answer %v", r.body)
	}
	if r.body["hangup_url"] != "https://example.com/plivo/hangup" || r.body["hangup_method"] != "POST" {
		t.Fatalf("hangup %v", r.body)
	}
	if r.body["ring_timeout"] != float64(30) || r.body["time_limit"] != float64(600) {
		t.Fatalf("timeouts %v", r.body)
	}
}

func TestClientCreateCallValidatesRequiredFields(t *testing.T) {
	f := &fakePlivo{status: http.StatusCreated, reply: `{"request_uuid":"req-1"}`}
	c := newTestClient(t, f)
	for _, req := range []CreateCallRequest{
		{},
		{To: "+15552000002", AnswerURL: "https://example.com/answer"},
		{From: "  ", To: "+15552000002", AnswerURL: "https://example.com/answer"},
		{From: "+15551000001", AnswerURL: "https://example.com/answer"},
		{From: "+15551000001", To: "+15552000002"},
		{From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/answer", AnswerMethod: "PUT"},
		{From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/answer", HangupMethod: "DELETE"},
		{From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/answer", RingTimeout: -1},
		{From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/answer", TimeLimit: -1},
	} {
		if _, err := c.CreateCall(context.Background(), req); err == nil {
			t.Errorf("accepted invalid CreateCallRequest: %+v", req)
		}
	}
	if n := len(f.requests()); n != 0 {
		t.Fatalf("%d requests sent for invalid inputs", n)
	}
}

func TestClientCreateCallErrors(t *testing.T) {
	req := CreateCallRequest{
		From:      "+15551000001",
		To:        "invalid-number",
		AnswerURL: "https://example.com/plivo/answer",
	}

	for _, tc := range []struct {
		name   string
		status int
		reply  string
		wantOp bool
	}{
		{
			name:   "400 invalid number",
			status: http.StatusBadRequest,
			reply:  `{"api_id":"x","error":"invalid destination number"}`,
			wantOp: true,
		},
		{
			name:   "401 unauthorized",
			status: http.StatusUnauthorized,
			reply:  `{"error":"authentication failed ` + testAuthToken + `"}`,
			wantOp: true,
		},
		{
			name:   "503 service unavailable",
			status: http.StatusServiceUnavailable,
			reply:  `{"error":"carrier unavailable"}`,
			wantOp: true,
		},
		{
			name:   "201 missing request_uuid",
			status: http.StatusCreated,
			reply:  `{"message":"call fired","api_id":"x"}`,
			wantOp: false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakePlivo{status: tc.status, reply: tc.reply}
			c := newTestClient(t, f)
			_, err := c.CreateCall(context.Background(), req)
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if strings.Contains(err.Error(), testAuthToken) {
				t.Fatalf("token leaked in error: %v", err)
			}
			if tc.wantOp {
				var apiErr *APIError
				if !errors.As(err, &apiErr) || apiErr.Status != tc.status || apiErr.StatusCode() != tc.status || apiErr.Op != "create call" {
					t.Fatalf("got %#v, want APIError with status %d", err, tc.status)
				}
			}
		})
	}
}

// Zero ring_timeout and time_limit are left out, so Plivo's defaults apply
// (120 s of ringing, a 4 h call from the answer); the methods default to
// POST; hangup_method is not sent without hangup_url.
func TestClientCreateCallZeroTimeoutsAndMethodDefaults(t *testing.T) {
	base := CreateCallRequest{From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/plivo/answer"}
	for _, tc := range []struct {
		name   string
		req    CreateCallRequest
		want   map[string]any
		absent []string
	}{
		{
			name:   "zero timeouts left to Plivo",
			req:    base,
			want:   map[string]any{"answer_method": "POST"},
			absent: []string{"ring_timeout", "time_limit", "hangup_url", "hangup_method"},
		},
		{
			name: "set timeouts are sent",
			req:  CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, RingTimeout: 30, TimeLimit: 600},
			want: map[string]any{"ring_timeout": float64(30), "time_limit": float64(600)},
		},
		{
			name: "hangup_url defaults its method to POST",
			req:  CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, HangupURL: "https://example.com/plivo/hangup"},
			want: map[string]any{"hangup_url": "https://example.com/plivo/hangup", "hangup_method": "POST"},
		},
		{
			name: "hangup method can be GET",
			req:  CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, HangupURL: "https://example.com/plivo/hangup", HangupMethod: "GET"},
			want: map[string]any{"hangup_method": "GET"},
		},
		{
			name:   "a hangup method without a hangup URL is not sent",
			req:    CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, HangupMethod: "POST"},
			want:   map[string]any{"answer_method": "POST"},
			absent: []string{"hangup_url", "hangup_method"},
		},
		{
			name:   "a blank hangup URL counts as none",
			req:    CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, HangupURL: "  ", HangupMethod: "GET"},
			want:   map[string]any{"answer_method": "POST"},
			absent: []string{"hangup_url", "hangup_method"},
		},
		{
			name: "answer method can be GET",
			req:  CreateCallRequest{From: base.From, To: base.To, AnswerURL: base.AnswerURL, AnswerMethod: "GET"},
			want: map[string]any{"answer_method": "GET"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakePlivo{status: http.StatusCreated, reply: `{"request_uuid":"req-1"}`}
			c := newTestClient(t, f)
			if _, err := c.CreateCall(context.Background(), tc.req); err != nil {
				t.Fatal(err)
			}
			rs := f.requests()
			if len(rs) != 1 {
				t.Fatalf("%d requests", len(rs))
			}
			for k, want := range tc.want {
				if got := rs[0].body[k]; got != want {
					t.Errorf("body[%q] = %v, want %v", k, got, want)
				}
			}
			for _, k := range tc.absent {
				if _, ok := rs[0].body[k]; ok {
					t.Errorf("body[%q] = %v, want it left out", k, rs[0].body[k])
				}
			}
		})
	}
}

// Neither the auth token nor the auth ID appears in an error, whether
// Plivo's answer carries one or the request never got there.
func TestClientErrorsCarryNoCredentials(t *testing.T) {
	// Plivo's error text echoes both.
	f := &fakePlivo{status: http.StatusForbidden, reply: `{"error":"account ` + testAuthID + ` with token ` + testAuthToken + ` is locked"}`}
	c := newTestClient(t, f)
	_, err := c.CreateCall(context.Background(), CreateCallRequest{
		From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/plivo/answer",
	})
	if err == nil {
		t.Fatal("want an error")
	}
	for _, secret := range []string{testAuthToken, testAuthID} {
		if strings.Contains(err.Error(), secret) {
			t.Fatalf("%q in error %q", secret, err)
		}
	}
	if !strings.Contains(err.Error(), "is locked") {
		t.Fatalf("the rest of Plivo's message is kept: %q", err)
	}

	// A request that cannot be sent: its URL carries the auth ID.
	srv := httptest.NewServer(f)
	url := srv.URL
	srv.Close()
	c = &Client{AuthID: testAuthID, AuthToken: testAuthToken, BaseURL: url}
	_, err = c.CreateCall(context.Background(), CreateCallRequest{
		From: "+15551000001", To: "+15552000002", AnswerURL: "https://example.com/plivo/answer",
	})
	if err == nil {
		t.Fatal("want an error")
	}
	if strings.Contains(err.Error(), testAuthID) || strings.Contains(err.Error(), testAuthToken) {
		t.Fatalf("credentials in transport error %q", err)
	}
	if !strings.Contains(err.Error(), "create call") || !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("error %q lost its operation or its redacted URL", err)
	}
	if err := c.Hangup(context.Background(), "call-uuid-1"); err == nil || strings.Contains(err.Error(), testAuthID) {
		t.Fatalf("hangup error %q", err)
	}
}
