package plivo

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// DefaultBaseURL is Plivo's REST API.
const DefaultBaseURL = "https://api.plivo.com"

// ErrBadCallUUID is returned, before any request is built, for an empty,
// blank or malformed call UUID. Plivo's hang-up endpoint without a UUID
// ends every call on the account.
var ErrBadCallUUID = errors.New("plivo: missing or malformed call UUID")

// Client calls Plivo's REST API for live calls. Requests use HTTP basic
// auth with AuthID and AuthToken.
type Client struct {
	AuthID    string
	AuthToken string
	// BaseURL defaults to DefaultBaseURL.
	BaseURL string
	// HTTP defaults to http.DefaultClient.
	HTTP *http.Client
}

// TransferRequest moves call legs to new XML. Legs is "aleg", "bleg" or
// "both"; left empty, it follows from which URLs are set.
type TransferRequest struct {
	Legs       string `json:"legs,omitempty"`
	ALegURL    string `json:"aleg_url,omitempty"`
	ALegMethod string `json:"aleg_method,omitempty"`
	BLegURL    string `json:"bleg_url,omitempty"`
	BLegMethod string `json:"bleg_method,omitempty"`
}

// APIError is a non-2xx answer from Plivo.
type APIError struct {
	Op      string // "transfer", "hangup" or "stop streams"
	Status  int
	Message string // Plivo's error or message field, or the start of the body
}

func (e *APIError) Error() string {
	return fmt.Sprintf("plivo: %s: HTTP %d: %s", e.Op, e.Status, e.Message)
}

// Transfer moves a live call to the XML at the given URLs
// (POST /v1/Account/{auth_id}/Call/{call_uuid}/).
func (c *Client) Transfer(ctx context.Context, callUUID string, req TransferRequest) error {
	if req.Legs == "" {
		switch {
		case req.ALegURL != "" && req.BLegURL != "":
			req.Legs = "both"
		case req.BLegURL != "":
			req.Legs = "bleg"
		default:
			req.Legs = "aleg"
		}
	}
	switch req.Legs {
	case "aleg":
		if req.ALegURL == "" {
			return errors.New("plivo: transfer of aleg needs ALegURL")
		}
	case "bleg":
		if req.BLegURL == "" {
			return errors.New("plivo: transfer of bleg needs BLegURL")
		}
	case "both":
		if req.ALegURL == "" || req.BLegURL == "" {
			return errors.New("plivo: transfer of both legs needs ALegURL and BLegURL")
		}
	default:
		return fmt.Errorf("plivo: transfer legs %q: want aleg, bleg or both", req.Legs)
	}
	for _, m := range []string{req.ALegMethod, req.BLegMethod} {
		if err := checkMethod(m); err != nil {
			return fmt.Errorf("plivo: transfer: %w", err)
		}
	}
	return c.do(ctx, "transfer", http.MethodPost, callUUID, "", req)
}

// Hangup ends a live call (DELETE /v1/Account/{auth_id}/Call/{call_uuid}/).
// It refuses an empty call UUID: Plivo would hang up every call.
// A call Plivo no longer knows (404) has already ended, so that counts as
// success.
func (c *Client) Hangup(ctx context.Context, callUUID string) error {
	err := c.do(ctx, "hangup", http.MethodDelete, callUUID, "", nil)
	var apiErr *APIError
	if errors.As(err, &apiErr) && apiErr.Status == http.StatusNotFound {
		return nil
	}
	return err
}

// StopStreams stops every audio stream on a call
// (DELETE /v1/Account/{auth_id}/Call/{call_uuid}/Stream/).
func (c *Client) StopStreams(ctx context.Context, callUUID string) error {
	return c.do(ctx, "stop streams", http.MethodDelete, callUUID, "Stream/", nil)
}

// HandOff moves a streaming call to the XML at alegURL (fetched with POST),
// for example a Dial to a person, then stops its streams, in the order
// Plivo's guide gives.
func (c *Client) HandOff(ctx context.Context, callUUID, alegURL string) error {
	if err := c.Transfer(ctx, callUUID, TransferRequest{Legs: "aleg", ALegURL: alegURL, ALegMethod: http.MethodPost}); err != nil {
		return err
	}
	return c.StopStreams(ctx, callUUID)
}

// validID accepts letters, digits, '-' and '_' only, so an ID can't be
// empty or change the request path.
func validID(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !('a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || c == '-' || c == '_') {
			return false
		}
	}
	return true
}

func (c *Client) do(ctx context.Context, op, method, callUUID, suffix string, body any) error {
	if !validID(strings.TrimSpace(callUUID)) || callUUID != strings.TrimSpace(callUUID) {
		return fmt.Errorf("%w (%s)", ErrBadCallUUID, op)
	}
	if !validID(c.AuthID) {
		return fmt.Errorf("plivo: %s: missing or malformed auth ID", op)
	}
	if c.AuthToken == "" {
		return fmt.Errorf("plivo: %s: missing auth token", op)
	}
	base := c.BaseURL
	if base == "" {
		base = DefaultBaseURL
	}
	u := strings.TrimRight(base, "/") + "/v1/Account/" + c.AuthID + "/Call/" + callUUID + "/" + suffix

	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return err
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, u, rd)
	if err != nil {
		return fmt.Errorf("plivo: %s: %w", op, err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", "voice-go")
	req.SetBasicAuth(c.AuthID, c.AuthToken)

	hc := c.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	resp, err := hc.Do(req)
	if err != nil {
		return fmt.Errorf("plivo: %s: %s", op, c.redact(err.Error()))
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return nil
	}
	return &APIError{Op: op, Status: resp.StatusCode, Message: c.redact(apiMessage(data))}
}

// apiMessage pulls Plivo's error text out of a response body.
func apiMessage(data []byte) string {
	var v map[string]any
	if json.Unmarshal(data, &v) == nil {
		for _, k := range []string{"error", "message"} {
			switch m := v[k].(type) {
			case string:
				if m != "" {
					return m
				}
			case nil:
			default:
				b, _ := json.Marshal(m)
				return string(b)
			}
		}
	}
	s := strings.TrimSpace(string(data))
	if len(s) > 300 {
		s = s[:300] + "..."
	}
	if s == "" {
		s = "(empty body)"
	}
	return s
}

// redact removes the auth token from text that ends up in an error.
func (c *Client) redact(s string) string {
	if c.AuthToken == "" {
		return s
	}
	return strings.ReplaceAll(s, c.AuthToken, "[redacted]")
}
