package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// OpenAI is a Model backed by an OpenAI-style /chat/completions endpoint.
type OpenAI struct {
	BaseURL string // ends in /v1
	Model   string
	HTTP    *http.Client
	// Thinking turns the model's reasoning phase on. Off for phone turns.
	Thinking bool
	// FillThoughtSignature gives each earlier tool call without provider
	// data Gemini's documented placeholder signature, which Vertex requires
	// on function calls in the history (Google-hosted models only).
	FillThoughtSignature bool

	// APIKey, when set, is sent as a bearer token.
	APIKey string
	// ReasoningStyle says how the reasoning setting is sent: the zero value,
	// ReasoningVLLM, sends Thinking as chat_template_kwargs.enable_thinking,
	// as before.
	ReasoningStyle ReasoningStyle
	// ReasoningEffort is the reasoning effort to ask for, such as "none",
	// "low" or "high"; empty asks for nothing. With ReasoningVLLM it goes
	// out as reasoning_effort beside enable_thinking, which keeps models
	// that always reason, such as gpt-oss, short. With ReasoningOpenAI it is
	// reasoning_effort, and with ReasoningOpenRouter it is reasoning.effort.
	// Those two styles do not read Thinking: set "none" to turn reasoning
	// off where the model allows it, and leave it empty for a model whose
	// reasoning is mandatory, which refuses "none".
	ReasoningEffort string

	// BackupURL, when set, is a second server (ending in /v1) tried once
	// when the primary fails before its first token: it cannot be reached,
	// it answers 5xx, or its stream breaks before anything was sent on. A
	// 4xx refusal is not retried. BackupModel names the model there (empty
	// uses Model) and BackupAPIKey its bearer token (empty sends none). The
	// backup gets the same reasoning settings as the primary.
	BackupURL    string
	BackupModel  string
	BackupAPIKey string

	// ResponseHeaderTimeout is how long a request waits for the server's
	// response headers when HTTP is nil, in the client NewHTTPClient makes.
	// Zero uses DefaultResponseHeaderTimeout; a negative value waits as long
	// as ctx allows. When HTTP is set, its own settings apply instead.
	ResponseHeaderTimeout time.Duration

	// FirstTokenTimeout is how long one Stream call may take to yield its
	// first event (text, a tool's name or tool calls), from when Stream is
	// called: connecting, the wait for headers and a move to the backup all
	// count. A call that misses it is cancelled and fails with
	// ErrFirstTokenTimeout, as Stream's error when no server had answered
	// and as the stream's error event otherwise. The backup is not tried
	// once it has passed, so with a backup keep ResponseHeaderTimeout below
	// it. Zero or less sets no limit beyond ctx.
	FirstTokenTimeout time.Duration
	// ReplyTimeout is how long one Stream call may take for its whole
	// answer, counted from the same moment. A call that misses it is
	// cancelled and its stream ends with an ErrReplyTimeout error event,
	// after whatever it had already yielded. Zero or less sets no limit
	// beyond ctx.
	ReplyTimeout time.Duration
}

// ReasoningStyle is how a server expects to be told about reasoning.
type ReasoningStyle int

const (
	// ReasoningVLLM sends chat_template_kwargs.enable_thinking, as vLLM and
	// SGLang read it, plus reasoning_effort when ReasoningEffort is set.
	ReasoningVLLM ReasoningStyle = iota
	// ReasoningOpenAI sends the top-level reasoning_effort only, for servers
	// that refuse fields they don't know.
	ReasoningOpenAI
	// ReasoningOpenRouter sends OpenRouter's reasoning object,
	// {"effort": ReasoningEffort}.
	ReasoningOpenRouter
)

// DefaultResponseHeaderTimeout is the response-header wait of the client
// used when OpenAI.HTTP is nil. It is long because a server loading a large
// model into memory can take most of a minute to answer; a voice pipeline
// with a backup may want it shorter, so the backup answers in time.
const DefaultResponseHeaderTimeout = 90 * time.Second

// DialTimeout is how long NewHTTPClient's client waits to connect, so a
// server that cannot be reached fails fast and the backup can still answer.
const DialTimeout = 5 * time.Second

// NewHTTPClient returns a client for chat servers: it connects within
// DialTimeout, finishes the TLS handshake within 5 s, and waits up to
// responseHeaderTimeout for the response headers (no limit when it is 0 or
// less). It sets no overall timeout, which would cut a long answer off;
// bound each call with its context.
func NewHTTPClient(responseHeaderTimeout time.Duration) *http.Client {
	return &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: DialTimeout, KeepAlive: 30 * time.Second}).DialContext,
		TLSHandshakeTimeout:   5 * time.Second,
		ResponseHeaderTimeout: max(responseHeaderTimeout, 0),
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
	}}
}

// clients holds one shared client per header timeout, so connections are
// reused across calls.
var (
	clientsMu sync.Mutex
	clients   = map[time.Duration]*http.Client{}
)

func (c *OpenAI) client() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	wait := c.ResponseHeaderTimeout
	switch {
	case wait == 0:
		wait = DefaultResponseHeaderTimeout
	case wait < 0:
		wait = 0
	}
	clientsMu.Lock()
	defer clientsMu.Unlock()
	hc := clients[wait]
	if hc == nil {
		hc = NewHTTPClient(wait)
		clients[wait] = hc
	}
	return hc
}

var _ Model = (*OpenAI)(nil)

type chatBody struct {
	Model              string         `json:"model"`
	Messages           []Message      `json:"messages"`
	Tools              []Tool         `json:"tools,omitempty"`
	Stream             bool           `json:"stream"`
	MaxTokens          int            `json:"max_tokens,omitempty"`
	Temperature        *float64       `json:"temperature,omitempty"`
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	ReasoningEffort    string         `json:"reasoning_effort,omitempty"`
	Reasoning          map[string]any `json:"reasoning,omitempty"`
}

type chunk struct {
	Choices []struct {
		Delta struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Index    int             `json:"index"`
				ID       string          `json:"id"`
				Extra    json.RawMessage `json:"extra_content"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
}

// Stream starts the request and returns events as the server sends them.
// When the primary server fails before its first token and BackupURL is
// set, the request goes once to the backup instead.
func (c *OpenAI) Stream(ctx context.Context, req Request) (<-chan Event, error) {
	msgs := req.Messages
	if c.FillThoughtSignature {
		msgs = FillSignatures(msgs)
	}
	servers := c.servers()
	lim := c.limits(ctx)
	resp, at, err := c.open(lim.ctx, servers, 0, msgs, req)
	if err != nil {
		if late := lim.passed(); late != nil && ctx.Err() == nil {
			err = late
		}
		lim.stop()
		return nil, err
	}
	out := make(chan Event, 16)
	go func() {
		defer close(out)
		defer lim.stop()
		for {
			sent, complete, err := read(lim.ctx, resp.Body, out, lim.token)
			if complete {
				return
			}
			if err != nil && !sent && at+1 < len(servers) && lim.ctx.Err() == nil {
				// The stream broke before its first token: try the backup.
				var berr error
				if resp, at, berr = c.open(lim.ctx, servers, at+1, msgs, req); berr == nil {
					continue
				}
				err = fmt.Errorf("%w (backup: %w)", err, berr)
			}
			if late := lim.passed(); late != nil {
				err = late // a time limit ended the call, not the server
			}
			if err != nil && ctx.Err() == nil {
				send(ctx, out, Event{Err: err})
			}
			return
		}
	}()
	return out, nil
}

// server is one place to send the request.
type server struct {
	url, model, key string
}

// servers are where to try, in order: the primary, then the backup when
// there is one.
func (c *OpenAI) servers() []server {
	list := []server{{c.BaseURL, c.Model, c.APIKey}}
	if c.BackupURL != "" {
		model := c.BackupModel
		if model == "" {
			model = c.Model
		}
		list = append(list, server{c.BackupURL, model, c.BackupAPIKey})
	}
	return list
}

// open sends the request to servers[from], and on to the next one while a
// server cannot be reached or answers 5xx. at is the server that answered.
func (c *OpenAI) open(ctx context.Context, servers []server, from int, msgs []Message, req Request) (resp *http.Response, at int, err error) {
	var failed error
	for at = from; at < len(servers); at++ {
		resp, err = c.post(ctx, servers[at], msgs, req)
		if err == nil {
			return resp, at, nil
		}
		if failed != nil {
			err = fmt.Errorf("%w (backup: %w)", failed, err)
		}
		if ctx.Err() != nil || !failover(err) {
			return nil, at, err
		}
		failed = err
	}
	return nil, at, err
}

// post sends the request to one server and checks its status.
func (c *OpenAI) post(ctx context.Context, s server, msgs []Message, req Request) (*http.Response, error) {
	b := chatBody{
		Model: s.model, Messages: msgs, Tools: req.Tools, Stream: true,
		MaxTokens: req.MaxTokens, Temperature: req.Temperature,
	}
	c.reasoning(&b)
	body, err := json.Marshal(b)
	if err != nil {
		return nil, err
	}
	if body, err = withExtra(body, req.Extra); err != nil {
		return nil, err
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.url+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	if s.key != "" {
		hreq.Header.Set("Authorization", "Bearer "+s.key)
	}
	resp, err := c.client().Do(hreq)
	if err != nil {
		return nil, &connError{err: err}
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, &statusError{code: resp.StatusCode}
	}
	return resp, nil
}

// withExtra adds extra's fields to the JSON object body, leaving every
// field body already has as it is.
func withExtra(body []byte, extra map[string]any) ([]byte, error) {
	if len(extra) == 0 {
		return body, nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return nil, err
	}
	for k, v := range extra {
		if _, set := fields[k]; set {
			continue
		}
		raw, err := json.Marshal(v)
		if err != nil {
			return nil, fmt.Errorf("llm: extra field %q: %w", k, err)
		}
		fields[k] = raw
	}
	return json.Marshal(fields)
}

// reasoning puts the reasoning setting in b the way ReasoningStyle says.
func (c *OpenAI) reasoning(b *chatBody) {
	switch c.ReasoningStyle {
	case ReasoningOpenAI:
		b.ReasoningEffort = c.ReasoningEffort
	case ReasoningOpenRouter:
		if c.ReasoningEffort != "" {
			b.Reasoning = map[string]any{"effort": c.ReasoningEffort}
		}
	default:
		b.ChatTemplateKwargs = map[string]any{"enable_thinking": c.Thinking}
		b.ReasoningEffort = c.ReasoningEffort
	}
}

// statusError is an answer other than 200 OK. Only the status is kept: the
// body can echo the prompt.
type statusError struct{ code int }

func (e *statusError) Error() string { return fmt.Sprintf("llm: status %d", e.code) }

// connError is a request that got no answer.
type connError struct{ err error }

func (e *connError) Error() string { return "llm: " + e.err.Error() }
func (e *connError) Unwrap() error { return e.err }

// failover reports whether a failed request should go to the backup: the
// server could not be reached or sent no headers in time, or answered 5xx.
// The caller checks its own context first: net/http's header timeout also
// reads as context.DeadlineExceeded, so the error alone can't tell.
func failover(err error) bool {
	var se *statusError
	var ce *connError
	if errors.As(err, &se) {
		return se.code >= 500
	}
	return errors.As(err, &ce)
}

// read passes one server's stream on to out and closes body. sent reports
// whether any event was sent, and complete whether the stream was passed on
// to its end (an answer it could not decode ends it with an error event).
// It returns an error only when reading the stream failed, so the caller can
// still try the backup. It stops, with neither, when ctx ends or inTime says
// an event came too late: inTime is asked before each event is sent.
func read(ctx context.Context, body io.ReadCloser, out chan<- Event, inTime func() bool) (sent, complete bool, _ error) {
	defer body.Close()
	emit := func(ev Event) bool {
		if !inTime() || !send(ctx, out, ev) {
			return false
		}
		sent = true
		return true
	}
	calls := map[int]*ToolCall{}
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var ch chunk
		if err := json.Unmarshal([]byte(data), &ch); err != nil {
			told := emit(Event{Err: fmt.Errorf("llm: decode stream chunk")})
			return sent, told, nil
		}
		for _, choice := range ch.Choices {
			if t := choice.Delta.Content; t != "" {
				if !emit(Event{Text: t}) {
					return sent, false, nil
				}
			}
			for _, d := range choice.Delta.ToolCalls {
				tc := calls[d.Index]
				if tc == nil {
					tc = &ToolCall{Type: "function"}
					calls[d.Index] = tc
				}
				if d.ID != "" {
					tc.ID = d.ID
				}
				if len(d.Extra) > 0 && string(d.Extra) != "null" {
					tc.Extra = d.Extra
				}
				named := tc.Function.Name != ""
				tc.Function.Name += d.Function.Name
				tc.Function.Arguments += d.Function.Arguments
				if !named && tc.Function.Name != "" {
					if !emit(Event{ToolStart: tc.Function.Name}) {
						return sent, false, nil
					}
				}
			}
		}
	}
	if err := sc.Err(); err != nil {
		if ctx.Err() != nil {
			return sent, false, nil // cut off: the tool calls so far are not whole
		}
		return sent, false, fmt.Errorf("llm: read stream: %w", err)
	}
	if len(calls) > 0 {
		idx := make([]int, 0, len(calls))
		for i := range calls {
			idx = append(idx, i)
		}
		sort.Ints(idx)
		list := make([]ToolCall, 0, len(idx))
		for _, i := range idx {
			list = append(list, *calls[i])
		}
		if !emit(Event{ToolCalls: list}) {
			return sent, false, nil
		}
	}
	return sent, true, nil
}

func send(ctx context.Context, out chan<- Event, ev Event) bool {
	select {
	case out <- ev:
		return true
	case <-ctx.Done():
		return false
	}
}

// SkipSignature is the placeholder Google documents for function calls in a
// history that a Gemini model didn't write.
var SkipSignature = json.RawMessage(`{"google":{"thought_signature":"skip_thought_signature_validator"}}`)

// FillSignatures returns a copy of msgs where every tool call without
// provider data carries SkipSignature.
func FillSignatures(msgs []Message) []Message {
	out := make([]Message, len(msgs))
	copy(out, msgs)
	for i, m := range out {
		if len(m.ToolCalls) == 0 {
			continue
		}
		tcs := make([]ToolCall, len(m.ToolCalls))
		copy(tcs, m.ToolCalls)
		for k := range tcs {
			if len(tcs[k].Extra) == 0 {
				tcs[k].Extra = SkipSignature
			}
		}
		out[i].ToolCalls = tcs
	}
	return out
}
