// Package llm streams the agent's next message from an OpenAI-style chat
// completions server, as served by vLLM, including tool calls.
package llm

import (
	"context"
	"encoding/json"
)

// Message is one entry of the conversation in OpenAI's chat format.
type Message struct {
	Role       string     `json:"role"` // system, user, assistant, tool
	Content    string     `json:"content"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty"`
}

// ToolCall is a function call the model asked for.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"` // always "function"
	Function FunctionCall `json:"function"`
	// Extra is provider data that must go back with the call on the next
	// turn: Gemini puts its thought_signature here (extra_content.google).
	Extra json.RawMessage `json:"extra_content,omitempty"`
}

// FunctionCall is the name and JSON arguments of a tool call.
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Tool describes a function the model may call.
type Tool struct {
	Type     string       `json:"type"` // "function"
	Function ToolFunction `json:"function"`
}

// ToolFunction is a tool's name, description and JSON Schema parameters.
type ToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

// Request is one model call.
type Request struct {
	Messages  []Message
	Tools     []Tool
	MaxTokens int
	// Temperature is sent when set; nil leaves the server's default.
	Temperature *float64
	// Extra holds more top-level fields for the request body, for options
	// the client has no field for, such as a server's cache salt. A field
	// the client already sends (model, messages, stream, max_tokens, the
	// reasoning settings and any other it set) keeps the client's value,
	// and Extra's entry for it is dropped. Each value must encode as JSON.
	Extra map[string]any
}

// Event is one piece of a streamed answer. Exactly one of Text, ToolCalls,
// ToolStart and Err is set.
type Event struct {
	Text      string     // a text delta
	ToolCalls []ToolCall // all tool calls, sent once when the stream finishes
	// ToolStart is a tool's name, sent as soon as the stream names it, so the
	// turn can speak that tool's start message before the call is complete
	ToolStart string
	Err       error
	// Injected marks an event the model did not send: one a Model that
	// wraps another put into the stream itself, such as a ToolStart that
	// only makes the turn say a holding line while the model is slow, or a
	// fixed line sent as Text when the model ran out of time. A turn acts
	// on it like any other event, but does not take it for the model's
	// first token (turn.Timing.FirstToken). The clients in this package
	// never set it.
	Injected bool
}

// Model streams the next assistant message.
type Model interface {
	// Stream returns a channel that yields text deltas as they arrive, then
	// the tool calls if any, and closes when the answer is complete.
	Stream(ctx context.Context, req Request) (<-chan Event, error)
}
