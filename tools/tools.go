// Package tools answers the model's tool calls. During replay the answers
// come from the recorded call; later they go to the Python voice service.
package tools

import (
	"context"
	"errors"

	"github.com/teslashibe/voice-go/llm"
)

// Tools answers one tool call with the content the model sees as the result.
type Tools interface {
	Call(ctx context.Context, call llm.ToolCall) (string, error)
}

// Func adapts a function to Tools.
type Func func(ctx context.Context, call llm.ToolCall) (string, error)

// Call runs f.
func (f Func) Call(ctx context.Context, call llm.ToolCall) (string, error) { return f(ctx, call) }

// Batch is every tool call the model made in one round, with the
// conversation that led to them.
type Batch struct {
	// Calls are the round's calls in the order the model made them.
	Calls []llm.ToolCall
	// Messages is the conversation as the model saw it when it made the
	// calls: the system prompt, the history, the caller's words, and last
	// the assistant message holding Calls. It is a copy the tool may keep.
	Messages []llm.Message
}

// Result is the answer to one call in a Batch.
type Result struct {
	Content string // what the model sees
	Err     error  // the call failed; Content is ignored
}

// BatchCaller is a Tools that can answer a whole round in one request. When
// the Tools a turn is given implements it, the turn sends each round's
// calls together through CallBatch instead of one Call per call, so calls
// of one round always travel in the same request and each request carries
// the conversation so far. Call is still used by code that has a single
// call to make.
type BatchCaller interface {
	Tools
	// CallBatch answers every call in b, returning one Result per call in
	// the same order. An error fails every call the results don't answer;
	// a slice shorter than b.Calls fails the calls it leaves out.
	CallBatch(ctx context.Context, b Batch) ([]Result, error)
}

// BatchFunc adapts a function to BatchCaller. Its Call sends a batch of
// one call with no conversation.
type BatchFunc func(ctx context.Context, b Batch) ([]Result, error)

// CallBatch runs f.
func (f BatchFunc) CallBatch(ctx context.Context, b Batch) ([]Result, error) { return f(ctx, b) }

// Call runs f with a batch of one call.
func (f BatchFunc) Call(ctx context.Context, call llm.ToolCall) (string, error) {
	rs, err := f(ctx, Batch{Calls: []llm.ToolCall{call}})
	if err != nil {
		return "", err
	}
	if len(rs) == 0 {
		return "", ErrNoResult
	}
	return rs[0].Content, rs[0].Err
}

// ErrNoResult is the error for a call a batch answer left out.
var ErrNoResult = errors.New("tools: no result for the call")
