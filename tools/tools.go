// Package tools answers the model's tool calls. During replay the answers
// come from the recorded call; later they go to the Python voice service.
package tools

import (
	"context"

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
