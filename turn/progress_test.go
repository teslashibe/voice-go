package turn_test

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
)

type progressVoice struct{}

func (progressVoice) Speak(_ context.Context, text, _ string) (<-chan tts.Chunk, error) {
	ch := make(chan tts.Chunk, 1)
	value := int16(1)
	if text == "Still checking." {
		value = 2
	}
	pcm := make([]int16, 2400)
	for i := range pcm {
		pcm[i] = value
	}
	ch <- tts.Chunk{PCM: pcm}
	close(ch)
	return ch, nil
}

func TestOptionalToolProgress(t *testing.T) {
	for _, tc := range []struct {
		name                        string
		wait                        time.Duration
		blocked, rejected, observer bool
		want                        int
	}{
		{"slow", 4 * time.Second, false, false, true, 1},
		{"fast", 500 * time.Millisecond, false, false, true, 0},
		{"blocked first write canceled by result", 4 * time.Second, true, false, true, 0},
		{"first write rejected", 4 * time.Second, false, true, true, 0},
		{"no observer still delivers", 4 * time.Second, false, false, false, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := &script{rounds: [][]llm.Event{
					{{ToolStart: "read_status"}, {ToolCalls: []llm.ToolCall{{ID: "1", Function: llm.FunctionCall{Name: "read_status", Arguments: "{}"}}}}},
					{{Text: "The result is ready."}},
				}}
				var states []turn.ToolProgressState
				delivered := 0
				resultAt := time.Duration(0)
				start := time.Now()
				progress := &turn.ToolProgress{Text: "Still checking.", Quiet: time.Second}
				if tc.observer {
					progress.OnState = func(s turn.ToolProgressState) { states = append(states, s) }
				}
				_, err := turn.Run(context.Background(), turn.Deps{Model: m, Voice: progressVoice{}, ToolProgress: func([]llm.ToolCall) *turn.ToolProgress { return progress },
					Tools:        tools.Func(func(context.Context, llm.ToolCall) (string, error) { time.Sleep(tc.wait); return `{"ok":true}`, nil }),
					OnToolResult: func(turn.ToolResult) { resultAt = time.Since(start) },
					Play: func(ctx context.Context, pcm []int16, _ string) error {
						if len(pcm) > 0 && pcm[0] == 2 {
							if tc.blocked {
								<-ctx.Done()
								return ctx.Err()
							}
							if tc.rejected {
								return errors.New("first write rejected")
							}
							delivered++
						}
						return nil
					},
				}, turn.Input{Text: "Check status.", ToolLines: map[string]turn.ToolLines{"read_status": {Start: "One moment."}}})
				if err != nil {
					t.Fatal(err)
				}
				if delivered != tc.want {
					t.Fatalf("delivered=%d states=%v", delivered, states)
				}
				if tc.blocked && resultAt != tc.wait {
					t.Fatalf("result delayed to%v", resultAt)
				}
				if tc.observer && tc.wait > time.Second {
					if len(states) != 2 || states[0] != turn.ProgressReserved {
						t.Fatalf("states%v", states)
					}
					want := turn.ProgressDelivered
					if tc.blocked || tc.rejected {
						want = turn.ProgressAbandoned
					}
					if states[1] != want {
						t.Fatalf("states%v", states)
					}
				}
			})
		})
	}
}
