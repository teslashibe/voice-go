package turn

import (
	"strings"

	"github.com/teslashibe/voice-go/llm"
)

// HeardMessages returns the turn's messages as the caller heard them. heard
// reports whether a mark was played to the caller. Each assistant message
// keeps only its sentences that were heard; one with no words heard and no
// tool calls is left out. Tool calls, tool results and the caller's own
// words are always kept. When the turn ran to the end and every sentence was
// heard, messages come back unchanged.
func (r Result) HeardMessages(heard func(mark string) bool) []llm.Message {
	type count struct {
		total int
		texts []string
	}
	per := map[int]*count{}
	for _, s := range r.Sentences {
		if s.Kind != KindReply || s.Message < 0 {
			continue
		}
		c := per[s.Message]
		if c == nil {
			c = &count{}
			per[s.Message] = c
		}
		c.total++
		if s.Mark != "" && heard(s.Mark) {
			c.texts = append(c.texts, s.Text)
		}
	}
	out := make([]llm.Message, 0, len(r.Messages))
	for i, m := range r.Messages {
		if m.Role != "assistant" {
			out = append(out, m)
			continue
		}
		c := per[i]
		switch {
		case c == nil:
			m.Content = "" // nothing of it was spoken
		case len(c.texts) == c.total && !r.Cancelled:
			// all heard: keep the model's exact words
		default:
			m.Content = strings.Join(c.texts, " ")
		}
		if m.Content == "" && len(m.ToolCalls) == 0 {
			continue
		}
		out = append(out, m)
	}
	return out
}
