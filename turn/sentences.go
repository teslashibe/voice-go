package turn

import (
	"strings"
	"unicode"
)

// abbreviations end in a period without ending a sentence.
var abbreviations = []string{"dr.", "mr.", "mrs.", "ms.", "st.", "sr.", "jr.", "a.m.", "p.m.", "e.g.", "i.e.", "vs."}

// splitter cuts streamed text into sentences, so the voice can start on the
// first sentence while the model is still writing the rest. The very first
// chunk may also end at a comma once it holds firstClauseMin characters, so
// the caller hears "Sure, ..." without waiting for the whole sentence.
type splitter struct {
	buf                 strings.Builder
	emitted             bool
	canSplitFirstClause func(string) bool
}

const firstClauseMin = 12

// push adds a text delta and returns the sentences it completed.
func (s *splitter) push(delta string) []string {
	s.buf.WriteString(delta)
	text := s.buf.String()
	var out []string
	start := 0
	for i := 0; i < len(text); i++ {
		c := text[i]
		firstClause := c == ',' && !s.emitted && len(out) == 0 && i-start >= firstClauseMin
		if firstClause && s.canSplitFirstClause != nil {
			firstClause = s.canSplitFirstClause(strings.TrimSpace(text[start:i]))
		}
		if c != '.' && c != '?' && c != '!' && !firstClause {
			continue
		}
		// A sentence ends at punctuation followed by a space we have seen.
		if i+1 >= len(text) || !unicode.IsSpace(rune(text[i+1])) {
			continue
		}
		cand := strings.TrimSpace(text[start : i+1])
		if c == '.' && endsWithAbbreviation(cand) {
			continue
		}
		if cand != "" {
			out = append(out, cand)
			s.emitted = true
		}
		start = i + 1
	}
	rest := text[start:]
	s.buf.Reset()
	s.buf.WriteString(rest)
	return out
}

// flush returns whatever is left once the stream ends.
func (s *splitter) flush() string {
	rest := strings.TrimSpace(s.buf.String())
	s.buf.Reset()
	return rest
}

func endsWithAbbreviation(s string) bool {
	low := strings.ToLower(s)
	for _, a := range abbreviations {
		if strings.HasSuffix(low, " "+a) || low == a {
			return true
		}
	}
	return false
}

// stripThink removes an empty or leftover reasoning block some chat
// templates emit even with thinking off.
func stripThink(s string) string {
	for {
		i := strings.Index(s, "<think>")
		if i < 0 {
			return s
		}
		j := strings.Index(s[i:], "</think>")
		if j < 0 {
			return s[:i]
		}
		s = s[:i] + s[i+j+len("</think>"):]
	}
}

// SplitSentences cuts a whole text into the sentences a turn speaks one by
// one. Fixed lines are split this way, so a line cache keyed by sentence
// serves them.
func SplitSentences(text string) []string {
	s := splitter{emitted: true} // no early cut at a comma
	out := s.push(text + " ")
	if rest := s.flush(); rest != "" {
		out = append(out, rest)
	}
	return out
}
