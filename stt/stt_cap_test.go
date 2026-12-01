package stt

import "testing"

func TestMaxTokensScalesWithAudio(t *testing.T) {
	if got := MaxTokens(0); got != 24 {
		t.Fatalf("empty: %d", got)
	}
	if got := MaxTokens(10 * 16000); got != 184 {
		t.Fatalf("10 s: %d", got)
	}
}
