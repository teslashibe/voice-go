package session

import "context"

// Line is one connection carrying a single call: a phone call through a
// carrier's media stream, or an app's WebSocket. Transports implement it;
// the session drives it.
//
// Every frame a Line gives or takes is mono 16-bit PCM at SampleRate. A
// transport converts to and from its wire format (μ-law, L16, Opus) itself.
type Line interface {
	// SampleRate is the rate of every PCM frame the line gives and takes.
	SampleRate() int

	// Inbound delivers the caller's audio in order. It closes when the
	// caller's audio ends, for any reason.
	Inbound() <-chan []int16

	// Play queues agent audio. When the caller has heard everything queued
	// up to and including this chunk, Played reports mark. An empty mark
	// asks for no report. Play may block to keep the queue short, and
	// returns early when ctx ends.
	Play(ctx context.Context, pcm []int16, mark string) error

	// Played reports marks in the order the caller heard them.
	Played() <-chan string

	// Clear drops every queued chunk the caller hasn't heard yet. A mark the
	// far end had not confirmed when Clear was called is never reported, even
	// if it is acknowledged late. A mark already confirmed stays readable on
	// Played, because the caller heard it.
	Clear(ctx context.Context) error

	// Hangup ends the call.
	Hangup(ctx context.Context) error

	// Done closes once the line is gone, whoever ended it.
	Done() <-chan struct{}
}
