// Package deepgram talks to Deepgram's hosted speech services: Flux for
// streaming transcription with end-of-turn detection (Flux), the
// pre-recorded API for transcribing one finished utterance (Batch), and
// Flux text to speech (Voice).
//
// Every request opts out of Deepgram's Model Improvement Program
// (mip_opt_out=true), which Deepgram documents as keeping the audio, text
// and transcripts only for as long as the request takes. Transcription
// requests also ask Deepgram to leave key terms out of its usage records
// (redact_usage=true). The API key is sent only in the Authorization header
// and is never part of an error or an event.
package deepgram

import (
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

// DefaultBaseURL is Deepgram's global endpoint. It carries no data
// residency guarantee; USBaseURL keeps processing in the United States.
const (
	DefaultBaseURL = "https://api.deepgram.com"
	USBaseURL      = "https://api.us.deepgram.com"
)

// MaxKeyTerms is the most key terms a request may carry. Deepgram documents
// up to 100 terms and a limit of 500 tokens across them.
const MaxKeyTerms = 100

// ErrNoKey means a client was used without an API key.
var ErrNoKey = errors.New("deepgram: no API key")

// StatusError is an HTTP status Deepgram answered a request with. The
// response body is never kept: it can echo the request's text.
type StatusError struct{ Code int }

func (e *StatusError) Error() string { return fmt.Sprintf("deepgram: status %d", e.Code) }

// baseURL returns the base with the scheme a transport needs: "wss" turns
// https into wss and http into ws, "https" the reverse.
func baseURL(base, scheme string) (*url.URL, error) {
	if base == "" {
		base = DefaultBaseURL
	}
	u, err := url.Parse(strings.TrimRight(base, "/"))
	if err != nil || u.Host == "" {
		return nil, errors.New("deepgram: bad base URL")
	}
	secure := u.Scheme == "https" || u.Scheme == "wss"
	if !secure && u.Scheme != "http" && u.Scheme != "ws" {
		return nil, errors.New("deepgram: bad base URL scheme")
	}
	switch {
	case scheme == "wss" && secure:
		u.Scheme = "wss"
	case scheme == "wss":
		u.Scheme = "ws"
	case secure:
		u.Scheme = "https"
	default:
		u.Scheme = "http"
	}
	return u, nil
}

// Key is a Deepgram API key. It prints as "[redacted]" with every fmt verb,
// as text and JSON, and in slog, so a client or a configuration that holds
// one can be printed or logged without giving it away. Only string(k)
// yields the key, and this package does that in one place: the
// Authorization header.
type Key string

const redacted = "[redacted]"

func (k Key) String() string {
	if k == "" {
		return ""
	}
	return redacted
}

// Format prints the redaction for every verb, %x and %q included.
func (k Key) Format(f fmt.State, _ rune) { _, _ = io.WriteString(f, k.String()) }

func (k Key) GoString() string             { return k.String() }
func (k Key) MarshalText() ([]byte, error) { return []byte(k.String()), nil }
func (k Key) LogValue() slog.Value         { return slog.StringValue(k.String()) }

// direct is the HTTP client used when none is given. It follows no
// redirect: the key and a caller's audio or words go to the host they were
// addressed to, and nowhere a response points.
var direct = &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

// authorize puts the key on a request, the only place it goes.
func authorize(h http.Header, k Key) { h.Set("Authorization", "Token "+string(k)) }

// keyTerms trims the terms, drops empty and repeated ones and checks the count.
func keyTerms(terms []string) ([]string, error) {
	var out []string
	seen := map[string]bool{}
	for _, t := range terms {
		t = strings.Join(strings.Fields(t), " ")
		if t == "" || seen[strings.ToLower(t)] {
			continue
		}
		seen[strings.ToLower(t)] = true
		out = append(out, t)
	}
	if len(out) > MaxKeyTerms {
		return nil, fmt.Errorf("deepgram: %d key terms, at most %d", len(out), MaxKeyTerms)
	}
	return out, nil
}

// optOut keeps a request out of the Model Improvement Program. Every
// request carries it.
func optOut(q url.Values) { q.Set("mip_opt_out", "true") }

// listenPrivacy is optOut plus redact_usage, which the transcription
// endpoints take: key terms are then left out of Deepgram's usage records.
func listenPrivacy(q url.Values) {
	optOut(q)
	q.Set("redact_usage", "true")
}

func formatFloat(f float64) string { return strconv.FormatFloat(f, 'f', -1, 64) }

// flexFloat reads a JSON number, or a number written as a string, which is
// how Deepgram's schema types some of its floats.
type flexFloat float64

func (f *flexFloat) UnmarshalJSON(b []byte) error {
	s := strings.Trim(string(b), `"`)
	if s == "" || s == "null" {
		return nil
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return err
	}
	*f = flexFloat(v)
	return nil
}
