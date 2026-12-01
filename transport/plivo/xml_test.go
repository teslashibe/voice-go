package plivo

import (
	"strings"
	"testing"
)

const xmlHead = `<?xml version="1.0" encoding="UTF-8"?>` + "\n"

func mustXML(t *testing.T, r Response) string {
	t.Helper()
	b, err := r.XML()
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestStreamXMLEveryAttribute(t *testing.T) {
	got := mustXML(t, Response{Verbs: []Verb{&Stream{
		Bidirectional:          true,
		AudioTrack:             "inbound",
		StreamTimeout:          3600,
		ContentType:            ContentTypeMuLaw,
		KeepCallAlive:          true,
		ExtraHeaders:           "call=abc",
		StatusCallbackURL:      "https://example.com/status?a=1&b=2",
		StatusCallbackMethod:   "POST",
		NoiseCancellation:      true,
		NoiseCancellationLevel: 70,
		URL:                    "wss://example.com/stream?x=1&y=2",
	}}})
	want := xmlHead + `<Response><Stream bidirectional="true" audioTrack="inbound" streamTimeout="3600"` +
		` contentType="audio/x-mulaw;rate=8000" keepCallAlive="true" extraHeaders="call=abc"` +
		` statusCallbackUrl="https://example.com/status?a=1&amp;b=2" statusCallbackMethod="POST"` +
		` noiseCancellation="true" noiseCancellationLevel="70">wss://example.com/stream?x=1&amp;y=2</Stream></Response>`
	if got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
}

func TestStreamXMLDefaultsOmitted(t *testing.T) {
	got := mustXML(t, Response{Verbs: []Verb{&Stream{URL: "wss://example.com/s"}}})
	want := xmlHead + `<Response><Stream>wss://example.com/s</Stream></Response>`
	if got != want {
		t.Fatalf("got %s", got)
	}
}

func TestDialAndHangupXML(t *testing.T) {
	no := false
	got := mustXML(t, Response{Verbs: []Verb{
		&Speak{Text: "Connecting you to Tom & Jerry <now>"},
		&Dial{
			CallerID: "15550100000", Timeout: 20, Action: "https://example.com/dial?step=1&x=2",
			Method: "POST", CallbackURL: "https://example.com/cb", Redirect: &no,
			Targets: []DialTarget{&Number{Number: "15550100001"}, &User{URI: "sip:desk@example.com"}},
		},
		&Wait{Length: 2, Silence: true},
		&Redirect{Method: "POST", URL: "https://example.com/next"},
		&Hangup{Reason: "busy", Schedule: 5},
	}})
	want := xmlHead + `<Response>` +
		`<Speak>Connecting you to Tom &amp; Jerry &lt;now&gt;</Speak>` +
		`<Dial callerId="15550100000" timeout="20" action="https://example.com/dial?step=1&amp;x=2" method="POST"` +
		` callbackUrl="https://example.com/cb" redirect="false"><Number>15550100001</Number><User>sip:desk@example.com</User></Dial>` +
		`<Wait length="2" silence="true"></Wait>` +
		`<Redirect method="POST">https://example.com/next</Redirect>` +
		`<Hangup reason="busy" schedule="5"></Hangup>` +
		`</Response>`
	if got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
}

func TestXMLValidation(t *testing.T) {
	bad := []Verb{
		&Stream{URL: "https://example.com/s"},
		&Stream{URL: "wss://example.com/s", Bidirectional: true, AudioTrack: "both"},
		&Stream{URL: "wss://example.com/s", Bidirectional: true, AudioTrack: "outbound"},
		&Stream{URL: "wss://example.com/s", ContentType: "audio/ogg"},
		&Stream{URL: "wss://example.com/s", NoiseCancellationLevel: 50},
		&Stream{URL: "wss://example.com/s", ExtraHeaders: "a=b-c"},
		&Stream{URL: "wss://example.com/s", StatusCallbackMethod: "PUT"},
		&Dial{},
		&Dial{Targets: []DialTarget{&User{URI: "desk@example.com"}}},
		&Hangup{Reason: "angry"},
		&Redirect{},
		&Speak{Text: "  "},
	}
	for i, v := range bad {
		if _, err := (Response{Verbs: []Verb{v}}).XML(); err == nil {
			t.Errorf("case %d: %T accepted", i, v)
		}
	}
	if _, err := (Response{Verbs: []Verb{&Stream{URL: "wss://example.com/s", AudioTrack: "both"}}}).XML(); err != nil {
		t.Fatalf("one-way stream with both tracks is fine: %v", err)
	}
}

func TestExtraHeaders(t *testing.T) {
	s, err := FormatExtraHeaders(map[string]string{"token": "x1Y2", "call": "abc"})
	if err != nil {
		t.Fatal(err)
	}
	if s != "call=abc;token=x1Y2" {
		t.Fatalf("got %q", s)
	}
	for _, h := range []map[string]string{
		{"call": "a-b"},
		{"call": "a b"},
		{"call_id": "1"},
		{"call": "a;b=c"},
		{"call": ""},
		{"": "x"},
		{"k": strings.Repeat("a", 511)},
	} {
		if _, err := FormatExtraHeaders(h); err == nil {
			t.Errorf("accepted %v", h)
		}
	}
	// Exactly 512 bytes is allowed.
	if _, err := FormatExtraHeaders(map[string]string{"k": strings.Repeat("a", 510)}); err != nil {
		t.Fatalf("512 bytes refused: %v", err)
	}

	m := ParseExtraHeaders(" call=abc ; token=x1,env=test;junk")
	if len(m) != 3 || m["call"] != "abc" || m["token"] != "x1" || m["env"] != "test" {
		t.Fatalf("parsed %v", m)
	}
}
