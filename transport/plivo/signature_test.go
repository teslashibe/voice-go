package plivo

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

// Vectors from Plivo's Python SDK, tests/resources/test_signature.py
// (github.com/plivo/plivo-python), read 2026-12-01.
const (
	vNonce = "12345678901234567890"
	vToken = "test-auth-token"
)

var vParams = url.Values{"CallUUID": {"abc"}, "From": {"14155550100"}}

func TestValidateV3PlivoVectors(t *testing.T) {
	cases := []struct {
		name, method, url string
		params            url.Values
		sig               string
	}{
		{"https get", "GET", "https://example.com/answer?b=2&a=1", nil, "HluExHgAFlS85zbkyPGdu74LyNEfFDqs60mE34TFbdQ="},
		{"https post with query", "POST", "https://example.com/answer?b=2&a=1", vParams, "ZzLkHpmvSRaYNUSnpb5wXY5X9Y+RD572Fu5BPX8nVsM="},
		{"http post", "POST", "http://example.com/answer", vParams, "Fu/TqrInsE+jdOWvNgZVOs71Yq4gJ/JCzPUoDNA4pF8="},
		{"wss with query", "GET", "wss://example.com/media/stream?tenant=42&env=prod", nil, "Ni6eSQI9zg/LjUt95Nlt5nTYA7FpL6CQuY2F+Yy3jyc="},
		{"wss", "GET", "wss://example.com/media/stream", nil, "paNuAIW+AAlyCT4lFH8ZrCvzj3gkNuvrX0r877mN3nM="},
		{"ws with query", "GET", "ws://example.com/media/stream?tenant=42&env=prod", nil, "De3cjnXuPrS4pSTyrva6wFEYh9CpRgvlyaQ1gct9auo="},
		{"ws", "GET", "ws://example.com/media/stream", nil, "jix7ENJwUDNYvxC3AU548c2sk/+8ZDdTt+sFPs1+jg4="},
		{"second of rotated signatures", "GET", "wss://example.com/media/stream", nil, "bm90LXRoZS1zaWduYXR1cmU=,paNuAIW+AAlyCT4lFH8ZrCvzj3gkNuvrX0r877mN3nM="},
		{"utf8 query", "GET", "wss://example.com/s?name=Jos%C3%A9", nil, "j0fffZVummAvqXtvGPkEVhnNDmDeFaTPXDP4CedUaow="},
		{"repeated query key 1", "GET", "wss://example.com/s?a=2&a=1", nil, "L3nTXJ+EYdX1+hp/Zmyki567JbD+y0J4G3FyU24D0nM="},
		{"repeated query key 2", "GET", "wss://example.com/s?a=2&a=3", nil, "L3nTXJ+EYdX1+hp/Zmyki567JbD+y0J4G3FyU24D0nM="},
		{"post repeated query key", "POST", "https://example.com/answer?a=2&a=1", vParams, "t1DwgD2WYK82ZVMDyYtajnAuGvefKL6IYWnlK8Ry5jI="},
		{"encoded path", "GET", "wss://example.com/my%20stream/ws?id=1", nil, "5hGH/IknEopkorKviPg1OTVLJvkZ/oqs3GBHF9Si4mw="},
		{"utf8 path", "GET", "wss://example.com/caf%C3%A9", nil, "mispoT1dAorWDPXcJvWI5ogE/6nWutLBytMtzXAwP28="},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if !ValidateV3(tc.method, tc.url, tc.params, vNonce, vToken, tc.sig) {
				t.Fatal("valid signature rejected")
			}
		})
	}
}

func TestValidateV3Rejects(t *testing.T) {
	const good = "paNuAIW+AAlyCT4lFH8ZrCvzj3gkNuvrX0r877mN3nM="
	const u = "wss://example.com/media/stream"
	if ValidateV3("GET", u, nil, vNonce, "other-auth-token", good) {
		t.Fatal("wrong token accepted")
	}
	if ValidateV3("GET", "ftp://example.com/media/stream", nil, vNonce, vToken, good) {
		t.Fatal("ftp accepted")
	}
	if ValidateV3("GET", u, nil, "12345678901234567891", vToken, good) {
		t.Fatal("wrong nonce accepted")
	}
	if ValidateV3("PUT", u, nil, vNonce, vToken, good) {
		t.Fatal("PUT accepted")
	}
	if ValidateV3("GET", u, nil, vNonce, "", good) || ValidateV3("GET", u, nil, "", vToken, good) || ValidateV3("GET", u, nil, vNonce, vToken, "") {
		t.Fatal("empty input accepted")
	}
	// A changed POST parameter breaks the signature.
	tampered := url.Values{"CallUUID": {"abd"}, "From": {"14155550100"}}
	if ValidateV3("POST", "http://example.com/answer", tampered, vNonce, vToken, "Fu/TqrInsE+jdOWvNgZVOs71Yq4gJ/JCzPUoDNA4pF8=") {
		t.Fatal("tampered form accepted")
	}
}

func TestValidateRequestPOST(t *testing.T) {
	r := httptest.NewRequest(http.MethodPost, "http://example.com/answer", strings.NewReader(vParams.Encode()))
	r.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	r.Header.Set(HeaderNonceV3, vNonce)
	r.Header.Set(HeaderSignatureV3, "Fu/TqrInsE+jdOWvNgZVOs71Yq4gJ/JCzPUoDNA4pF8=")
	if !ValidateRequest(r, "", vToken) {
		t.Fatal("signed POST rejected")
	}
	if ValidateRequest(r, "", "other-auth-token") {
		t.Fatal("wrong token accepted")
	}
}

func TestValidateRequestWebSocketUpgradeAndMainAccountHeader(t *testing.T) {
	r := httptest.NewRequest(http.MethodGet, "https://example.com/media/stream?tenant=42&env=prod", nil)
	r.Header.Set("Upgrade", "websocket")
	r.Header.Set(HeaderNonceV3, vNonce)
	r.Header.Set(HeaderSignatureMaV3, "Ni6eSQI9zg/LjUt95Nlt5nTYA7FpL6CQuY2F+Yy3jyc=")
	if !ValidateRequest(r, "", vToken) {
		t.Fatal("signed upgrade rejected")
	}
	// Behind a proxy the app passes the public URL.
	r2 := httptest.NewRequest(http.MethodGet, "http://localhost:8080/internal", nil)
	r2.Header.Set(HeaderNonceV3, vNonce)
	r2.Header.Set(HeaderSignatureV3, "paNuAIW+AAlyCT4lFH8ZrCvzj3gkNuvrX0r877mN3nM=")
	if !ValidateRequest(r2, "wss://example.com/media/stream", vToken) {
		t.Fatal("public URL not used")
	}
	r2.Header.Del(HeaderNonceV3)
	if ValidateRequest(r2, "wss://example.com/media/stream", vToken) {
		t.Fatal("missing nonce accepted")
	}
}
