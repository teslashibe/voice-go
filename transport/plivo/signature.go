package plivo

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"net/http"
	"net/url"
	"sort"
	"strings"
)

// Headers Plivo signs its requests with.
const (
	HeaderSignatureV3   = "X-Plivo-Signature-V3"
	HeaderSignatureMaV3 = "X-Plivo-Signature-Ma-V3" // always signed with the main account's token
	HeaderNonceV3       = "X-Plivo-Signature-V3-Nonce"
)

// ValidateV3 reports whether header, an X-Plivo-Signature-V3 value, signs
// this request with authToken. method is "GET" or "POST"; rawURL is the
// full URL Plivo called, query string included; params are the POST form
// values (nil for GET). header may carry several signatures separated by
// commas, one per active auth token; any match counts.
//
// The signed string follows Plivo's SDKs: scheme, host and decoded path;
// then for GET, "?" and the query parameters as sorted key=value pairs
// joined by "&"; for POST, "?" and the sorted query pairs, a "." when
// there are both query and form values, and every form key and value
// concatenated in key order. A "." and the nonce go last. The signature
// is base64 HMAC-SHA256 of that string keyed with the auth token.
func ValidateV3(method, rawURL string, params url.Values, nonce, authToken, header string) bool {
	if authToken == "" || nonce == "" || header == "" {
		return false
	}
	base, err := v3BaseString(method, rawURL, params)
	if err != nil {
		return false
	}
	want := signV3(authToken, base, nonce)
	ok := false
	for _, sig := range strings.Split(header, ",") {
		if hmac.Equal([]byte(strings.TrimSpace(sig)), []byte(want)) {
			ok = true
		}
	}
	return ok
}

// ValidateRequest checks the V3 signature on a request Plivo made to your
// server, including a WebSocket upgrade. publicURL is the URL Plivo
// called, as Plivo saw it; pass "" to rebuild it from r, which is only
// right when no proxy sits in front of your server. It accepts either the
// X-Plivo-Signature-V3 header or X-Plivo-Signature-Ma-V3, so pass the
// subaccount token for the first and the main account token for the
// second. For POST it parses r's form body.
func ValidateRequest(r *http.Request, publicURL, authToken string) bool {
	nonce := r.Header.Get(HeaderNonceV3)
	if nonce == "" {
		return false
	}
	if publicURL == "" {
		publicURL = requestURL(r)
	}
	var params url.Values
	switch r.Method {
	case http.MethodGet:
	case http.MethodPost:
		if err := r.ParseForm(); err != nil {
			return false
		}
		params = r.PostForm
	default:
		return false
	}
	for _, h := range []string{HeaderSignatureV3, HeaderSignatureMaV3} {
		if sig := r.Header.Get(h); sig != "" && ValidateV3(r.Method, publicURL, params, nonce, authToken, sig) {
			return true
		}
	}
	return false
}

func requestURL(r *http.Request) string {
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	if strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		scheme = map[string]string{"http": "ws", "https": "wss"}[scheme]
	}
	return scheme + "://" + r.Host + r.URL.RequestURI()
}

func signV3(authToken, base, nonce string) string {
	mac := hmac.New(sha256.New, []byte(authToken))
	mac.Write([]byte(base + "." + nonce))
	return base64.StdEncoding.EncodeToString(mac.Sum(nil))
}

func v3BaseString(method, rawURL string, params url.Values) (string, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	switch u.Scheme {
	case "http", "https", "ws", "wss":
	default:
		return "", errors.New("plivo: signed URL must be http, https, ws or wss")
	}
	query, err := url.ParseQuery(u.RawQuery)
	if err != nil {
		return "", err
	}
	base := u.Scheme + "://" + u.Host + u.Path

	switch strings.ToUpper(method) {
	case http.MethodGet:
		// Request parameters join the query; a key in the URL's own query
		// wins, as in Plivo's Python SDK.
		merged := map[string]string{}
		for k, v := range params {
			if len(v) > 0 {
				merged[k] = v[0]
			}
		}
		for k, v := range query {
			merged[k] = v[0]
		}
		if qs := sortedQuery(merged); qs != "" {
			base += "?" + qs
		}
		return base, nil
	case http.MethodPost:
		q := map[string]string{}
		for k, v := range query {
			q[k] = v[0] // Plivo signs only the first value of a repeated key
		}
		qs := sortedQuery(q)
		hasParams := len(params) > 0
		if qs != "" || hasParams {
			base += "?" + qs
		}
		if qs != "" && hasParams {
			base += "."
		}
		keys := make([]string, 0, len(params))
		for k := range params {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var b strings.Builder
		for _, k := range keys {
			vals := append([]string(nil), params[k]...)
			sort.Strings(vals)
			for _, v := range vals {
				b.WriteString(k)
				b.WriteString(v)
			}
		}
		return base + b.String(), nil
	}
	return "", errors.New("plivo: signed method must be GET or POST")
}

func sortedQuery(m map[string]string) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, k+"="+m[k])
	}
	return strings.Join(parts, "&")
}
