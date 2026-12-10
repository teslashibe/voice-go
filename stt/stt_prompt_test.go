package stt

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

// promptServer records the prompt field of each request ("" when the
// request had none) and answers with respond(prompt, n), a status, where n
// counts requests from 0.
func promptServer(t *testing.T, respond func(prompt string, n int) int) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var prompts []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Errorf("not a multipart form: %v", err)
		}
		if _, _, err := r.FormFile("file"); err != nil || r.FormValue("model") != "asr" {
			t.Errorf("the audio or the model is missing: file err %v, model %q", err, r.FormValue("model"))
		}
		prompt := ""
		if v := r.MultipartForm.Value["prompt"]; len(v) > 0 {
			prompt = v[0]
		}
		mu.Lock()
		n := len(prompts)
		prompts = append(prompts, prompt)
		mu.Unlock()
		if status := respond(prompt, n); status != http.StatusOK {
			http.Error(w, "refused", status)
			return
		}
		w.Write([]byte(`{"text":"hello"}`))
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), prompts...)
	}
}

func same(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestPromptIsSentAsTheFormsPromptField(t *testing.T) {
	srv, prompts := promptServer(t, func(string, int) int { return http.StatusOK })
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor, Nguyen, metoprolol"}
	if tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil || tr.Text != "hello" {
		t.Fatalf("%q, err %v", tr.Text, err)
	}
	c.Prompt = ""
	if _, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil {
		t.Fatal(err)
	}
	if got := prompts(); !same(got, []string{"Okafor, Nguyen, metoprolol", ""}) || c.PromptRefused() {
		t.Fatalf("prompts sent %q, refused %v", got, c.PromptRefused())
	}
}

func TestARefusedPromptIsDroppedAndNotSentAgain(t *testing.T) {
	for _, status := range []int{http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnprocessableEntity} {
		srv, prompts := promptServer(t, func(prompt string, _ int) int {
			if prompt != "" {
				return status // this server takes no prompt
			}
			return http.StatusOK
		})
		// No retries: the request without the prompt is not one.
		c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor", Retries: -1}
		if tr, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil || tr.Text != "hello" {
			t.Fatalf("status %d: the caller's words were lost: %q, err %v", status, tr.Text, err)
		}
		if !c.PromptRefused() {
			t.Fatalf("status %d: the refusal was not remembered", status)
		}
		// Neither this client nor another for the same server and model
		// sends the prompt again.
		other := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor"}
		for _, cl := range []*OpenAI{c, other} {
			if _, err := cl.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil {
				t.Fatal(err)
			}
		}
		if got := prompts(); !same(got, []string{"Okafor", "", "", ""}) {
			t.Fatalf("status %d: prompts sent %q", status, got)
		}
		// Another model on that server is asked afresh.
		if (&OpenAI{BaseURL: srv.URL + "/v1", Model: "other"}).PromptRefused() {
			t.Fatalf("status %d: a refusal for one model was taken for another's", status)
		}
	}
}

func TestARefusalThatIsNotAboutThePromptIsNotRemembered(t *testing.T) {
	srv, prompts := promptServer(t, func(string, int) int { return http.StatusBadRequest })
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor"}
	_, err := c.Transcribe(context.Background(), make([]int16, 1600), "en")
	if err == nil || err.Error() != "stt: status 400" {
		t.Fatalf("err %v", err)
	}
	if got := prompts(); !same(got, []string{"Okafor", ""}) || c.PromptRefused() {
		t.Fatalf("prompts sent %q, refused %v", got, c.PromptRefused())
	}
}

func TestOtherFailuresKeepThePrompt(t *testing.T) {
	// A 503 is a server that failed to answer: the retry carries the prompt.
	srv, prompts := promptServer(t, func(_ string, n int) int {
		if n == 0 {
			return http.StatusServiceUnavailable
		}
		return http.StatusOK
	})
	c := &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor"}
	if _, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err != nil {
		t.Fatal(err)
	}
	if got := prompts(); !same(got, []string{"Okafor", "Okafor"}) || c.PromptRefused() {
		t.Fatalf("after a 503: prompts sent %q, refused %v", got, c.PromptRefused())
	}
	// A 401 is about the key, not the request: nothing is sent again.
	srv, prompts = promptServer(t, func(string, int) int { return http.StatusUnauthorized })
	c = &OpenAI{BaseURL: srv.URL + "/v1", Model: "asr", Prompt: "Okafor"}
	if _, err := c.Transcribe(context.Background(), make([]int16, 1600), "en"); err == nil || err.Error() != "stt: status 401" {
		t.Fatalf("err %v", err)
	}
	if got := prompts(); !same(got, []string{"Okafor"}) {
		t.Fatalf("after a 401: prompts sent %q", got)
	}
}
