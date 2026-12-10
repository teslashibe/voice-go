package llm_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/teslashibe/voice-go/llm"
)

// provider is a model that answers each request with a script, an event
// every 100 ms, and counts what it was asked.
type provider struct {
	mu       sync.Mutex
	asked    []llm.Request
	evs      []llm.Event
	err      error
	stopped  int // streams that ended on a cancelled context
	finished int
}

func (p *provider) Stream(ctx context.Context, req llm.Request) (<-chan llm.Event, error) {
	p.mu.Lock()
	p.asked = append(p.asked, req)
	evs, err := p.evs, p.err
	p.mu.Unlock()
	if err != nil {
		return nil, err
	}
	ch := make(chan llm.Event)
	go func() {
		defer close(ch)
		for _, e := range evs {
			select {
			case <-time.After(100 * time.Millisecond):
			case <-ctx.Done():
				p.mu.Lock()
				p.stopped++
				p.mu.Unlock()
				return
			}
			select {
			case ch <- e:
			case <-ctx.Done():
				p.mu.Lock()
				p.stopped++
				p.mu.Unlock()
				return
			}
		}
		p.mu.Lock()
		p.finished++
		p.mu.Unlock()
	}()
	return ch, nil
}

func (p *provider) count() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.asked)
}

func read(ch <-chan llm.Event) (text string, err error) {
	for e := range ch {
		text += e.Text
		if e.Err != nil {
			err = e.Err
		}
	}
	return text, err
}

func request(words string) llm.Request {
	temp := 0.2
	return llm.Request{MaxTokens: 200, Temperature: &temp,
		Messages: []llm.Message{{Role: "system", Content: "front desk"}, {Role: "user", Content: words}},
		Tools:    []llm.Tool{{Type: "function", Function: llm.ToolFunction{Name: "book_appointment"}}}}
}

func TestPrefetchedAnswersTheSameRequestWithoutAskingAgain(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := &provider{evs: []llm.Event{{Text: "Booked "}, {Text: "for "}, {Text: "Tuesday."}}}
		pre := llm.StartPrefetch(context.Background(), p, request("book me in"))
		time.Sleep(150 * time.Millisecond) // one event in, two to come
		synctest.Wait()
		if pre.Taken() {
			t.Fatal("taken before anybody asked")
		}
		// An equal request built afresh, as a wrapper chain would pass it on.
		ch, err := llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), request("book me in"))
		if err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		got, err := read(ch)
		if err != nil || got != "Booked for Tuesday." {
			t.Fatalf("%q %v", got, err)
		}
		// The answer was already 150 ms under way: the rest took 150 ms, not 300.
		if took := time.Since(start); took != 150*time.Millisecond {
			t.Fatalf("the rest of the answer took %s", took)
		}
		if p.count() != 1 || !pre.Taken() {
			t.Fatalf("%d requests, taken %v", p.count(), pre.Taken())
		}
		// A second ask on the same context is a request of its own.
		ch, _ = llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), request("book me in"))
		if _, err := read(ch); err != nil || p.count() != 2 {
			t.Fatalf("%d requests %v", p.count(), err)
		}
	})
}

func TestPrefetchedAsksAgainWhenTheRequestDiffers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := &provider{evs: []llm.Event{{Text: "Hello."}}}
		for name, change := range map[string]func(*llm.Request){
			"other words":   func(r *llm.Request) { r.Messages[1].Content = "book me in for Wednesday" },
			"more messages": func(r *llm.Request) { r.Messages = append(r.Messages, llm.Message{Role: "user", Content: "hello?"}) },
			"no tools":      func(r *llm.Request) { r.Tools = nil },
			"max tokens":    func(r *llm.Request) { r.MaxTokens = 50 },
			"temperature":   func(r *llm.Request) { r.Temperature = nil },
			"extra":         func(r *llm.Request) { r.Extra = map[string]any{"cache_salt": "x"} },
		} {
			before := p.count()
			pre := llm.StartPrefetch(context.Background(), p, request("book me in"))
			req := request("book me in")
			change(&req)
			ch, err := llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), req)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := read(ch); err != nil {
				t.Fatal(err)
			}
			if pre.Taken() || p.count() != before+2 {
				t.Errorf("%s: taken %v, %d new requests", name, pre.Taken(), p.count()-before)
			}
			pre.Cancel()
		}
		// Without a prefetch on the context it is the model itself.
		before := p.count()
		ch, _ := llm.Prefetched{Base: p}.Stream(context.Background(), request("hi"))
		if got, _ := read(ch); got != "Hello." || p.count() != before+1 {
			t.Fatalf("%q, %d requests", got, p.count()-before)
		}
	})
}

func TestPrefetchCancelStopsTheRequestAndIsNotTakenAfterwards(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := &provider{evs: []llm.Event{{Text: "Booked "}, {Text: "for Tuesday."}}}
		pre := llm.StartPrefetch(context.Background(), p, request("book me in"))
		time.Sleep(50 * time.Millisecond)
		pre.Cancel()
		synctest.Wait()
		p.mu.Lock()
		stopped := p.stopped
		p.mu.Unlock()
		if stopped != 1 {
			t.Fatalf("%d requests stopped by the cancel", stopped)
		}
		ch, err := llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), request("book me in"))
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := read(ch); got != "Booked for Tuesday." || pre.Taken() || p.count() != 2 {
			t.Fatalf("%q, taken %v, %d requests", got, pre.Taken(), p.count())
		}
	})
}

func TestPrefetchThatFailedIsNotUsed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		boom := errors.New("status 503")
		// The request is refused outright.
		p := &provider{err: boom}
		pre := llm.StartPrefetch(context.Background(), p, request("book me in"))
		p.mu.Lock()
		p.err, p.evs = nil, []llm.Event{{Text: "Booked."}}
		p.mu.Unlock()
		ch, err := llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), request("book me in"))
		if err != nil {
			t.Fatal(err)
		}
		if got, err := read(ch); got != "Booked." || err != nil || pre.Taken() {
			t.Fatalf("%q %v taken %v", got, err, pre.Taken())
		}
		// The answer breaks off part way: the turn asks afresh rather than
		// inherit an error from a request made before it was confirmed.
		p.mu.Lock()
		p.evs = []llm.Event{{Text: "Boo"}, {Err: boom}}
		p.mu.Unlock()
		pre = llm.StartPrefetch(context.Background(), p, request("book me in"))
		time.Sleep(time.Second)
		synctest.Wait()
		p.mu.Lock()
		p.evs = []llm.Event{{Text: "Booked."}}
		p.mu.Unlock()
		ch, _ = llm.Prefetched{Base: p}.Stream(llm.WithPrefetch(context.Background(), pre), request("book me in"))
		if got, err := read(ch); got != "Booked." || err != nil || pre.Taken() {
			t.Fatalf("%q %v taken %v", got, err, pre.Taken())
		}
	})
}

// The reader's context ends the prefetched answer, as it would end a
// request of the reader's own.
func TestPrefetchedStopsWithItsReader(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := &provider{evs: []llm.Event{{Text: "One. "}, {Text: "Two. "}, {Text: "Three."}}}
		pre := llm.StartPrefetch(context.Background(), p, request("count"))
		ctx, cancel := context.WithCancel(llm.WithPrefetch(context.Background(), pre))
		ch, _ := llm.Prefetched{Base: p}.Stream(ctx, request("count"))
		if e := <-ch; e.Text != "One. " {
			t.Fatalf("%+v", e)
		}
		cancel() // the caller spoke over the reply
		if got, _ := read(ch); got == "Two. Three." {
			t.Fatal("the answer went on after its reader stopped")
		}
		synctest.Wait()
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.stopped != 1 || p.finished != 0 {
			t.Fatalf("the provider's request: stopped %d, finished %d", p.stopped, p.finished)
		}
	})
}
