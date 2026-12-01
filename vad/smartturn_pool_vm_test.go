//go:build vm

// Runs on a GPU machine (go test -tags vm ./vad/) with onnxruntime and
// the fp32 Smart Turn model (smart-turn-v3.2-gpu.onnx) at VOICE_SMART_TURN_MODEL.
package vad

import (
	"math"
	"os"
	"sync"
	"testing"
)

// Many calls at once through a small pool of real sessions all give
// Python's probability, so the sessions don't share state.
func TestSmartTurnPoolMatchesPythonUnderConcurrency(t *testing.T) {
	path := os.Getenv("VOICE_SMART_TURN_MODEL")
	if path == "" {
		t.Skip("VOICE_SMART_TURN_MODEL not set")
	}
	if err := InitRuntime(os.Getenv("VOICE_ORT_LIB")); err != nil {
		t.Fatal(err)
	}
	f := loadSmartFixture(t)
	pool, err := NewSmartTurnPool(path, 3)
	if err != nil {
		t.Fatal(err)
	}
	audio := fixtureAudio(f.Samples)
	silence := make([]float32, f.Samples)
	var wg sync.WaitGroup
	for i := range 24 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			// Every other call scores silence, so a session that leaked one
			// call's input into another would show.
			if i%2 == 1 {
				if _, err := pool.Prob(silence); err != nil {
					t.Error(err)
				}
				return
			}
			p, err := pool.Prob(audio)
			if err != nil {
				t.Error(err)
				return
			}
			if math.Abs(float64(p)-f.Prob) > 1e-4 {
				t.Errorf("call %d: prob %.5f, python %.5f", i, p, f.Prob)
			}
		}()
	}
	wg.Wait()
	if err := pool.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Prob(audio); err != ErrPoolClosed {
		t.Fatalf("after Close: %v", err)
	}
}
