//go:build vm

// Runs on a GPU machine (go test -tags vm ./vad/) with onnxruntime and
// the fp32 Smart Turn model (smart-turn-v3.2-gpu.onnx) at VOICE_SMART_TURN_MODEL.
package vad

import (
	"math"
	"os"
	"testing"
	"time"
)

// The same synthetic tones through onnxruntime in Python gave the fixture's
// probability.
func TestSmartTurnMatchesPython(t *testing.T) {
	path := os.Getenv("VOICE_SMART_TURN_MODEL")
	if path == "" {
		t.Skip("VOICE_SMART_TURN_MODEL not set")
	}
	if err := InitRuntime(os.Getenv("VOICE_ORT_LIB")); err != nil {
		t.Fatal(err)
	}
	f := loadSmartFixture(t)
	st, err := NewSmartTurn(path)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	t0 := time.Now()
	p, err := st.Prob(fixtureAudio(f.Samples))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("prob %.5f (python %.5f) in %v", p, f.Prob, time.Since(t0))
	if math.Abs(float64(p)-f.Prob) > 1e-4 {
		t.Fatalf("prob %.5f, python %.5f", p, f.Prob)
	}
}

// With VOICE_SMART_TURN_FEATURES (float32 features from Python), compare
// every feature and run the model on Python's own input.
func TestSmartTurnFullFeatures(t *testing.T) {
	path, fp := os.Getenv("VOICE_SMART_TURN_MODEL"), os.Getenv("VOICE_SMART_TURN_FEATURES")
	if path == "" || fp == "" {
		t.Skip("model or features not set")
	}
	if err := InitRuntime(os.Getenv("VOICE_ORT_LIB")); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(fp)
	if err != nil {
		t.Fatal(err)
	}
	py := make([]float32, len(b)/4)
	for i := range py {
		py[i] = math.Float32frombits(uint32(b[4*i]) | uint32(b[4*i+1])<<8 | uint32(b[4*i+2])<<16 | uint32(b[4*i+3])<<24)
	}
	f := loadSmartFixture(t)
	gofeat := WhisperFeatures(fixtureAudio(f.Samples))
	worst, at := 0.0, 0
	for i := range py {
		if d := math.Abs(float64(py[i] - gofeat[i])); d > worst {
			worst, at = d, i
		}
	}
	t.Logf("features: largest difference %.6f at mel %d frame %d", worst, at/melFrames, at%melFrames)
	st, err := NewSmartTurn(path)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	copy(st.input.GetData(), py)
	if err := st.session.Run(); err != nil {
		t.Fatal(err)
	}
	t.Logf("go onnxruntime on python features: %.5f (python %.5f)", st.output.GetData()[0], f.Prob)
}
