package vad

import (
	"math"
	"os"
	"testing"

	ort "github.com/yalue/onnxruntime_go"
)

// Exercise supplied options and their lifetime without requiring models in
// ordinary unit-test jobs. Inference uses deterministic generated PCM only.
func TestSileroSessionOptions(t *testing.T) {
	library, model := os.Getenv("SILERO_TEST_ORT"), os.Getenv("SILERO_TEST_MODEL")
	if library == "" || model == "" {
		t.Skip("set SILERO_TEST_ORT and SILERO_TEST_MODEL for native verification")
	}
	if err := InitRuntime(library); err != nil {
		t.Fatal(err)
	}
	defaults, err := NewSilero(model)
	if err != nil {
		t.Fatal(err)
	}
	defer defaults.Close()
	options, err := ort.NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	if err := options.SetIntraOpNumThreads(1); err != nil {
		options.Destroy()
		t.Fatal(err)
	}
	if err := options.SetInterOpNumThreads(1); err != nil {
		options.Destroy()
		t.Fatal(err)
	}
	for _, key := range []string{"session.intra_op.allow_spinning", "session.inter_op.allow_spinning"} {
		if err := options.AddSessionConfigEntry(key, "0"); err != nil {
			options.Destroy()
			t.Fatal(err)
		}
	}
	bounded, err := NewSileroWithOptions(model, options)
	options.Destroy()
	if err != nil {
		t.Fatal(err)
	}
	defer bounded.Close()
	for n := 0; n < 32; n++ {
		frame := make([]float32, FrameSamples)
		for i := range frame {
			frame[i] = float32(.1 * math.Sin(2*math.Pi*320*float64(n*FrameSamples+i)/16000))
		}
		want, err := defaults.Prob(frame)
		if err != nil {
			t.Fatal(err)
		}
		got, err := bounded.Prob(frame)
		if err != nil || math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || got < 0 || got > 1 {
			t.Fatalf("configured detector probability=%v error=%v", got, err)
		}
		if math.Abs(float64(got-want)) > 1e-5 {
			t.Fatalf("session configuration changed probability got=%v want=%v", got, want)
		}
	}
}
