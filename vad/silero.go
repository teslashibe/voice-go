package vad

import (
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

// Silero v5 at 16 kHz takes the last 64 samples of the previous frame as
// context in front of each 512-sample frame, and carries a 2x1x128 state.
const (
	sileroContext = 64
	sileroState   = 2 * 1 * 128
)

var (
	ortOnce sync.Once
	ortErr  error
)

// InitRuntime loads the onnxruntime shared library once per process.
// It must be onnxruntime 1.31.x, the C API version onnxruntime_go v1.38.0 uses.
func InitRuntime(libPath string) error {
	ortOnce.Do(func() {
		ort.SetSharedLibraryPath(libPath)
		ortErr = ort.InitializeEnvironment()
	})
	return ortErr
}

// Silero runs Silero VAD v5 through onnxruntime. One Silero per call: it
// holds that call's model state. It is not safe for concurrent use.
type Silero struct {
	session *ort.AdvancedSession
	input   *ort.Tensor[float32]
	state   *ort.Tensor[float32]
	sr      *ort.Scalar[int64]
	output  *ort.Tensor[float32]
	stateN  *ort.Tensor[float32]
}

var _ Detector = (*Silero)(nil)

// NewSilero opens the model file. Call InitRuntime first.
func NewSilero(modelPath string) (*Silero, error) {
	return NewSileroWithOptions(modelPath, nil)
}

// NewSileroWithOptions opens the model with caller-supplied ONNX session options.
// A nil options value uses the defaults. The caller owns options and may destroy
// them after this function returns. Call InitRuntime before opening the model.
func NewSileroWithOptions(modelPath string, options *ort.SessionOptions) (*Silero, error) {
	s := &Silero{}
	var err error
	if s.input, err = ort.NewEmptyTensor[float32](ort.NewShape(1, sileroContext+FrameSamples)); err != nil {
		return nil, fmt.Errorf("vad: input tensor: %w", err)
	}
	if s.state, err = ort.NewEmptyTensor[float32](ort.NewShape(2, 1, 128)); err != nil {
		s.Close()
		return nil, fmt.Errorf("vad: state tensor: %w", err)
	}
	if s.sr, err = ort.NewScalar[int64](16000); err != nil {
		s.Close()
		return nil, fmt.Errorf("vad: rate scalar: %w", err)
	}
	if s.output, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 1)); err != nil {
		s.Close()
		return nil, fmt.Errorf("vad: output tensor: %w", err)
	}
	if s.stateN, err = ort.NewEmptyTensor[float32](ort.NewShape(2, 1, 128)); err != nil {
		s.Close()
		return nil, fmt.Errorf("vad: next-state tensor: %w", err)
	}
	s.session, err = ort.NewAdvancedSession(modelPath,
		[]string{"input", "state", "sr"}, []string{"output", "stateN"},
		[]ort.Value{s.input, s.state, s.sr}, []ort.Value{s.output, s.stateN}, options)
	if err != nil {
		s.Close()
		return nil, fmt.Errorf("vad: open %s: %w", modelPath, err)
	}
	return s, nil
}

// Prob scores one 512-sample frame.
func (s *Silero) Prob(frame []float32) (float32, error) {
	if len(frame) != FrameSamples {
		return 0, fmt.Errorf("vad: frame has %d samples, want %d", len(frame), FrameSamples)
	}
	in := s.input.GetData()
	// Slide the context: the last 64 samples of the previous frame stay in front.
	copy(in[:sileroContext], in[len(in)-sileroContext:])
	copy(in[sileroContext:], frame)
	if err := s.session.Run(); err != nil {
		return 0, fmt.Errorf("vad: run: %w", err)
	}
	copy(s.state.GetData(), s.stateN.GetData())
	return s.output.GetData()[0], nil
}

// Reset clears the context and the recurrent state.
func (s *Silero) Reset() {
	clear(s.input.GetData())
	clear(s.state.GetData())
}

// Close frees the session and tensors.
func (s *Silero) Close() error {
	if s.session != nil {
		s.session.Destroy()
	}
	// Checked one by one: a nil *Tensor inside an interface is not a nil interface.
	for _, t := range []*ort.Tensor[float32]{s.input, s.state, s.output, s.stateN} {
		if t != nil {
			t.Destroy()
		}
	}
	if s.sr != nil {
		s.sr.Destroy()
	}
	return nil
}
