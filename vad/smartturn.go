package vad

import (
	"fmt"
	"math"

	ort "github.com/yalue/onnxruntime_go"
	"gonum.org/v1/gonum/dsp/fourier"
)

// Smart Turn v3 (pipecat-ai/smart-turn-v3, BSD-2) decides from the last 8 s
// of the caller's audio whether a pause ends the turn. Its input is
// Whisper's log-mel features, computed here as transformers'
// WhisperFeatureExtractor(chunk_length=8) does, after pipecat's padding.
const (
	turnSeconds = 8
	turnSamples = turnSeconds * 16000
	melBins     = 80
	melFrames   = turnSamples / hopLength
	nFFT        = 400
	hopLength   = 160
)

var melFilters = slaneyMelFilters(nFFT/2+1, melBins, 0, 8000, 16000)

// WhisperFeatures returns the model's input for 16 kHz audio: the last 8 s,
// zero-padded at the start, normalized to zero mean and unit variance, then
// an 80 x 800 log-mel spectrogram in row-major order (mel bin, frame).
func WhisperFeatures(pcm []float32) []float32 {
	x := make([]float64, turnSamples)
	if len(pcm) > turnSamples {
		pcm = pcm[len(pcm)-turnSamples:]
	}
	off := turnSamples - len(pcm)
	for i, v := range pcm {
		x[off+i] = float64(v)
	}
	var mean, sq float64
	for _, v := range x {
		mean += v
	}
	mean /= turnSamples
	for _, v := range x {
		sq += (v - mean) * (v - mean)
	}
	std := math.Sqrt(sq/turnSamples + 1e-7)
	for i := range x {
		x[i] = (x[i] - mean) / std
	}
	// Centered frames with reflect padding, periodic Hann window, power spectrum.
	pad := nFFT / 2
	padded := make([]float64, len(x)+2*pad)
	copy(padded[pad:], x)
	for i := 0; i < pad; i++ {
		padded[pad-1-i] = x[i+1]
		padded[pad+len(x)+i] = x[len(x)-2-i]
	}
	window := make([]float64, nFFT)
	for n := range window {
		window[n] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/nFFT)
	}
	fft := fourier.NewFFT(nFFT)
	frame := make([]float64, nFFT)
	coeff := make([]complex128, nFFT/2+1)
	power := make([]float64, nFFT/2+1)
	logMel := make([]float64, melBins*melFrames)
	maxLog := math.Inf(-1)
	for f := 0; f < melFrames; f++ { // the last frame is dropped, as Whisper does
		for n := range frame {
			frame[n] = padded[f*hopLength+n] * window[n]
		}
		fft.Coefficients(coeff, frame)
		for k, c := range coeff {
			power[k] = real(c)*real(c) + imag(c)*imag(c)
		}
		for m := 0; m < melBins; m++ {
			var s float64
			for k := range power {
				s += melFilters[k][m] * power[k]
			}
			v := math.Log10(max(s, 1e-10))
			logMel[m*melFrames+f] = v
			maxLog = max(maxLog, v)
		}
	}
	out := make([]float32, len(logMel))
	for i, v := range logMel {
		out[i] = float32((max(v, maxLog-8) + 4) / 4)
	}
	return out
}

// slaneyMelFilters builds the triangular mel filter bank with Slaney's mel
// scale and area normalization, shaped [frequency bin][mel bin].
func slaneyMelFilters(nFreq, nMel int, fMin, fMax, rate float64) [][]float64 {
	hzToMel := func(f float64) float64 {
		if f < 1000 {
			return 3 * f / 200
		}
		return 15 + math.Log(f/1000)*27/math.Log(6.4)
	}
	melToHz := func(m float64) float64 {
		if m < 15 {
			return 200 * m / 3
		}
		return 1000 * math.Exp(math.Log(6.4)*(m-15)/27)
	}
	lo, hi := hzToMel(fMin), hzToMel(fMax)
	pts := make([]float64, nMel+2)
	for i := range pts {
		pts[i] = melToHz(lo + (hi-lo)*float64(i)/float64(nMel+1))
	}
	out := make([][]float64, nFreq)
	for k := range out {
		out[k] = make([]float64, nMel)
		fk := rate / 2 * float64(k) / float64(nFreq-1)
		for m := 0; m < nMel; m++ {
			down := (fk - pts[m]) / (pts[m+1] - pts[m])
			up := (pts[m+2] - fk) / (pts[m+2] - pts[m+1])
			out[k][m] = max(0, min(down, up)) * 2 / (pts[m+2] - pts[m])
		}
	}
	return out
}

// SmartTurn runs the Smart Turn v3 ONNX model. Not safe for concurrent use.
type SmartTurn struct {
	session *ort.AdvancedSession
	input   *ort.Tensor[float32]
	output  *ort.Tensor[float32]
}

// NewSmartTurn opens the model file. Use the fp32 export
// (smart-turn-v3.2-gpu.onnx; it runs on CPU in about 20 ms): the int8 export
// moves by several points on feature differences near 1e-4. Call
// InitRuntime first.
func NewSmartTurn(modelPath string) (*SmartTurn, error) {
	s := &SmartTurn{}
	var err error
	if s.input, err = ort.NewEmptyTensor[float32](ort.NewShape(1, melBins, melFrames)); err != nil {
		return nil, fmt.Errorf("smartturn: input tensor: %w", err)
	}
	if s.output, err = ort.NewEmptyTensor[float32](ort.NewShape(1, 1)); err != nil {
		s.Close()
		return nil, fmt.Errorf("smartturn: output tensor: %w", err)
	}
	s.session, err = ort.NewAdvancedSession(modelPath, []string{"input_features"}, []string{"logits"},
		[]ort.Value{s.input}, []ort.Value{s.output}, nil)
	if err != nil {
		s.Close()
		return nil, fmt.Errorf("smartturn: open %s: %w", modelPath, err)
	}
	return s, nil
}

// Prob returns the probability that the turn is complete, given the caller's
// audio up to now at 16 kHz (only the last 8 s are used). The ONNX model
// already applies the sigmoid.
func (s *SmartTurn) Prob(pcm []float32) (float32, error) {
	copy(s.input.GetData(), WhisperFeatures(pcm))
	if err := s.session.Run(); err != nil {
		return 0, fmt.Errorf("smartturn: run: %w", err)
	}
	return s.output.GetData()[0], nil
}

// Close frees the session and tensors.
func (s *SmartTurn) Close() error {
	if s.session != nil {
		s.session.Destroy()
	}
	if s.input != nil {
		s.input.Destroy()
	}
	if s.output != nil {
		s.output.Destroy()
	}
	return nil
}
