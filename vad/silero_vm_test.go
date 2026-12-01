//go:build vm

// Runs on the GPU machine only (go test -tags vm ./vad/), where the
// onnxruntime library, the Silero model and the Kokoro server are installed.
// The speech is synthetic: Kokoro reads a fixed sentence.
package vad

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"testing"
	"time"

	"github.com/teslashibe/voice-go/audio"
)

func kokoroPCM(t *testing.T, cfg vmConfig, text string) []int16 {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"model": "kokoro", "input": text, "voice": cfg.TTSVoice, "response_format": "pcm"})
	resp, err := http.Post(cfg.TTSURL+"/audio/speech", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("tts: %v", err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		t.Fatalf("tts status %d", resp.StatusCode)
	}
	pcm := make([]int16, len(raw)/2)
	binary.Read(bytes.NewReader(raw[:len(pcm)*2]), binary.LittleEndian, pcm)
	return pcm
}

func TestSileroFindsATurnInPhoneAudio(t *testing.T) {
	cfg, err := loadVMConfig()
	if err != nil {
		t.Fatal(err)
	}
	if err := InitRuntime(cfg.ORTLibPath); err != nil {
		t.Fatalf("onnxruntime: %v", err)
	}
	det, err := NewSilero(cfg.VADModelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer det.Close()

	speech := audio.PhonePath(audio.Resample(kokoroPCM(t, cfg, "Hi, I'd like to book a follow-up appointment for next week, please."), 24000, 16000))
	lead := make([]int16, 16000/2) // 0.5 s of silence before
	tail := make([]int16, 16000)   // 1 s after
	stream := append(append(lead, speech...), tail...)
	speechEnd := time.Duration(len(lead)+len(speech)) * time.Second / 16000

	ep := NewEndpointer(EndpointerConfig{Threshold: cfg.VADThreshold, MinSpeech: cfg.VADMinSpeech, Silence: cfg.VADSilence})
	var evs []Event
	var worst time.Duration
	for i := 0; i+FrameSamples <= len(stream); i += FrameSamples {
		start := time.Now()
		p, err := det.Prob(audio.ToFloat32(stream[i : i+FrameSamples]))
		if err != nil {
			t.Fatal(err)
		}
		if d := time.Since(start); d > worst {
			worst = d
		}
		if ev := ep.Push(p); ev.Kind != None {
			evs = append(evs, ev)
		}
	}
	t.Logf("events %+v; slowest frame %v", evs, worst)
	if len(evs) == 0 || evs[0].Kind != SpeechStart {
		t.Fatalf("no speech found: %+v", evs)
	}
	last := evs[len(evs)-1]
	if last.Kind != TurnEnd {
		t.Fatalf("turn never ended: %+v", evs)
	}
	// Kokoro trims little silence, so the detected end should sit near the real one.
	if diff := last.SpeechEnd - speechEnd; diff < -400*time.Millisecond || diff > 200*time.Millisecond {
		t.Fatalf("speech end found at %v, audio ends at %v", last.SpeechEnd, speechEnd)
	}
	if worst > 10*time.Millisecond {
		t.Fatalf("slowest VAD frame took %v, want under 10ms on CPU", worst)
	}
}
