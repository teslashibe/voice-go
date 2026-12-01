//go:build vm

package vad

import (
	"os"
	"strconv"
	"time"
)

// vmConfig is what the vm-tagged tests read from the environment.
type vmConfig struct {
	TTSURL, TTSVoice         string
	VADModelPath, ORTLibPath string
	VADThreshold             float64
	VADSilence, VADMinSpeech time.Duration
}

func loadVMConfig() (vmConfig, error) {
	env := func(k, d string) string {
		if v := os.Getenv(k); v != "" {
			return v
		}
		return d
	}
	ms := func(k string, d int) (time.Duration, error) {
		n, err := strconv.Atoi(env(k, strconv.Itoa(d)))
		return time.Duration(n) * time.Millisecond, err
	}
	c := vmConfig{
		TTSURL:       env("VOICE_TTS_URL", "http://127.0.0.1:8003/v1"),
		TTSVoice:     env("VOICE_TTS_VOICE", "af_heart"),
		VADModelPath: env("VOICE_VAD_MODEL", "silero_vad.onnx"),
		ORTLibPath:   env("VOICE_ORT_LIB", "libonnxruntime.so"),
	}
	var err error
	if c.VADThreshold, err = strconv.ParseFloat(env("VOICE_VAD_THRESHOLD", "0.5"), 64); err != nil {
		return c, err
	}
	if c.VADSilence, err = ms("VOICE_VAD_SILENCE_MS", 700); err != nil {
		return c, err
	}
	c.VADMinSpeech, err = ms("VOICE_VAD_MIN_SPEECH_MS", 250)
	return c, err
}
