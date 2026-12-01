package session

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"time"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
	"github.com/teslashibe/voice-go/turn"
	"github.com/teslashibe/voice-go/vad"
)

// Defaults for settings left at zero.
const (
	DefaultSilence       = 700 * time.Millisecond // endpointer silence that ends a turn
	DefaultThreshold     = 0.5
	DefaultMinSpeech     = 96 * time.Millisecond
	DefaultMinVoice      = 400 * time.Millisecond
	DefaultMinWords      = 1
	DefaultEndOfTurnWait = 2 * time.Second
)

// DefaultAckPhrases are backchannels that never interrupt the agent. Set
// BargeIn.AckPhrases to an empty, non-nil slice to have none.
var DefaultAckPhrases = []string{
	"mm-hmm", "mhm", "mm", "hmm", "uh-huh", "uh huh", "okay", "ok", "yeah", "yep", "yes",
	"right", "sure", "alright", "all right", "got it", "i see", "oh", "ah",
}

// Config sets up a Session. STT, Model, Voice and Detector are required.
type Config struct {
	STT   stt.Transcriber
	Model llm.Model
	Voice tts.Voice
	Tools tools.Tools // answers ToolSpecs; required when ToolSpecs is set
	// Lines replays fixed lines (first message, fillers, tool, idle,
	// fallback and closing lines) from memory. Share one cache across calls
	// on the same Voice and warm it at startup. New makes one when nil; it
	// must wrap Voice.
	Lines *LineCache

	// Detector makes the call's voice activity detector (one per call).
	Detector func() (vad.Detector, error)
	// Endpointer reads the detector's scores. Zero fields take DefaultThreshold,
	// DefaultMinSpeech and DefaultSilence (700 ms).
	Endpointer vad.EndpointerConfig
	// EndOfTurn, when set, is asked at each pause whether the caller has
	// finished (Smart Turn plugs in here; see SmartTurnHook). It gets the
	// utterance at 16 kHz. If it says no, the session keeps listening, and
	// ends the turn anyway after EndOfTurnWait of silence.
	EndOfTurn     func(pcm16k []int16) bool
	EndOfTurnWait time.Duration // DefaultEndOfTurnWait when zero

	SystemPrompt  string // sent unchanged as the first message on every model call
	ToolSpecs     []llm.Tool
	Temperature   *float64 // nil leaves it unset
	MaxTokens     int      // zero leaves it to the model
	MaxToolRounds int      // zero is turn.MaxToolRounds
	ToolTimeout   time.Duration

	Language      string // speech-to-text language
	VoiceLanguage string // the voice's language; Language when empty

	FirstMessage string
	// FirstMessageInterruptible lets the caller cut into the first message.
	// When false, what the caller says meanwhile is answered after it.
	FirstMessageInterruptible bool

	BargeIn BargeIn
	Idle    Idle

	// SilenceTimeout ends the call after this long with nobody speaking
	// (idle lines don't count as speech), saying SilenceMessage first.
	SilenceTimeout time.Duration
	SilenceMessage string
	// MaxDuration ends the call this long after it starts, saying
	// MaxDurationMessage first.
	MaxDuration        time.Duration
	MaxDurationMessage string

	ToolLines map[string]turn.ToolLines
	// Filler is said once per round for a tool with no Start line.
	Filler string
	// WaitFillers are said during long tool calls.
	WaitFillers fillers.Config
	// Fallback is said when a turn would end with no audio, before the
	// model is asked once more.
	Fallback string

	// Prefill sends the model the system prompt and tools with max tokens 1
	// as the call connects, so its prompt cache is warm for the first turn.
	Prefill bool

	// Observer receives the call's events for records, one at a time.
	Observer func(Event)

	Clock turn.Clock  // nil is the system clock
	Rand  rand.Source // shuffles wait fillers; nil is random
}

// BargeIn decides when the caller's speech cuts the agent off.
type BargeIn struct {
	// MinVoice is how long the caller must speak before the words are
	// checked. DefaultMinVoice when zero.
	MinVoice time.Duration
	// MinWords is how many words the check needs. DefaultMinWords when zero.
	MinWords int
	// AckPhrases are backchannels that never interrupt: speech made only of
	// these is ignored while the agent talks. DefaultAckPhrases when nil.
	AckPhrases []string
}

// Idle says something when nobody has spoken for a while.
type Idle struct {
	After time.Duration // shared silence before each idle line
	Max   int           // most idle lines between caller turns
	Lines []string      // said in order, repeating
}

func (c *Config) defaults() {
	e := &c.Endpointer
	if e.Threshold == 0 {
		e.Threshold = DefaultThreshold
	}
	if e.MinSpeech == 0 {
		e.MinSpeech = DefaultMinSpeech
	}
	if e.Silence == 0 {
		e.Silence = DefaultSilence
	}
	if c.EndOfTurnWait == 0 {
		c.EndOfTurnWait = DefaultEndOfTurnWait
	}
	if c.BargeIn.MinVoice == 0 {
		c.BargeIn.MinVoice = DefaultMinVoice
	}
	if c.BargeIn.MinWords == 0 {
		c.BargeIn.MinWords = DefaultMinWords
	}
	if c.BargeIn.AckPhrases == nil {
		c.BargeIn.AckPhrases = DefaultAckPhrases
	}
	if c.Clock == nil {
		c.Clock = turn.SystemClock{}
	}
	if c.VoiceLanguage == "" {
		c.VoiceLanguage = c.Language
	}
	if c.Lines == nil {
		c.Lines = NewLineCache(c.Voice)
	}
}

func (c *Config) validate() error {
	var errs []error
	if c.STT == nil {
		errs = append(errs, errors.New("STT is required"))
	}
	if c.Model == nil {
		errs = append(errs, errors.New("Model is required"))
	}
	if c.Voice == nil {
		errs = append(errs, errors.New("Voice is required"))
	}
	if c.Detector == nil {
		errs = append(errs, errors.New("Detector is required"))
	}
	if len(c.ToolSpecs) > 0 && c.Tools == nil {
		errs = append(errs, errors.New("Tools is required when ToolSpecs is set"))
	}
	if c.Lines != nil && c.Voice != nil && !c.Lines.wraps(c.Voice) {
		errs = append(errs, errors.New("Lines must wrap Voice"))
	}
	for name, d := range map[string]time.Duration{
		"Endpointer.Silence": c.Endpointer.Silence, "Endpointer.MinSpeech": c.Endpointer.MinSpeech,
		"EndOfTurnWait": c.EndOfTurnWait, "ToolTimeout": c.ToolTimeout, "BargeIn.MinVoice": c.BargeIn.MinVoice,
		"Idle.After": c.Idle.After, "SilenceTimeout": c.SilenceTimeout, "MaxDuration": c.MaxDuration,
	} {
		if d < 0 {
			errs = append(errs, fmt.Errorf("%s is negative", name))
		}
	}
	if c.MaxTokens < 0 || c.MaxToolRounds < 0 || c.BargeIn.MinWords < 0 || c.Idle.Max < 0 {
		errs = append(errs, errors.New("MaxTokens, MaxToolRounds, BargeIn.MinWords and Idle.Max must not be negative"))
	}
	if c.Idle.Max > 0 && (c.Idle.After <= 0 || len(c.Idle.Lines) == 0) {
		errs = append(errs, errors.New("Idle.Max needs Idle.After and Idle.Lines"))
	}
	for name, tl := range c.ToolLines {
		for _, d := range tl.Delayed {
			if d.After <= 0 || d.Text == "" {
				errs = append(errs, fmt.Errorf("ToolLines[%q]: a delayed line needs After and Text", name))
			}
		}
		if tl.Timeout < 0 {
			errs = append(errs, fmt.Errorf("ToolLines[%q]: negative timeout", name))
		}
	}
	if err := c.WaitFillers.Validate(); err != nil {
		errs = append(errs, err)
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("session: %w", err)
	}
	return nil
}

// FixedLines lists every fixed line the config can say, to warm a LineCache.
func (c Config) FixedLines() []string {
	out := []string{c.FirstMessage, c.SilenceMessage, c.MaxDurationMessage, c.Filler, c.Fallback}
	out = append(out, c.Idle.Lines...)
	for _, tl := range c.ToolLines {
		out = append(out, tl.Start, tl.Failed)
		for _, d := range tl.Delayed {
			out = append(out, d.Text)
		}
	}
	out = append(out, c.WaitFillers.Lines...)
	for _, t := range c.WaitFillers.PerTool {
		out = append(out, t.Lines...)
	}
	var keep []string
	for _, l := range out {
		if l != "" {
			keep = append(keep, l)
		}
	}
	return keep
}

// SmartTurnHook adapts a turn-completion model (vad.SmartTurn) to
// Config.EndOfTurn: the turn is over when its probability reaches
// threshold, or when the model fails.
func SmartTurnHook(m interface {
	Prob(pcm []float32) (float32, error)
}, threshold float32) func([]int16) bool {
	return func(pcm []int16) bool {
		f := make([]float32, len(pcm))
		for i, s := range pcm {
			f[i] = float32(s) / 32768
		}
		p, err := m.Prob(f)
		return err != nil || p >= threshold
	}
}
