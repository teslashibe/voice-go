package session

import (
	"context"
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
	DefaultEndOfTurnWait = 2 * time.Second
	// DefaultStreamBackstop is how long after the caller's last speech a
	// healthy streaming recognizer has to end the turn before the silence
	// rule ends it instead. It is past Deepgram Flux's own 5 s timeout, so
	// a recognizer that is working always gets there first.
	DefaultStreamBackstop = 6500 * time.Millisecond
	// DefaultMinWords is the word count v0.1 used when BargeIn.MinWords was
	// zero. Since v0.2 zero means voice alone; set MinWords to this to keep
	// the old behaviour.
	DefaultMinWords = 1
	// DefaultResumeAfter is how long after a barge-in that came to nothing
	// the agent picks up again, when BargeIn.ResumeAfter is zero.
	DefaultResumeAfter = 1500 * time.Millisecond
	// DefaultEndOfTurnCheckPause is the pause at which EndOfTurnCheck is
	// asked, when EndOfTurnCheckPause is zero.
	DefaultEndOfTurnCheckPause = 250 * time.Millisecond
	// DefaultEchoThreshold is a sensible BargeIn.EchoThreshold: more than
	// 60% of the interruption's words heard in the agent's own sentence.
	DefaultEchoThreshold = 0.6
	// DefaultIdleGenerateTimeout bounds Idle.Generate when
	// Idle.GenerateTimeout is zero.
	DefaultIdleGenerateTimeout = 3 * time.Second
)

// DefaultAckPhrases are backchannels that never interrupt the agent. Set
// BargeIn.AckPhrases to an empty, non-nil slice to have none.
var DefaultAckPhrases = []string{
	"mm-hmm", "mhm", "mm", "hmm", "uh-huh", "uh huh", "okay", "ok", "yeah", "yep", "yes",
	"right", "sure", "alright", "all right", "got it", "i see", "oh", "ah",
}

// Config sets up a Session. STT, Model, Voice and Detector are required.
type Config struct {
	// CanSplitFirstClause selects early comma boundaries in streamed replies.
	CanSplitFirstClause func(string) bool
	// OnSentenceTiming observes synthesis and transport times for turn speech.
	OnSentenceTiming func(turn.SentenceTiming)

	STT   stt.Transcriber
	Model llm.Model
	Voice tts.Voice
	Tools tools.Tools // answers ToolSpecs; required when ToolSpecs is set
	// Lines replays fixed lines (first message, fillers, tool, idle,
	// fallback and closing lines) from memory. Share one cache across calls
	// on the same Voice and warm it at startup. New makes one when nil; it
	// must wrap Voice.
	Lines *LineCache

	// Streaming, when set, is a recognizer that listens to the whole call
	// and says when the caller's turn is over and what they said. The turn
	// then ends on its end-of-turn event instead of the silence rule, and
	// its transcript reaches STT through the context (stt.WithStreamed): an
	// stt.Streamed in STT's chain answers with it, and an STT without one
	// transcribes the turn's audio itself.
	//
	// The silence rule stays as the backstop. A turn is ended by it, and
	// transcribed by STT, when the recognizer is down or went down during
	// the turn, when it heard no turn where the detector heard speech, and
	// when it is up but has not ended the turn StreamBackstop after the
	// caller's last speech. EndOfTurn and EndOfTurnCheck are not asked
	// about a turn the recognizer is following.
	//
	// Nil keeps the session exactly as it is without one.
	Streaming stt.StreamingTranscriber
	// StreamBackstop is how long after the caller's last speech a streaming
	// recognizer that is up and following the turn has to end it.
	// DefaultStreamBackstop when zero. Keep it above the recognizer's own
	// end-of-turn timeout.
	StreamBackstop time.Duration
	// EarlyEndOfTurn lets a turn begin on the streaming recognizer's early
	// end of turn (stt.StreamEarlyEndOfTurn), before the caller is known to
	// have finished. The first model request is sent at once to EarlyModel
	// and its answer kept. Nothing else happens until the recognizer's
	// final end of turn arrives with exactly the same transcript: STT and
	// Model are not asked, the caller's words are not reported, nothing is
	// spoken and no tool is called. Then the turn runs as any other, and
	// its first answer is the one already asked for when Model reaches an
	// llm.Prefetched with the same request.
	//
	// If the caller goes on (stt.StreamTurnResumed), the final transcript
	// differs, the recognizer goes down, the silence rule ends the turn or
	// the agent says something meanwhile, the early turn is cancelled and
	// leaves nothing behind: no history, no speech, no tool call. It costs
	// model requests that are thrown away.
	//
	// Off by default. It needs Streaming, a recognizer that reports early
	// ends, and EarlyModel.
	EarlyEndOfTurn bool
	// EarlyModel is the model provider's own client, with none of the
	// wrappers Model may carry: all an early turn touches before it is
	// confirmed. Build Model as wrappers around llm.Prefetched{Base:
	// EarlyModel} so the answer asked for early is used.
	EarlyModel llm.Model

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
	// EndOfTurnCheck, when set, is asked once the caller has paused for
	// EndOfTurnCheckPause, with their words so far and the agent's last
	// line, before the silence rule (Endpointer.Silence) would end the
	// turn. It can end the turn at once, leave it to the silence rule, or
	// keep listening past it (up to EndOfTurnWait). It is asked again at
	// each new pause, and its answer is dropped if the caller speaks again
	// before it comes. It runs on its own goroutine and may take a while
	// (a model call); ctx ends with the call. EndOfTurn still applies when
	// it says TurnWait before the silence rule fires.
	//
	// If the silence rule fires while the check for the current pause is
	// still out, the turn waits for it, up to EndOfTurnWait from the end of
	// speech: TurnEndNow, TurnWait or a failed transcript then end the turn
	// at once, TurnKeepListening keeps listening until EndOfTurnWait or new
	// speech, and no answer by EndOfTurnWait ends the turn then.
	EndOfTurnCheck func(ctx context.Context, c TurnCheck) TurnDecision
	// EndOfTurnCheckPause is the pause that triggers EndOfTurnCheck, such
	// as 200 ms; DefaultEndOfTurnCheckPause when zero. Pauses are measured
	// in detector frames (32 ms), so the check is asked at the first frame
	// at or past it.
	EndOfTurnCheckPause time.Duration

	SystemPrompt  string // sent unchanged as the first message on every model call
	ToolSpecs     []llm.Tool
	Temperature   *float64 // nil leaves it unset
	MaxTokens     int      // zero leaves it to the model
	MaxToolRounds int      // zero is turn.MaxToolRounds
	ToolTimeout   time.Duration

	Language      string // speech-to-text language
	VoiceLanguage string // the voice's language; Language when empty

	FirstMessage string
	// FirstMessageSuffix chooses the closing words of a fixed welcome once
	// all the prefix's playback marks have arrived.
	FirstMessageSuffix func() string
	// FixedReply is consulted for final caller turns, never speculative
	// barge-in transcripts. Its responses use the normal interruptible path.
	FixedReply func(stt.Transcript) string
	// LongSpeechProbe inspects ongoing speech after LongSpeechAfter. Only a
	// rejected partial with a RecoveryHint can elicit a FixedReply. A final
	// turn, an intervening reply or a closed call invalidates the probe.
	LongSpeechAfter time.Duration
	LongSpeechProbe func(context.Context, []int16) stt.Transcript
	// FirstMessageInterruptible lets the caller cut into the first message.
	// When false, what the caller says meanwhile is answered after it.
	FirstMessageInterruptible bool
	// FirstMessageFromModel has the model write the greeting as the call
	// connects, from the system prompt, instead of saying FirstMessage
	// (which is then unused). Tools are not offered for it. Its sentences
	// are reported as EntryFirst and join the history like any reply.
	FirstMessageFromModel bool
	// FirstMessagePrompt, when set with FirstMessageFromModel, is sent as a
	// user message on that one request (some chat templates need one) and
	// is left out of the history.
	FirstMessagePrompt string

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
	// ToolProgress is an optional one-shot pending-tool line, separately gated from ordinary fillers.
	ToolProgress func([]llm.ToolCall) *turn.ToolProgress
	// Fallback is said when a turn would end with no audio, before the
	// model is asked once more.
	Fallback string

	// IgnoreTexts are things the speech-to-text model tends to hear in
	// noise or silence ("Thank you.", "you", "."). When the agent is quiet,
	// a caller turn whose whole transcript is one of them gets no reply and
	// is reported as a CallerTurn with Ignored set. Matching ignores case,
	// punctuation and spacing.
	IgnoreTexts []string
	// MinConfidence, when above zero, likewise ignores a caller turn into
	// quiet whose transcript has a Confidence below it. Transcripts that
	// carry no confidence are kept.
	MinConfidence float64

	// Prefill sends the model the system prompt and tools with max tokens 1
	// as the call connects, so its prompt cache is warm for the first turn.
	Prefill bool

	// Outbound configures call-start behavior for outbound calls (waiting
	// for the callee, voicemail detection and message playback, and call
	// screener handling). Nil keeps standard inbound call-start behavior.
	Outbound *OutboundConfig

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
	// MinWords is how many words the check needs. Zero means voice alone
	// interrupts: once the caller has spoken over the agent for MinVoice the
	// agent stops, with no transcript needed (and so no AckPhrases,
	// InterruptPhrases or echo check). Set DefaultMinWords for v0.1's
	// default of one word.
	MinWords int
	// RequireWords optionally requires at least one recognized word even when
	// MinWords is zero. It is consulted on the session event loop for each
	// partial and final check, so the caller can enable it only while needed.
	RequireWords func() bool
	// HoldPartialWords, when it returns true, keeps a streaming recognizer's
	// partial words from interrupting. Speech over the agent is then checked
	// through Config.STT, while it goes on and when it ends, exactly as
	// without a streaming recognizer. It is for an application whose STT
	// wrapper decides what may interrupt (background speech on a noisy
	// line, say), which partial words would otherwise go around. It is
	// consulted on the session event loop.
	HoldPartialWords func() bool
	// FixedReplyHints permits an empty final transcript with one of these
	// application-approved hints to replace interruptible playback with
	// Config.FixedReply. It never interrupts a protected first message.
	FixedReplyHints []string
	// AckPhrases are backchannels that never interrupt: speech made only of
	// these is ignored while the agent talks. DefaultAckPhrases when nil.
	AckPhrases []string
	// InterruptPhrases always interrupt when heard anywhere in the
	// caller's words over the agent, whatever MinWords, AckPhrases and the
	// echo check say ("stop", "hold on"). Matching ignores case and
	// punctuation.
	InterruptPhrases []string
	// Backoff is how long after a barge-in clears the line the agent waits
	// before its audio starts again. Zero starts as soon as there is audio.
	Backoff time.Duration
	// ResumeAfter: when a barge-in comes to nothing (the interruption
	// transcribes to no words, or only to IgnoreTexts) and no caller
	// turn follows, the agent picks up again this long after the clear, or
	// once the caller stops if they are still making noise then. It says
	// ResumeLine, or when that is empty repeats the sentence that was cut.
	// DefaultResumeAfter when zero; negative never resumes.
	ResumeAfter time.Duration
	// ResumeLine is said to pick up after a barge-in that came to nothing.
	// Empty repeats the cut sentence.
	ResumeLine string
	// EchoThreshold, when above zero, ignores an interruption when more than
	// this share of its words (0 to 1) appear in the sentence the agent is
	// saying or just said, as when a phone's speaker leaks the agent's voice
	// back into its microphone. DefaultEchoThreshold is a sensible value.
	EchoThreshold float64
}

// Idle says something when nobody has spoken for a while.
type Idle struct {
	After time.Duration // shared silence before each idle line
	Max   int           // most idle lines between caller turns
	Lines []string      // said in order, repeating
	// KeepCount keeps the count of idle lines said when the caller speaks,
	// so Max caps idle lines over the whole call. False starts the count
	// again each time the caller speaks.
	KeepCount bool
	// Generate, when set, writes each idle line when it falls due, in place
	// of the next of Lines (IdleFromModel asks the session's model). The
	// line it writes is said like a fixed idle line: it counts toward Max,
	// the caller can cut into it, it is reported as a BotEntry of kind
	// EntryIdle, and like a fixed idle line it stays out of the model's
	// history. It is spoken through Voice, not the line cache, so the cache
	// doesn't keep every line ever written. While it runs the agent counts
	// as quiet to the caller: if they start speaking, ctx is cancelled, its
	// answer is dropped and their words are a turn as usual. A Say, Hold,
	// Release or the call ending drop it too. When it fails, returns only
	// spaces or takes longer than GenerateTimeout, the next of Lines is said
	// instead, or nothing when Lines is empty; the attempt still counts
	// toward Max, and the next idle line falls due After later. ctx carries
	// LineGone and ends with the call.
	Generate func(ctx context.Context, in IdleInput) (string, error)
	// GenerateTimeout bounds Generate, on the session clock;
	// DefaultIdleGenerateTimeout when zero.
	GenerateTimeout time.Duration
}

// TurnCheck is what EndOfTurnCheck is asked at a pause.
type TurnCheck struct {
	Audio         []int16       // the utterance so far, 16 kHz
	Transcript    string        // the caller's words so far
	LastAgentLine string        // the last sentence the caller heard from the agent
	Pause         time.Duration // silence since the caller last spoke
	// AskedAt is the session clock's time when Pause was measured, before
	// the utterance was transcribed. Pause holds at that instant, so a check
	// that waits for a longer pause counts from here: the pause now is
	// Pause + clock.Since(AskedAt), with Config.Clock.
	AskedAt time.Time
}

// TurnDecision is EndOfTurnCheck's answer.
type TurnDecision int

const (
	// TurnWait leaves the turn to the silence rule and EndOfTurn.
	TurnWait TurnDecision = iota
	// TurnEndNow ends the caller's turn at once.
	TurnEndNow
	// TurnKeepListening says the caller isn't done: when the silence rule
	// would end the turn, keep listening, up to EndOfTurnWait of silence.
	TurnKeepListening
)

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
	if c.StreamBackstop == 0 {
		c.StreamBackstop = DefaultStreamBackstop
	}
	if c.BargeIn.MinVoice == 0 {
		c.BargeIn.MinVoice = DefaultMinVoice
	}
	if c.BargeIn.ResumeAfter == 0 {
		c.BargeIn.ResumeAfter = DefaultResumeAfter
	}
	if c.EndOfTurnCheckPause == 0 {
		c.EndOfTurnCheckPause = DefaultEndOfTurnCheckPause
	}
	if c.BargeIn.AckPhrases == nil {
		c.BargeIn.AckPhrases = DefaultAckPhrases
	}
	if c.Idle.GenerateTimeout == 0 {
		c.Idle.GenerateTimeout = DefaultIdleGenerateTimeout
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
	if c.Outbound != nil {
		ob := *c.Outbound
		ob.defaults()
		c.Outbound = &ob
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
		"BargeIn.Backoff": c.BargeIn.Backoff, "EndOfTurnCheckPause": c.EndOfTurnCheckPause,
		"Idle.GenerateTimeout": c.Idle.GenerateTimeout, "StreamBackstop": c.StreamBackstop,
	} {
		if d < 0 {
			errs = append(errs, fmt.Errorf("%s is negative", name))
		}
	}
	if c.EarlyEndOfTurn && (c.Streaming == nil || c.EarlyModel == nil) {
		errs = append(errs, errors.New("EarlyEndOfTurn needs Streaming and EarlyModel"))
	}
	if c.MaxTokens < 0 || c.MaxToolRounds < 0 || c.BargeIn.MinWords < 0 || c.Idle.Max < 0 {
		errs = append(errs, errors.New("MaxTokens, MaxToolRounds, BargeIn.MinWords and Idle.Max must not be negative"))
	}
	if c.BargeIn.EchoThreshold < 0 || c.BargeIn.EchoThreshold > 1 || c.MinConfidence < 0 || c.MinConfidence > 1 {
		errs = append(errs, errors.New("BargeIn.EchoThreshold and MinConfidence must be between 0 and 1"))
	}
	if c.Idle.Max > 0 && (c.Idle.After <= 0 || len(c.Idle.Lines) == 0 && c.Idle.Generate == nil) {
		errs = append(errs, errors.New("Idle.Max needs Idle.After, and Idle.Lines or Idle.Generate"))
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
	if c.Outbound != nil {
		if err := c.Outbound.validate(); err != nil {
			errs = append(errs, err)
		}
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("session: %w", err)
	}
	return nil
}

// FixedLines lists every fixed line the config can say, to warm a LineCache.
func (c Config) FixedLines() []string {
	out := []string{c.FirstMessage, c.SilenceMessage, c.MaxDurationMessage, c.Filler, c.Fallback, c.BargeIn.ResumeLine}
	out = append(out, c.Idle.Lines...)
	for _, tl := range c.ToolLines {
		out = append(out, tl.Start, tl.Failed, tl.Complete, tl.Filler)
		for _, d := range tl.Delayed {
			out = append(out, d.Text)
		}
	}
	out = append(out, c.WaitFillers.Lines...)
	for _, t := range c.WaitFillers.PerTool {
		out = append(out, t.Lines...)
	}
	if c.Outbound != nil {
		out = append(out, c.Outbound.VoicemailMessage, c.Outbound.ScreenerLine, c.Outbound.ScreenerFollowup)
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
