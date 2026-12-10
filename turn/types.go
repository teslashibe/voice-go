package turn

import (
	"context"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/teslashibe/voice-go/fillers"
	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tools"
	"github.com/teslashibe/voice-go/tts"
)

// MaxToolRounds is the default bound on model calls that end in tool calls
// in one turn, so a model that keeps calling tools cannot hold the line.
const MaxToolRounds = 4

// DefaultToolTimeout bounds a tool call when neither its ToolLines nor the
// Input set a timeout.
const DefaultToolTimeout = 15 * time.Second

// Kind says what a spoken sentence is.
type Kind string

const (
	KindReply      Kind = "reply"       // the model's own words
	KindFiller     Kind = "filler"      // the once-per-round Filler for a tool with no Start line
	KindToolLine   Kind = "tool_line"   // a tool's Start, Delayed or Failed line
	KindWaitFiller Kind = "wait_filler" // a wait filler during a long tool call
	KindFallback   Kind = "fallback"    // the line said when a turn would end with no audio
)

// Sentence is one piece of speech the turn sent to the line.
type Sentence struct {
	Text string
	Kind Kind
	Tool string // the tool a tool line or filler is about
	// Mark names the sentence on the line. It is empty when the sentence's
	// audio was not sent in full (cut by a cancel, or the voice failed).
	Mark string
	// Message is the index in Result.Messages of the assistant message the
	// sentence belongs to, or -1 for fixed lines that never enter history.
	Message int
	Sent    time.Time     // when its first audio went to the line
	Audio   time.Duration // length of the audio sent
}

// ToolLines are the fixed lines spoken around one tool's calls.
type ToolLines struct {
	// Start is spoken as soon as the model names the tool.
	Start string
	// Delayed lines are spoken if the tool hasn't answered After the request
	// was sent.
	Delayed []DelayedLine
	// Failed is spoken when the tool returns an error or times out.
	Failed string
	// Complete is spoken when the tool answers without an error, once per
	// round however many calls of the tool answered.
	Complete string
	// Filler is this tool's filler: spoken once per round when the model
	// names the tool and it has no Start line. Empty uses Input.Filler.
	Filler string
	// Timeout bounds the call; zero uses Input.ToolTimeout.
	Timeout time.Duration
}

// DelayedLine is a line spoken while a slow tool is still running.
type DelayedLine struct {
	After time.Duration
	Text  string
}

// ToolResult is the outcome of one tool call.
type ToolResult struct {
	CallID   string
	Name     string
	Content  string // what the model sees
	Err      error  // the tool's error, if any
	TimedOut bool
	Took     time.Duration
}

// FallbackCause says why a turn spoke its fallback line.
type FallbackCause string

const (
	NoFallback FallbackCause = ""
	// FallbackEmpty: the model answered with no words and no tool calls.
	FallbackEmpty FallbackCause = "empty_reply"
	// FallbackToolOnly: tools ran, then the model answered with no words.
	FallbackToolOnly FallbackCause = "tool_only"
	// FallbackMaxRounds: the model was still calling tools at the round limit.
	FallbackMaxRounds FallbackCause = "max_tool_rounds"
	// FallbackVoiceError: the model answered but the voice produced no audio.
	FallbackVoiceError FallbackCause = "voice_error"
	// FallbackModelError: the model call failed.
	FallbackModelError FallbackCause = "model_error"
)

// Deps are the providers a turn uses, and hooks that let a session follow it.
// SentenceTiming reports when a piece of speech moves through the turn.
// Each duration is measured from turn start. HasAudio and Played distinguish
// a zero duration from an operation the sentence never reached.
type SentenceTiming struct {
	TurnID                                       string
	Sequence                                     int
	Ready, SynthesisStart, FirstAudio, FirstPlay time.Duration
	HasAudio, Played                             bool
}

// ToolProgressState identifies the local delivery stage of an optional progress line.
type ToolProgressState int

const (
	// ProgressReserved means speech is queued or waiting for its first media write.
	ProgressReserved ToolProgressState = iota
	// ProgressDelivered means the first local media write succeeded; it is not a carrier acknowledgment.
	ProgressDelivered
	// ProgressAbandoned means a reserved line ended without a successful media write.
	ProgressAbandoned
)

// ToolProgress optionally adds one progress line while a tool round is pending.
// The scheduler waits for Quiet without agent audio. Ready must be concurrency-safe;
// it can restrict eligible rounds or require an acknowledged start line. OnState
// distinguishes a reserved line from a successful first local audio write, so
// applications can share a progress budget with later response preparation.
// A result suppresses queued/synthesizing progress. Audio already started may finish.
type ToolProgress struct {
	Text    string
	Quiet   time.Duration
	Ready   func() bool
	OnState func(ToolProgressState)
}

type Deps struct {
	ToolProgress func([]llm.ToolCall) *ToolProgress

	// OnSentenceTiming receives timings from the speaker goroutine, in order.
	OnSentenceTiming func(SentenceTiming)

	STT   stt.Transcriber
	Model llm.Model
	// EarlyModel is the provider's own client: the model with none of the
	// wrappers Model may carry. An early turn (see Early) sends its first
	// request there before it is confirmed. The answer is used only if
	// Model, asked after the confirmation, reaches an llm.Prefetched with
	// that same request. Nil sends nothing early.
	EarlyModel llm.Model
	Voice      tts.Voice
	// Lines speaks fixed lines (fillers, tool lines, the fallback). A
	// session passes its line cache here. Voice is used when nil.
	Lines tts.Voice
	Tools tools.Tools
	// Play sends 24 kHz agent audio down the line, in order. After each
	// sentence's audio it is called once with no audio and the sentence's
	// mark. Nil drops the audio.
	Play  func(ctx context.Context, pcm []int16, mark string) error
	Clock Clock // nil is the system clock
	// WaitFillers picks the phrases said during long tool calls. Nil means
	// no wait fillers.
	WaitFillers *fillers.Picker

	// OnTranscript is called with the caller's words once they are known.
	OnTranscript func(text string)
	// OnTranscribed is called with the whole transcript once the caller's
	// words are known, just before OnTranscript: the text (trimmed) and the
	// language, confidence and no-speech probability the transcriber gave.
	// When Input.Text was set nothing was transcribed and only Text is set.
	OnTranscribed func(tr stt.Transcript)
	// FixedReply can return a short, tool-free response to a finalized
	// utterance, including one that has no intelligible text.
	FixedReply func(stt.Transcript) string
	// OnSentence is called just before a sentence's mark is played.
	OnSentence func(Sentence)
	// OnToolCall is called as each tool request is sent.
	OnToolCall func(llm.ToolCall)
	// OnToolResult is called when a tool answers, fails or times out, even
	// if the turn was cancelled meanwhile.
	OnToolResult func(ToolResult)
	// Interjections is called once a round's tool results are all in. It
	// returns what the caller said while the tools ran, in order, and should
	// wait until the caller has finished speaking. Those words join the
	// next round as user messages.
	Interjections func(ctx context.Context) []string
	// CallerSpeaking reports whether the caller is speaking now. Wait
	// fillers stop for the rest of a tool wait once it does.
	CallerSpeaking func() bool
	// LastCallerSpeech reports when the caller was last heard speaking (zero
	// when never). Wait fillers stop for the rest of a tool wait once the
	// caller has spoken at any point since the wait began, not only when a
	// filler falls due mid-speech.
	LastCallerSpeech func() time.Time
	// LineDuration reports how long a fixed line's audio lasts when it is
	// known (a session passes its line cache's). The wait-filler guard uses
	// it, and EstimateSpeech when it is nil or doesn't know the line.
	LineDuration func(text, lang string) (time.Duration, bool)
	// OtherAudio reports how long audio the turn didn't send itself (such
	// as a line a session was asked to say) still has to play. Wait
	// fillers wait for it as they wait for the turn's own audio.
	OtherAudio func() time.Duration
	// Ignore, when set, is asked about the caller's words before the model
	// is called. When it says true they are treated as nothing said: no
	// model call, and Result.Ignored is set.
	Ignore func(tr stt.Transcript) bool
}

// Input is everything a turn needs.
type Input struct {
	// CanSplitFirstClause allows an early comma boundary after this prefix
	// (without the comma). A nil function uses the default splitting rules.
	CanSplitFirstClause func(string) bool

	Utterance []int16 // the caller's speech, 16 kHz
	// Text, when set, is the caller's words, and Utterance is not
	// transcribed.
	Text      string
	Lang      string // speech-to-text language, "" to let the model detect it
	VoiceLang string // language of the voice; Lang when empty
	System    string // the agent's prompt, sent as the first message unchanged
	History   []llm.Message
	Tools     []llm.Tool
	// EndOfTurn is when end of speech was decided; timings count from here.
	EndOfTurn time.Time
	// Temperature is sent to the model when set; nil leaves it at the
	// request's zero value.
	Temperature *float64
	// MaxTokens caps the model's answer; zero leaves it to the model.
	MaxTokens int
	// MaxToolRounds bounds rounds that end in tool calls; zero is MaxToolRounds.
	MaxToolRounds int
	// ToolTimeout bounds each tool call; zero is DefaultToolTimeout.
	ToolTimeout time.Duration
	// ToolLines maps a tool's name to its fixed lines.
	ToolLines map[string]ToolLines
	// Filler is spoken once per round when the model names a tool that has
	// no Start line.
	Filler string
	// Fallback is spoken when the turn would end with no audio, before the
	// model is asked once more. Empty asks again without a line.
	Fallback string
	// ID prefixes the turn's mark names ("ID.1", "ID.2", ...).
	ID string
	// Opening makes the agent speak first: nothing is transcribed and no
	// caller words are sent, so the model answers from the system prompt
	// and History alone. Text, when set, is sent to the model as a user
	// message for this turn only and left out of Result.Messages (some chat
	// templates need one). Tools are not offered.
	Opening bool
}

// Timing is how long each stage took, from the decided end of turn.
type Timing struct {
	Transcribed time.Duration // transcript back
	// FirstToken is the model's own first text or tool call. An event marked
	// llm.Event.Injected does not count, so a holding line a wrapping Model
	// had the turn say is not taken for it. Zero when the model sent none.
	FirstToken  time.Duration
	FirstSpoken time.Duration // first complete sentence handed to the voice
	FirstAudio  time.Duration // first audio from the voice
	Done        time.Duration // all audio made
	ToolRounds  int
	// EarlyLead is set for an early turn (see Early) whose first answer was
	// the one asked for early: how long before the confirmed end of turn
	// the model was asked. It is zero when that answer was not used. The
	// other timings of an early turn count from the confirmed end of turn,
	// as they do for any other turn.
	EarlyLead time.Duration
}

// Result is what happened in the turn.
type Result struct {
	Transcript  string
	Reply       string // the model's words across the turn
	ToolCalls   []llm.ToolCall
	ToolResults []ToolResult
	// Messages are the turn's messages, to extend the history. On a cancel
	// they hold everything generated; HeardMessages trims them to what the
	// caller heard.
	Messages  []llm.Message
	Sentences []Sentence // in the order they were sent
	Timing    Timing
	AudioMs   int64
	Fallback  FallbackCause
	Cancelled bool
	VoiceErr  error // the first voice error, if any; the turn carries on past it
	// Ignored is set when Deps.Ignore turned the caller's words down.
	Ignored bool
	// Language, Confidence and NoSpeechProb are what the transcriber said
	// about the caller's words, as in stt.Transcript: empty or nil when it
	// didn't say, or when Input.Text was given instead of audio.
	Language     string
	Confidence   *float64
	NoSpeechProb *float64
	// LanguageDetected is set when Language is what the transcriber
	// detected, because Input.Lang named no language, as in
	// stt.Transcript.LanguageDetected.
	LanguageDetected bool
}

// EstimateSpeech guesses how long text takes to say, for lines whose audio
// length isn't known: about 15 characters a second, and never under 300 ms.
func EstimateSpeech(text string) time.Duration {
	n := utf8.RuneCountInString(strings.TrimSpace(text))
	return max(time.Duration(n)*time.Second/15, 300*time.Millisecond)
}
