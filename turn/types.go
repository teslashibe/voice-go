package turn

import (
	"context"
	"time"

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
type Deps struct {
	STT   stt.Transcriber
	Model llm.Model
	Voice tts.Voice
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
}

// Input is everything a turn needs.
type Input struct {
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
}

// Timing is how long each stage took, from the decided end of turn.
type Timing struct {
	Transcribed time.Duration // transcript back
	FirstToken  time.Duration // first text or tool call from the model
	FirstSpoken time.Duration // first complete sentence handed to the voice
	FirstAudio  time.Duration // first audio from the voice
	Done        time.Duration // all audio made
	ToolRounds  int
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
}
