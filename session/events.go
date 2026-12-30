package session

import (
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/turn"
)

// EndReason says why a call ended.
type EndReason string

const (
	EndLineClosed     EndReason = "line_closed"     // the line went away or the caller's audio ended
	EndSilenceTimeout EndReason = "silence_timeout" // nobody spoke for SilenceTimeout
	EndMaxDuration    EndReason = "max_duration"    // the call reached MaxDuration
	EndCancelled      EndReason = "cancelled"       // Run's context ended
	EndReleased       EndReason = "released"        // Release handed the line back without hanging up
	EndVoicemail      EndReason = "voicemail"       // outbound call reached voicemail and left or ended its message
	EndUnreachable    EndReason = "unreachable"     // outbound call: a recording said the callee can't be reached; nothing was said
	EndError          EndReason = "error"           // the session could not go on
)

// EntryKind says what a bot entry is.
type EntryKind = turn.Kind

const (
	EntryReply                = turn.KindReply
	EntryFiller               = turn.KindFiller
	EntryToolLine             = turn.KindToolLine
	EntryWaitFiller           = turn.KindWaitFiller
	EntryFallback             = turn.KindFallback
	EntryFirst      EntryKind = "first"
	EntryIdle       EntryKind = "idle"
	EntryClosing    EntryKind = "closing"
	EntrySay        EntryKind = "say"    // a line asked for with Say
	EntryResume     EntryKind = "resume" // picking up after a barge-in that came to nothing
)

// Event is something that happened on a call. Times are from call start.
// It is one of CallerTurn, BotEntry, ToolCall, ToolResult, TurnTimings,
// ReplyHeard, BargedIn, StreamState, EarlyTurn or CallEnded.
type Event interface{ event() }

// What ended a caller's turn, for CallerTurn.EndedBy.
const (
	// TurnEndedBySilence: the silence rule. With a streaming recognizer it
	// is the backstop.
	TurnEndedBySilence = "silence"
	// TurnEndedByStream: the streaming recognizer's end-of-turn event.
	TurnEndedByStream = "stream"
	// TurnEndedByCheck: Config.EndOfTurnCheck said the caller was done.
	TurnEndedByCheck = "check"
)

// CallerTurn is something the caller said.
type CallerTurn struct {
	Text       string
	Start, End time.Duration
	// Ignored is set for speech that did not become a turn: a backchannel
	// while the agent talked, or nothing intelligible.
	Ignored bool
	// DuringTool is set for words said while a tool ran; they join the
	// model's next round.
	DuringTool bool
	// Language, Confidence and NoSpeechProb are what the transcriber said
	// about the words, as in stt.Transcript: empty or nil when it didn't
	// say.
	Language     string
	Confidence   *float64
	NoSpeechProb *float64
	// LanguageDetected is set when Language is what the transcriber
	// detected, because Config.Language named none, rather than an echo of
	// the language the request named; see stt.Transcript.LanguageDetected.
	LanguageDetected bool
	// Recognizer names what gave the words (stt.Transcript.Source), empty
	// when the transcriber has no name.
	Recognizer string
	// Backup is set when a backup gave the words: the transcriber's own
	// (stt.Transcript.Backup), or, on a call with a streaming recognizer,
	// the silence rule and STT because the recognizer did not end this turn.
	Backup bool
	// EndedBy says what ended the turn: TurnEndedBySilence,
	// TurnEndedByStream or TurnEndedByCheck. It is empty for words that
	// were not a turn of their own.
	EndedBy string
	// FinalAfter is the time from the end of the caller's speech to the
	// final transcript being in hand: the end-of-turn wait plus any
	// transcription. Zero when the end of speech is not known.
	FinalAfter time.Duration
	// Early is set when the turn's reply was begun on an early end of turn
	// that the final one confirmed (Config.EarlyEndOfTurn).
	Early bool
}

// BotEntry is one sentence the agent sent to the line.
type BotEntry struct {
	Text     string
	Kind     EntryKind
	Tool     string        // for tool lines and fillers
	At       time.Duration // when its audio was sent
	Duration time.Duration // length of its audio
	// Heard is false when a barge-in or the end of the call cut it before
	// the line reported it played.
	Heard bool
}

// ToolCall is a tool request as it was sent.
type ToolCall struct {
	At   time.Duration
	Call llm.ToolCall
}

// ToolResult is a tool's answer, paired with its call by Result.CallID.
type ToolResult struct {
	At     time.Duration
	Result turn.ToolResult
}

// TurnTimings are one turn's stage timings.
type TurnTimings struct {
	At        time.Duration
	Timing    turn.Timing
	Fallback  turn.FallbackCause
	Cancelled bool
	Err       error
}

// BargedIn is the caller cutting the agent off.
type BargedIn struct {
	At      time.Duration // when the caller started speaking
	Latency time.Duration // from the caller's speech start to the line being cleared
	Text    string        // the words that qualified
}

// CallEnded is always the last event.
type CallEnded struct {
	At     time.Duration
	Reason EndReason
	Err    error
}

// callerTurn is a CallerTurn for words the transcriber gave in tr.
func callerTurn(text string, tr stt.Transcript, start, end time.Duration) CallerTurn {
	return CallerTurn{Text: text, Start: start, End: end,
		Language: tr.Language, Confidence: tr.Confidence, NoSpeechProb: tr.NoSpeechProb,
		LanguageDetected: tr.LanguageDetected, Recognizer: tr.Source, Backup: tr.Backup}
}

// StreamState reports the streaming recognizer (Config.Streaming) starting
// to listen or stopping. While it is down the silence rule ends turns and
// STT transcribes them.
type StreamState struct {
	At time.Duration
	Up bool
	// Err is why it went down, or why it could not be opened.
	Err error
	// Final is set when it will not come back for the rest of the call.
	Final bool
}

func (StreamState) event() {}

// EarlyTurn reports what became of a turn begun on an early end of turn
// (Config.EarlyEndOfTurn). A used one goes on to its CallerTurn and reply;
// a withdrawn one was cancelled before it reported, said or did anything.
type EarlyTurn struct {
	At   time.Duration // when the model was asked
	Text string        // the transcript at the early end of turn
	// Used: the final end of turn came with the same transcript and the
	// turn went ahead.
	Used bool
	// Lead is how long before the final end of turn the turn was begun,
	// for a used turn. TurnTimings' Timing.EarlyLead says whether the
	// answer asked for then was the one used.
	Lead time.Duration
	// Reason says why a turn was withdrawn: "resumed" (the caller went
	// on), "changed" (the final transcript differed), "down" (the
	// recognizer went down), "silence" (the silence rule or the
	// end-of-turn check ended the turn), "busy" (the agent was no longer
	// free to answer), "held" (the call was put on hold), "failed" (the
	// turn ended by itself before it was confirmed) or "ended" (the call
	// did).
	Reason string
}

func (EarlyTurn) event() {}

func (CallerTurn) event()  {}
func (BotEntry) event()    {}
func (ToolCall) event()    {}
func (ToolResult) event()  {}
func (TurnTimings) event() {}
func (BargedIn) event()    {}
func (CallEnded) event()   {}

// ReplyHeard says the caller heard a turn's reply in full: the turn ran to
// the end and the line reported every sentence of the model's words (its
// own sentences, not fillers, tool lines or the fallback) as played. It
// comes right after the BotEntry of the last of them. A turn that was cut,
// or whose reply had any sentence cut or not sent in full, gets none, and
// so does a turn with no words of the model's.
type ReplyHeard struct {
	At        time.Duration
	Text      string // the reply's sentences, joined by spaces
	Sentences int    // how many sentences the reply had
	// First is set for the greeting the model wrote
	// (Config.FirstMessageFromModel).
	First bool
}

func (ReplyHeard) event() {}
