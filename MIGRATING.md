# Moving from the private pipeline packages to voice-go

For code that used the private packages voice-go came from: only the import paths and the turn loop's API changed, and the clients keep their old fields and add new ones

## Import paths

| Before | Now |
|---|---|
| `.../pkg/audio` | `github.com/teslashibe/voice-go/audio` |
| `.../pkg/vad` | `github.com/teslashibe/voice-go/vad` |
| `.../pkg/stt` | `github.com/teslashibe/voice-go/stt` |
| `.../pkg/llm` | `github.com/teslashibe/voice-go/llm` |
| `.../pkg/tts` | `github.com/teslashibe/voice-go/tts` |
| `.../pkg/tools` | `github.com/teslashibe/voice-go/tools` |
| `.../pkg/call` | `github.com/teslashibe/voice-go/turn` (package `turn`) |

## The turn loop

- `Input.ToolStart map[string]string` became `Input.ToolLines map[string]turn.ToolLines`, where each entry has `Start`, `Delayed []DelayedLine{After, Text}`, `Failed` and a per-tool `Timeout`. A former `ToolStart[name] = line` is `ToolLines[name] = turn.ToolLines{Start: line}`.
- `Deps.Sink` and `Deps.Now` became `Deps.Play(ctx, pcm, mark)`, called once per sentence with its audio and a mark, and `Deps.Clock`. `Deps.Lines` is an optional voice for fixed lines, usually a `session.LineCache`.
- `Input.Temperature` is a `*float64` and `Input.MaxTokens`, `MaxToolRounds` and `ToolTimeout` are new; nothing is hard-coded any more. `llm.Request.Temperature` is a `*float64` too, and nil leaves the server's default.
- Tool calls run on their own context, bounded by the tool's timeout, so cancelling a turn no longer cancels a tool request already sent. `Result.ToolResults` holds every result, paired by call id.
- A turn that would end silent speaks `Input.Fallback` and asks the model once more without tools. `Result.Fallback` says why.
- `Result.Sentences` lists what was sent, with marks; `Result.HeardMessages(heard)` gives the history trimmed to what the caller heard.
- Voice errors are in `Result.VoiceErr` instead of the returned error, and an empty transcript no longer calls the model.

## New packages

`session` (one call over a `Line`), `session/testline`, `fillers` (wait fillers from a YAML or JSON file), `transport/plivo` and `transport/ws`, each described in the README

## Client additions, all optional

- `stt.OpenAI`: `APIKey`, `Timeout`, `TimeoutPerAudioSecond`, `Retries`.
- `tts.Kokoro`: `Model`, `APIKey`. `tts.Zonos3`: `HeaderTimeout`; it now resamples as a stream.
- `llm.OpenAI`: `APIKey`, `ReasoningStyle` and `ReasoningEffort`, `BackupURL`, `BackupModel`, `BackupAPIKey`, `ResponseHeaderTimeout`, and `NewHTTPClient`.
- `audio`: `NewResampler` for chunked audio.
- `vad`: `NewRMS`, a pure-Go detector that needs no ONNX Runtime.

## v0.1 to v0.2.0

Almost everything in v0.2.0 is a new field, type or method. These are the changes that can alter how existing code behaves:

- `session.BargeIn.MinWords` set to zero (or left unset) now means voice alone interrupts: the agent stops once the caller has spoken over it for `MinVoice`, with no transcript and so no backchannel check. In v0.1 zero meant one word. To keep v0.1's behaviour, set `MinWords: session.DefaultMinWords`.
- After a barge-in that transcribes to nothing, the agent now picks up again after `BargeIn.ResumeAfter` (1.5 s by default), repeating the cut sentence. Set `ResumeAfter` to a negative duration to stay silent as before.
- The session resets the voice activity detector after each caller turn. Detectors whose `Reset` does more than clear per-turn state should keep their per-line state elsewhere (`vad.RMS` already does).
- Wait fillers now stop for the rest of a tool wait once the caller has spoken at any point during it, and a filler is skipped when its audio would still be playing as a Delayed line falls due. Expect fewer fillers in those cases.
- If the `Tools` a turn is given also has a `CallBatch(ctx, tools.Batch) ([]tools.Result, error)` method, the turn now sends each round through it instead of `Call`.
- `session.Session` now holds a mutex to track its running calls. Keep using the `*Session` that `New` returns; don't copy a `Session` value.
- `Run` keeps its signature. Callers that need `Say` or `Release` on one of several calls on the same `Session` should use `Start` and the `*Call` it returns.
- `session.EntryKind` and `session.EndReason` have new values (`EntrySay`, `EntryResume`, `EndReleased`); a `switch` over them that treats unknown values as an error needs the new cases.

## v0.2.0 to v0.2.1

Everything in v0.2.1 is additive except two changes to `Say`:

- `Say` no longer waits forever for marks the line never reports. It gives up once the audio's length plus `session.DefaultSayMargin` (3 s) has passed, and counts the line as not heard. Use `SayWith` and `SayOptions{Timeout, HeardOnTimeout}` to change either.
- The caller can't barge into a `Say` line until its last mark is reported (or the wait times out). In v0.2.0 barge-in was blocked only while the line's audio was being sent.

## v0.2.1 to v0.2.2

Everything in v0.2.2 is additive except these changes to `Say`, `Hold` and `Resume`:

- A `Say` playing when `Hold` clears model audio is no longer cut. Its unheard sentences are said again after the clear and `Say` returns nil once they are heard, where v0.2.1 returned `ErrNotHeard`. The cut sentences are still reported as `BotEntry` events not heard, then again as they are said.
- `Say` no longer waits forever for a voice that stops giving audio mid-line. After `session.DefaultSaySynthTimeout` (8 s) with no audio it gives up the rest of the line and returns `ErrSayStalled`. Set `SayOptions.SynthTimeout` to a negative duration to wait as before.
- `Say` now returns `ErrSayTimeout`, `ErrSayCut` or `ErrSayStalled` where it returned `ErrNotHeard`. Each wraps `ErrNotHeard`, so `errors.Is(err, session.ErrNotHeard)` still works, but `err == session.ErrNotHeard` no longer matches.
- `Hold` and `Resume` given a ctx that has already ended now always return `ErrHoldNotApplied` or `ErrResumeNotApplied` wrapped with ctx's error, and change nothing. In v0.2.1 such a request was sometimes applied anyway. `errors.Is(err, context.Canceled)` still matches, but `err == ctx.Err()` no longer does. Once the session has taken the request they wait for its answer even if ctx ends.

## After v0.2.4 (unreleased)

Everything is additive except these:

- `tts.Kokoro` no longer waits forever for a server to start answering. After `tts.DefaultKokoroHeaderTimeout` (10 s) with no response headers, `Speak` returns `tts.ErrHeaderTimeout`. Set `Kokoro.HeaderTimeout` to a negative duration to wait as before, or to another value to change the wait. Servers that send their headers only once the audio is ready need a wait longer than their slowest sentence.
- A barge-in that cuts a turn still in progress and transcribes to nothing is now followed by the resume line (or the cut sentence) after `BargeIn.ResumeAfter`, as the v0.2.0 notes above describe. Before, that happened only when the reply had already been generated in full. Set `ResumeAfter` to a negative duration to stay silent.
- `turn.Timing.FirstToken` skips events marked `llm.Event.Injected`. Nothing in this module sets that mark, so the value changes only for a `Model` wrapper that starts setting it.
