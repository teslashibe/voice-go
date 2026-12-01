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
