# voice-go

A voice agent pipeline in Go: speech to text, a language model with tools, and text to speech, run per call over a phone line or an app's WebSocket, with the timings and thresholds exposed as settings

It started as three separate voice products: a clinic phone agent, an iPhone voice assistant and a coaching app. Each had solved a different part of the problem, so this module brings those parts together.

## Packages

| Package | What it does |
|---|---|
| `session` | Runs one call: listens, decides when the caller has finished, runs a turn, speaks, handles barge-in, idle prompts, silence and duration limits, and reports every event to an observer. `Line` is the interface every transport implements |
| `session/testline` | An in-memory `Line` with a fake clock, for tests and examples |
| `turn` | One turn: streams the model's reply into sentences and speech, runs tool calls on their own context, speaks a tool's start, delayed and failed lines, and falls back to a short line when a turn would end silent |
| `fillers` | Wait fillers for long tool calls, loaded from a YAML or JSON file: your phrases, when the first one plays, how often after that, a cap per wait, and per-tool overrides |
| `transport/plivo` | Plivo Audio Streams as a `Line`, answer XML, request signature checks, and the transfer, hang-up and stop-stream calls |
| `transport/ws` | A phone app's WebSocket as a `Line`: 16 kHz PCM in binary frames, paced playback, JSON control messages. The wire contract is in `transport/ws/PROTOCOL.md` |
| `stt` | The batch `Transcriber` and streaming `StreamingTranscriber` interfaces, and any OpenAI-style `/audio/transcriptions` server, with a runaway-token cap, timeouts per request and per call, one retry and an optional vocabulary prompt |
| `stt/batchstream` | The silence rule and a batch transcriber behind the streaming interface, for a recognizer that cannot stream |
| `deepgram` | Deepgram's hosted speech: Flux as a streaming recognizer (8 kHz μ-law in, partial words and end-of-turn events out, reconnect and stall detection) the pre-recorded API as a batch recognizer, and Flux text to speech as a streaming voice (stock voices). Model-improvement opt-out on every request |
| `deepgram/dgtest` | A fake Deepgram for tests, replaying scripted events |
| `llm` | Any OpenAI-style `/chat/completions` server, streamed, with tool-call assembly, a `ToolStart` event as soon as the model names a tool, reasoning settings per server, a backup server, and optional time limits to the first token and the whole reply |
| `tts` | OpenAI-style `/audio/speech` servers such as Kokoro, and ZONOS on SGLang, streamed, with a timeout on the wait for an answer, an optional one to first audio, and one retry for ZONOS |
| `vad` | Silero VAD and Smart Turn over ONNX Runtime, a pure-Go RMS detector, and an endpointer that turns frame scores into turn events |
| `audio` | μ-law, whole-buffer and streaming resampling, and a phone-path simulation for replay tests |
| `tools` | The tool interface the model calls |

## Install

```bash
go get github.com/teslashibe/voice-go@latest
```

Go 1.25 or later. The Silero and Smart Turn detectors load the ONNX Runtime shared library at run time; the RMS detector needs nothing extra. No model weights ship with this module.

## How a call runs

```
carrier or app ──Line──▶ session ──▶ vad + endpointer ──▶ stt ──▶ turn ──▶ llm (+ tools)
                  ▲                                                 │
                  └──────────── Play / Clear / Played ◀── tts ◀─────┘
```

The transport turns its wire format into PCM frames. The session decides when the caller has finished, transcribes, runs the turn and plays the reply sentence by sentence, with a mark on each sentence. When the caller talks over the agent, the session clears the line and keeps in the model's history only the sentences the caller heard. While a tool call runs long, the session plays the tool's own lines and your wait fillers, and none of them enter the model's history.

## Wait fillers

```yaml
lines:
  - One moment while I pull that up.
  - Okay, still checking on that for you.
first: 2.5s
every: 4s
max: 3
per_tool:
  end_call:
    off: true
```

```go
cfg, err := fillers.Load("fillers.yaml")
// ...
s, err := session.New(session.Config{ /* providers */ WaitFillers: cfg})
```

A full example is in `fillers/example.yaml`.

## WebSockets and Fiber v3

Both transports take a small `Conn` interface, so any gorilla-compatible WebSocket works

With Fiber v3 and `github.com/gofiber/contrib/v3/websocket`, pass the handler's connection straight in. Each transport's package docs show a handler.

## Status

v0.2.4 is the current version

v0.2.0 added what a live clinic line needed from v0.1: wait fillers with a keep-alive and per-tool phrases, batch tool calls with the conversation, a text end-of-turn check that can end a turn early, `Say` and `Release` for transfers that keep the line, a hallucination filter, an echo guard, a Smart Turn pool for concurrent calls, and transcript language and confidence. v0.2.1 added per-result reporting from batch tool calls, the transcript's language and confidence on each turn, `Hold` and `Resume` for a call, and a timeout on `Say`. v0.2.2 says whether the transcript's language was detected, bounds a `Say` whose voice stalls, tells a `Say` timeout from a cut, keeps a playing `Say` through `Hold`, and says when a `Hold` or `Resume` was not applied because its context ended first. v0.2.3 adds the time an end-of-turn check's pause was measured, so a check that waits for a longer pause counts from the right moment. v0.2.4 adds idle lines the model writes on the spot, a channel a running tool can watch to learn at once that the caller hung up, and an event for a reply the caller heard in full. Every package is tested with fakes and synthetic audio under the race detector. See [CHANGELOG.md](CHANGELOG.md).

Planned: ElevenLabs realtime speech to text with a batch fallback, local sherpa-onnx models, a per-turn telemetry schema with Prometheus metrics, and the replay harness that scores a pipeline against recorded calls.

Moving from the private packages this came from: see [MIGRATING.md](MIGRATING.md).

## License

Apache-2.0, in [LICENSE](LICENSE)
