# Changelog

## Unreleased

- `stt.StreamingTranscriber`, `stt.Stream` and `stt.StreamEvent`: a recognizer that listens to a whole call. It is written the line's own audio and reports `StreamUp` and `StreamDown`, the start of a turn, partial words, an end of turn with the final words, and an early end of turn that `StreamTurnResumed` can withdraw. `stt.Transcriber` is unchanged.
- `session.Config.Streaming` and `Config.StreamBackstop` (`DefaultStreamBackstop`, 6.5 s): with a streaming recognizer the caller's turn ends on its end-of-turn event instead of the silence rule. The silence rule stays as the backstop: it ends the turn, and `Config.STT` transcribes it, when the recognizer is down or went down during the turn, when it heard no turn, and when it has not ended the turn `StreamBackstop` after the caller's last speech. `EndOfTurn` and `EndOfTurnCheck` are not asked about a turn the recognizer is following. Nil, the default, changes nothing.
- `stt.Streamed`, `stt.WithStreamed`, `stt.StreamedFrom` and `stt.StreamedUsed`: the session hands the recognizer's final transcript to `Config.STT` through the context. `stt.Streamed{Base}` answers with it and asks `Base` only for turns that have none, so wrappers around it treat streamed and batch words alike. An `STT` with no `Streamed` in it transcribes the audio itself, and the stream then only decides when the turn ends.
- `deepgram.Flux`: Deepgram Flux over a WebSocket to `/v2/listen` as an `stt.StreamingTranscriber`. 8 kHz audio is sent as μ-law with no resampling; `EOTThreshold` (0.7) and `EOTTimeout` (5 s) default to Deepgram's own; `KeyTerms`, `EagerEOTThreshold`, `LanguageHints` and the model are settings. A connection that fails, or says nothing for `StallAfter` (2 s) in the middle of a turn, is reported as `StreamDown` and dialled again, `Reconnects` (3) times in a row at most. `Close` sends `CloseStream` and a close frame. Every request carries `mip_opt_out=true` and `redact_usage=true`, and the key appears only in the `Authorization` header.
- `deepgram.Key`: the type of a Deepgram API key. It prints as `[redacted]` with every `fmt` verb, as text and JSON and in `slog`, so a client or a configuration that holds one can be printed or logged without giving it away. The key itself goes only into the `Authorization` header.
- `deepgram/dgtest`: a fake Deepgram for tests that replays scripted Flux events (a normal turn, an early end then resumed, a dropped socket, a stall, an error) and records what it was sent.
- `stt/batchstream.Recognizer`: the silence rule and a batch `stt.Transcriber` behind the streaming interface. With a session's detector and endpointer settings it ends each turn on the same frame and hands the batch recognizer the same samples as the session does on its own. `PartialEvery` re-transcribes the growing turn for partial words.
- `stt.Transcript.Source` and `Backup`, `stt.OpenAI.Name`, and `session.CallerTurn.Recognizer`, `Backup`, `EndedBy` and `FinalAfter`: which recognizer gave a turn's words, whether a backup did, what ended the turn (`TurnEndedBySilence`, `TurnEndedByStream`, `TurnEndedByCheck`) and the time from the end of the caller's speech to the final transcript. `session.StreamState` is a new `Event` for the recognizer going up and down.
- New dependency: `github.com/gorilla/websocket` v1.5.3, for the Flux client and the fake server.
- `session`: a barge-in that cuts a turn still in progress and then comes to nothing now resumes the agent after `BargeIn.ResumeAfter`, as one over a finished reply already did. The cut turn's own transcript, which the caller said before the barge-in, used to drop the pending resume when the turn finished.
- `tts.Kokoro.HeaderTimeout` and `DefaultKokoroHeaderTimeout` (10 s): a Kokoro request whose response headers have not come in that time is given up and `Speak` returns `ErrHeaderTimeout`, with any `HTTP` client. Before, a server that never answered held the request until its context ended. Negative waits as long as ctx allows. Not additive: see MIGRATING.md.
- `tts.Kokoro.FirstAudioTimeout`, `tts.Zonos3.FirstAudioTimeout` and `ErrFirstAudioTimeout`: a limit on one `Speak` call from when it is made to its first audio, with connecting, the wait for headers and Zonos3's retry all counted. A call that misses it is cancelled and not sent again. Off unless set.
- `llm.OpenAI.FirstTokenTimeout`, `llm.OpenAI.ReplyTimeout`, `ErrFirstTokenTimeout` and `ErrReplyTimeout`: limits on one `Stream` call from when it is made to its first event and to the end of its answer, with connecting, the wait for headers and a move to the backup all counted. A call that misses one is cancelled and ends with that error; the backup is not tried after it. Off unless set.
- `stt.OpenAI.TotalTimeout`: a limit on one whole `Transcribe` call, every retry included, scaled by `TimeoutPerAudioSecond` as `Timeout` is. `Timeout` already bounded each request; with a retry the call could take twice that. It fails with `ErrTimeout`. Off unless set.
- `stt.OpenAI.Prompt` and `OpenAI.PromptRefused`: words sent as the transcription request's `prompt` field, to steer the model toward names and terms it would mishear. If the server refuses a request that carries it (400, 413 or 422), the same request is sent again at once without it, outside `Retries`; when that one is answered, no client in the process sends a prompt to that `BaseURL` and `Model` again.
- `llm.Event.Injected`: marks an event the model did not send, which a `Model` that wraps another put into the stream (a `ToolStart` that only makes the turn say a holding line, a fixed line sent as `Text`). The turn acts on it as before but no longer takes it for `turn.Timing.FirstToken`, which is now the model's own first text or tool call, and zero when it sent none.
- `llm.OpenAI` no longer sends a `ToolCalls` event built from a stream that was cut off by its context: those calls were not whole.

## v0.2.4

- `session.Idle.Generate`, `Idle.GenerateTimeout`, `IdleInput` and `DefaultIdleGenerateTimeout` (3 s): an idle line written when it falls due instead of the next fixed line. `IdleInput` carries the conversation so far (system prompt and the history as heard), how many idle lines this silence has had and which, and how long the silence is. The line counts toward `Max`, can be cut into, is reported as `EntryIdle` and stays out of the history, as fixed idle lines do. It is spoken through `Voice`, not the line cache. If the caller starts speaking while it is being written, its context is cancelled and the answer dropped, and their words are a turn as usual; a `Say`, `Hold`, `Release` or the call ending drop it too. An error, an empty answer or a timeout says the next of `Lines` instead, or nothing when there are none. `Idle.Max` now needs `Lines` or `Generate`.
- `session.IdleFromModel(model, instruction)`: an `Idle.Generate` that sends the model the conversation and the instruction as a user message, with no tools, and says the trimmed answer.
- `session.LineGone(ctx)`: a channel, readable from a tool's context (and from `EndOfTurnCheck`'s and `Idle.Generate`'s), that closes the moment the line's `Done` fires, the caller's audio ends or the session hangs up. The tool's own context is still not cancelled, and `CallEnded` still comes after every tool has returned. It stays open after `Release`.
- `session.ReplyHeard`: a new `Event`, sent right after the last sentence's `BotEntry` when the caller heard every sentence of a turn's reply in full, with the reply's text, its sentence count and `First` for a greeting the model wrote. A cut or cancelled reply gets none. Observers that log unknown events will see it.

## v0.2.3

- `session.TurnCheck.AskedAt`: the session clock's time when `Pause` was measured, before the utterance was transcribed. A check that holds the turn until a longer pause can count from it (`Pause + clock.Since(AskedAt)`) instead of from when its own answer is ready, so transcription time no longer lengthens the wait.

## v0.2.2

- `stt.Transcript.LanguageDetected`, `session.CallerTurn.LanguageDetected` and `turn.Result.LanguageDetected`: true only when the request named no language and the server returned one, so callers can tell a detected `Language` from one that echoes `Config.Language` or `Input.Lang`. `stt.OpenAI` sets it.
- `SayOptions.SynthTimeout` and `DefaultSaySynthTimeout` (8 s): a `Say` line whose voice gives no audio for that long, before a sentence's first audio or between its pieces, is given up and `Say` returns the new `ErrSayStalled`. The voices in `tts` bound only the wait for an answer to start (`tts.Zonos3.HeaderTimeout`); a stream that stopped mid-line had no bound. Negative waits as long as the voice takes, as before.
- `ErrSayTimeout` (the line didn't report the marks within `SayOptions.Timeout`) and `ErrSayCut` (the audio failed or stalled, or the call ended or was released while the line played) tell the two `Say` failures apart. Both wrap `ErrNotHeard`, and `ErrSayStalled` wraps `ErrSayCut`, so `errors.Is(err, ErrNotHeard)` still holds.
- `Call.Hold` no longer cuts a `Say` line that is playing. When it clears model audio, the `Say` sentences the clear cut are said again from the first one the caller hadn't heard in full, and that `Say` returns once they are heard.
- `ErrHoldNotApplied` and `ErrResumeNotApplied`: `Hold` and `Resume` return one, wrapped with `ctx.Err()`, when ctx ends before the session takes the request, and the call's hold state is then unchanged. A ctx that has already ended is always refused. Once the session has taken the request, `Hold` and `Resume` wait for it to be applied whatever ctx does.

## v0.2.1

- `tools.Batch.OnResult` and `tools.Batch.Report`: a `BatchCaller` can hand over each call's answer as it arrives, and the turn counts that call as answered then (its Delayed lines stop and its Complete line is said) while the round still goes out as one request. A `BatchCaller` that never calls it works as before.
- `session.CallerTurn` and `turn.Result` carry the transcript's `Language`, `Confidence` and `NoSpeechProb`; `turn.Deps.OnTranscribed` gets the whole `stt.Transcript` (`OnTranscript` still gets the text).
- `Call.Hold` and `Call.Resume` (and `Session.Hold`, `Session.Resume`): cancel the turn in progress, clear model audio not yet heard, and start no turn or idle, resume, filler, tool or wait line until `Resume` or `Release`, while `Say` keeps working. Caller words during a hold are reported and answered after `Resume`.
- `Call.SayWith`, `Session.SayWith`, `SayOptions` and `DefaultSayMargin`: `Say` now stops waiting for marks the line never reports, by default once the audio queued on the line has had time to play plus 3 s, and returns `ErrNotHeard`; `SayOptions.Timeout` sets the wait (negative waits forever, as before) and `SayOptions.HeardOnTimeout` counts the late sentences as heard for the history.
- The caller can't barge into a `Say` line until its last mark is reported (or its wait times out), not only while its audio is being sent.

## v0.2.0

### turn, tools and fillers

- `turn.ToolLines.Complete`: a line said when the tool answers without an error, once per round.
- `turn.ToolLines.Filler`: a filler for one tool; `Input.Filler` stays the default for tools without their own.
- `tools.BatchCaller`, `tools.Batch`, `tools.Result`, `tools.BatchFunc` and `tools.ErrNoResult`: a `Tools` that implements `CallBatch` gets every call of a round in one request, with the conversation so far. Each call keeps its own timeout. Plain `tools.Tools` works as before.
- `turn.Deps.LastCallerSpeech`: wait fillers stop for the rest of a tool wait once the caller has spoken at any point during it, not only when speech is under way as a filler falls due.
- `fillers.Config.KeepAlive` and `fillers.Tool.KeepAlive` (`keep_alive` in YAML and JSON, `Settings.KeepAlive`): past `Max`, the next phrase is said whenever agent audio has been quiet that long, until the tool answers, fails or times out. Zero stops at `Max` as before.
- The wait-filler guard skips a filler whose audio would still be playing (plus 500 ms) when one of the tool's Delayed lines falls due, so Delayed lines are heard on time. It uses `turn.Deps.LineDuration` (a session passes `LineCache.Duration`) or `turn.EstimateSpeech`.
- `fillers.Picker.Peek` shows the phrase `Next` will return without taking it.
- `turn.Input.Opening`: a turn with no caller words, where the model speaks first; `Input.Text` is then an optional user message for that request only.
- `turn.Deps.Ignore` and `Result.Ignored`: turn down the caller's words before the model is called.
- `turn.Deps.OtherAudio`: audio the turn didn't send (a `Say` line); wait fillers wait for it.

### stt, llm, tts and vad

- `stt.Transcript.Language` holds the language the server reports; set `OpenAI.VerboseJSON` to ask for `response_format=verbose_json`, which carries it (servers that ignore it still work).
- `stt.Transcript.Confidence` and `stt.Transcript.NoSpeechProb` (`*float64`, nil when unknown) come from verbose_json segment scores, weighted by segment length.
- `llm.Request.Extra` merges extra top-level fields (such as a cache salt) into the request body without ever overriding a field the client sets.
- `tts.Zonos3.APIKey` sends a bearer token on every request, retries included, like `Kokoro.APIKey`.
- `vad.SmartTurnPool` (`NewSmartTurnPool(modelPath, size)`) is a Smart Turn detector that is safe for concurrent calls: each call gets its own session, and calls wait when all are busy (`ProbContext`, `Size`, `Close`, `ErrPoolClosed`).
- `vad.LoudnessGate` (`NewLoudnessGate(d, minLevel)`) wraps any Detector and scores frames under a minimum RMS level as 0; zero keeps the old behaviour.

### session

- `BargeIn.InterruptPhrases`: words that always interrupt the agent, whatever `MinWords`, `AckPhrases` and the echo check say.
- `BargeIn.Backoff`: how long after a barge-in clears the line the agent waits before its audio starts again. `BotEntry.At` reports when the audio really went out.
- `Config.FirstMessageFromModel` and `Config.FirstMessagePrompt`: the model writes the greeting at connect; its sentences are `EntryFirst` and join the history.
- `Idle.KeepCount`: keep the idle-line count when the caller speaks. The default still resets it.
- `BargeIn.MinWords == 0` now means voice alone interrupts after `MinVoice`, with no transcript. `DefaultMinWords` (1) gives v0.1's default. Not additive: see MIGRATING.md.
- `Session.Start` returns a `*Call` with `Wait`, `Done`, `Say` and `Release`; `Run` is `Start` then `Wait`. `Session.Say` and `Session.Release` act on the session's only running call (`ErrNoCall`, `ErrManyCalls`).
- `Call.Release` / `Session.Release`: end the model's part of the call without hanging up; `Run` returns the new `EndReleased` with the line still up.
- `Call.Say` / `Session.Say`: say a line through the session's voice, marks and line cache, report it as a `BotEntry` of the new kind `EntrySay`, add what was heard to the history, and return once the caller has heard it (`ErrNotHeard`, `ErrCallEnded`, or ctx's error otherwise).
- `Config.EndOfTurnCheck` and `Config.EndOfTurnCheckPause` (with `TurnCheck`, `TurnDecision`, `TurnWait`, `TurnEndNow`, `TurnKeepListening`, `DefaultEndOfTurnCheckPause`): a hook asked at a short pause (250 ms by default, settable to 200 ms or less) with the caller's words so far, the agent's last heard line and the audio, which can end the turn before the silence rule, leave it to the silence rule, or keep listening past it. If the silence rule fires while the check for that pause is still out, the turn waits for its answer, up to `EndOfTurnWait` from the end of speech: end-now, wait or a failed transcript end the turn at once, keep-listening runs to the cap or new speech, and no answer ends it at the cap. `EndOfTurn` is unchanged.
- `Config.IgnoreTexts` and `Config.MinConfidence`: caller words said into quiet that match a listed text (ignoring case and punctuation), or whose `stt.Transcript.Confidence` is below the minimum, get no reply and are reported as `CallerTurn` with `Ignored` set.
- `BargeIn.ResumeAfter` and `BargeIn.ResumeLine` (with `DefaultResumeAfter`, 1.5 s, and the new kind `EntryResume`): when a barge-in transcribes to nothing (or only to `IgnoreTexts`) and no caller turn follows, the agent repeats the cut sentence, or says `ResumeLine`, after the window. On by default; a negative `ResumeAfter` turns it off.
- The voice activity detector is reset (`vad.Detector.Reset`) after each caller turn, so its state doesn't carry from one turn to the next.
- `BargeIn.EchoThreshold` (with `DefaultEchoThreshold`, 0.6): an interruption is ignored when more than that share of its words appear in the sentence the agent is saying or just said. Zero, the default, turns the check off.
- `LineCache.Duration` reports a cached line's length.
- `Config.FixedLines` now also lists `ToolLines` `Complete` and `Filler` lines and `BargeIn.ResumeLine`.
