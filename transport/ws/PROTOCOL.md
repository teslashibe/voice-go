# Phone app WebSocket protocol

This is the wire contract between a phone app and a voice-go server using `transport/ws`

It covers one conversation over one WebSocket: the audio in both directions, the JSON messages, how reply audio is paced, what `stop` means, and how the connection opens and ends. It is enough to build the phone side without reading the Go code.

How the app authenticates and which URL it opens are up to the server; nothing here depends on them.

## The connection

- One WebSocket per conversation. The app opens it, sends `start`, and the conversation lasts until the socket closes.
- Audio goes in binary messages. Everything else goes in text messages holding one JSON object with a `type` field.
- The server reads everything the app sends; one message from the app may be at most 64 KiB.

## Audio

Both directions use the same format, and nothing is resampled or compressed:

| | |
|---|---|
| Encoding | Signed 16-bit PCM, little-endian |
| Rate | 16,000 Hz |
| Channels | 1 (mono) |
| Container | None. A binary message holds raw samples and nothing else |

### From the app

- Send microphone audio in binary messages as it is captured. 20 ms (640 bytes) per message is a good size, but any length is accepted: the server joins the messages and cuts them into 20 ms frames itself, even when a message ends partway through a sample.
- Send continuously while listening, silence included. The server finds the pauses in speech itself, so a turn ends only after the silence that follows it has arrived.
- The app may also stop sending audio for as long as it likes. The open socket says the app is there; a gap in the audio isn't taken as a lost microphone.
- Audio sent before `start`, or while paused, is thrown away.
- If the server falls behind, it drops the oldest audio first (it keeps the last 10 seconds).

### To the app

- Reply audio arrives in binary messages of up to 100 ms (3,200 bytes). The last piece of a stretch of speech may be shorter.
- Play each piece straight after the one before, in the order received. Keep your own buffer only as deep as you need to avoid underruns.
- The server paces the pieces by your playback. It takes your playback to start when the first piece arrives and to run without a break, and it sends the next piece only once you have at most 300 ms left to play. So at most 400 ms (300 ms plus one piece) is ever queued on the phone. The server may set a different margin; the rule is the same.
- The app sends no acknowledgement of playback. The server keeps its own clock of what has played.

## Messages from the app

Each is a text message with a JSON object

A bare word in place of the object (`pause`) is accepted too, without the quotes, in any case. Fields the server doesn't know are ignored, so an app can add its own (for example, what a `start` is about) and the server can read them.

| `type` | When | What happens |
|---|---|---|
| `start` | First, once | The conversation begins. Audio sent before it is ignored. A second `start` on the same socket is ignored |
| `pause` | The person pauses | The server stops listening: it sends `stop` if reply audio may be playing, then `paused`. Audio sent while paused is thrown away |
| `resume` | The person resumes | Listening again, in the same conversation. The server sends `listening` |
| `done` | The person ends the conversation | The server stops reading audio, may send `sent` or `notice`, then sends `ended` and closes the socket. It sends `ended` within 10 seconds whatever happens |
| `client_timings` | Any time, usually after a turn | The app's own measurements of a turn, for the server's logs. Nothing is sent back |

`pause` and `resume` before `start` are ignored. Anything that isn't valid JSON, has no `type`, or has an unknown `type` is ignored and counted; it never closes the connection.

### `client_timings`

All values are whole milliseconds from 0 to 3,600,000, except `reconnects`

Leave out any value you couldn't measure. A message with a value out of range is ignored.

| Field | Meaning |
|---|---|
| `turn_id` | Optional. The turn's id, if your server gives turns ids |
| `listen_ms` | How long the app listened before the turn ended |
| `wait_ms` | From the end of the person's speech to the first reply audio playing |
| `first_reply_ms` | From the end of the person's speech to the first `speaking` message |
| `network_ms` | The app's estimate of the network round trip |
| `reconnects` | How many times the app reconnected during the turn, 0 to 1,000 |

```json
{"type":"client_timings","turn_id":"t-42","listen_ms":3100,"wait_ms":820,"first_reply_ms":610,"network_ms":95}
```

## Messages from the server

Each is a text message with a JSON object, and fields are always present when listed

| `type` | Fields | Meaning |
|---|---|---|
| `ready` | `name` | The conversation has started. `name` is the assistant's name, `""` when it has none |
| `listening` | | Ready for the person to talk: after the start, after each reply and after a resume. Audio already sent keeps playing |
| `heard` | `text` | The words of the turn the assistant is answering. For logs and tests; an app need not show them |
| `speaking` | `text` | The sentence about to play, to show while it plays. Its audio usually follows. Don't depend on it: play any audio that arrives |
| `stop` | | Drop every piece of reply audio not yet played, at once |
| `paused` | | Listening has stopped, after `pause` |
| `notice` | `text` | A line to show in writing, such as one that couldn't be spoken |
| `sent` | `text` | After `done` and before `ended`: what the conversation sent on, one line per thing |
| `ended` | | The conversation is over. Nothing follows it, and the socket closes |

A server may add message types of its own. Ignore any `type` you don't know.

```json
{"type":"ready","name":""}
{"type":"listening"}
{"type":"heard","text":"What's on today?"}
{"type":"speaking","text":"Two things."}
{"type":"stop"}
{"type":"paused"}
{"type":"notice","text":"Sorry, I couldn't hear that."}
{"type":"sent","text":"Your reply went out."}
{"type":"ended"}
```

## `stop`

`stop` is exactly `{"type":"stop"}`. When it arrives:

1. Drop all reply audio you have queued and haven't played, and stop the piece playing now.
2. Any binary message after `stop` is new reply audio: play it. The server never sends audio from before the `stop` after it, so there is nothing stale to filter.

The server sends `stop` when the person talks over the assistant, when they pause, or whenever it changes its mind about what to say. Because of pacing, at most 400 ms of audio was queued on the phone, so dropping it costs little.

## A conversation

```text
app    {"type":"start"}
server {"type":"ready","name":""}
server {"type":"listening"}
app    binary 640-byte frames ... (the person talks, then stops)
server {"type":"heard","text":"What's on today?"}
server {"type":"speaking","text":"Two things."}
server binary reply audio, 100 ms pieces, paced ...
server {"type":"listening"}
app    binary frames ... (the person talks over the next reply)
server {"type":"stop"}
server {"type":"heard","text":"Just the first one."}
...
app    {"type":"done"}
server {"type":"sent","text":"..."}   (only when something went)
server {"type":"ended"}
server closes the socket (code 1000)
```

- The server starts each reply by itself when the person stops talking. The app sends nothing to ask for one.
- The person can talk over the assistant. Record in a voice-chat mode that removes the phone's own speaker output (echo cancellation), so the server hears the person and not the assistant.

## Keeping the connection open

- The server sends a WebSocket ping every 25 seconds. Answer with a pong; every WebSocket library does this for you.
- The server takes a connection that has sent nothing for 75 seconds, pongs included, as gone and closes it.
- Proxies in front of the server may close idle sockets; the pings keep it from being idle.

## How a conversation ends

| What happened | What the app sees |
|---|---|
| The person ended it (`done`) | Perhaps `sent` or `notice`, then `ended`, then a close frame with code 1000 |
| The server ended it | `ended`, then a close frame with code 1000 |
| The server restarted | A close frame, often code 1001 ("going away"), without `ended` |
| The network dropped | The socket fails, without `ended` |

Without `ended`, the conversation was lost rather than finished: the app can start a new one on a new socket.
