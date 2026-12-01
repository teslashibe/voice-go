// Package plivo connects a phone call on Plivo to a voice-go session.
//
// Plivo Audio Streams open one WebSocket per call when your answer XML
// returns a <Stream> element. A bidirectional stream carries the caller's
// audio (the inbound track) to you and plays the audio you send back. This
// package gives you four pieces:
//
//   - Line, a session.Line over that WebSocket. It decodes the caller's
//     μ-law audio to 16-bit PCM, sends the agent's audio back in paced
//     pieces, reports checkpoints as they finish playing, and clears queued
//     audio when the caller interrupts.
//   - XML types (Response, Stream, Dial, Hangup, Wait, Redirect, Speak) for
//     answer and call-control documents, built with encoding/xml so every
//     value is escaped.
//   - ValidateV3 and ValidateRequest, which check the X-Plivo-Signature-V3
//     headers Plivo puts on requests to your URLs.
//   - Client, a small REST client for transferring a call, hanging it up and
//     stopping its streams.
//
// # Supported audio
//
// This version supports one stream format, μ-law at 8 kHz. Ask for it in
// the answer XML:
//
//	<Stream bidirectional="true" keepCallAlive="true"
//	        contentType="audio/x-mulaw;rate=8000">wss://example.com/stream</Stream>
//
// Line.Start refuses any other format with ErrUnsupportedFormat.
//
// # The WebSocket
//
// The package doesn't import a WebSocket library. Line takes anything with
// ReadMessage, WriteMessage and Close in the gorilla style, which covers
// github.com/fasthttp/websocket (what Fiber v3's contrib/v3/websocket hands
// you) and gorilla-compatible connections. With Fiber v3:
//
//	app.Get("/stream", websocket.New(func(c *websocket.Conn) {
//		ctx := context.Background()
//		line := plivo.NewLine(c, plivo.LineOptions{
//			// Hang up through the REST API once the call UUID is known.
//			Hangup: func(ctx context.Context) error { return client.Hangup(ctx, callUUID) },
//		})
//		info, err := line.Start(ctx)
//		if err != nil || !info.HeaderEquals("token", expectedToken(info.CallID)) {
//			line.Hangup(ctx)
//			return
//		}
//		runSession(ctx, line) // drive the line until line.Done() closes
//	}))
//
// # Authenticating the stream
//
// Plivo's signature-validation page covers HTTP callbacks and says nothing
// about the WebSocket handshake. Plivo's Python SDK does accept ws:// and
// wss:// URLs in its V3 validator, so the upgrade request may carry the
// signature headers; if it does, check them with ValidateRequest. Either
// way, authenticate every stream with a per-call token: put it in the
// Stream's extraHeaders when you build the answer XML, and check it on the
// start event (StartInfo.HeaderEquals) before you send or act on any audio.
//
// # Handing a call to a person
//
// Plivo's guide for moving a streaming call to a human is: transfer the
// call first, then stop the stream. Client.HandOff does both in that order.
//
// # Hang-up safety
//
// Plivo's hang-up endpoint ends every call on the account when the call
// UUID is missing. Every Client method refuses an empty or malformed call
// UUID before it builds a request, so such a request is never sent.
package plivo
