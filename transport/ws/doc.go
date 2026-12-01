// Package ws carries one conversation with a phone app over a WebSocket, as
// a session.Line.
//
// The phone sends its microphone as raw 16 kHz mono 16-bit little-endian PCM
// in binary messages, and small JSON control messages as text. The server
// sends reply audio in the same format and JSON status messages. PROTOCOL.md,
// next to this file, is the wire contract for whoever builds the phone side.
//
// The package has no WebSocket dependency. New takes a Conn, which the
// *websocket.Conn of github.com/fasthttp/websocket (what Fiber v3's
// contrib/v3/websocket hands a handler) and of any gorilla-compatible
// library already satisfies. When the conn also has SetReadDeadline,
// SetPongHandler, SetReadLimit, SetWriteDeadline or WriteControl, the line
// uses them: it pings every 25 s, takes a connection silent for 75 s (pongs
// included) as gone, and sends a close frame when it hangs up. With a conn
// that has none of them, keeping the connection alive is up to the server.
//
// A Fiber v3 handler:
//
//	app.Get("/v1/talk", websocket.New(func(c *websocket.Conn) {
//		line := ws.New(c, ws.Options{})
//		go func() {
//			for ctl := range line.Controls() {
//				switch ctl.Type {
//				case ws.ControlStart:
//					_ = line.SendReady("")
//					_ = line.SendListening()
//				case ws.ControlPause:
//					_ = line.Clear(context.Background())
//					_ = line.SendPaused()
//				case ws.ControlResume:
//					_ = line.SendListening()
//				case ws.ControlDone:
//					_ = line.Hangup(context.Background())
//				}
//			}
//		}()
//		runSession(line) // drives line as a session.Line
//		<-line.Done()
//	}))
//
// The handler must not return before Done closes: Fiber closes the socket
// when it does.
package ws
