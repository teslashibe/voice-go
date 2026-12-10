// Package turn runs one caller turn: transcribe the utterance, ask the model,
// run its tool calls, and speak the answer sentence by sentence.
package turn

import (
	"context"
	"strings"
	"time"

	"github.com/teslashibe/voice-go/llm"
	"github.com/teslashibe/voice-go/stt"
	"github.com/teslashibe/voice-go/tts"
)

type run struct {
	ctx   context.Context
	d     Deps
	in    Input
	clock Clock
	start time.Time
	res   Result
	sp    *speaker

	startSaid  map[string]bool
	gotToken   bool
	spokeFirst bool

	// pre is the first model request, sent before the turn was confirmed
	// (an early turn); lead is how long before.
	pre  *llm.Prefetch
	lead time.Duration
}

func (r *run) since() time.Duration { return r.clock.Now().Sub(r.start) }

// request is the model request for the conversation so far.
func (r *run) request(msgs []llm.Message, retry bool) llm.Request {
	req := llm.Request{Messages: msgs, MaxTokens: r.in.MaxTokens}
	if r.in.Temperature != nil {
		req.Temperature = r.in.Temperature
	}
	if !retry {
		req.Tools = r.in.Tools // the retry after a fallback asks for words only
	}
	return req
}

// Run plays one turn. Cancelling ctx (the caller spoke over the agent, the
// line closed) stops the model and the voice; tool calls already sent run on
// to their own timeout and their results are kept. The partial Result is
// returned with ctx's error.
//
// When ctx carries an Early (WithEarly) the turn is an early one: until it
// is confirmed Run only sends the first model request to Deps.EarlyModel
// and keeps the answer. See Early.
func Run(ctx context.Context, d Deps, in Input) (Result, error) {
	r := &run{ctx: ctx, d: d, in: in, clock: d.Clock, startSaid: map[string]bool{}}
	if r.clock == nil {
		r.clock = SystemClock{}
	}
	r.start = in.EndOfTurn
	if r.start.IsZero() {
		r.start = r.clock.Now()
	}

	msgs := make([]llm.Message, 0, len(in.History)+4)
	msgs = append(msgs, llm.Message{Role: "system", Content: in.System})
	msgs = append(msgs, in.History...)
	var fixed string
	if in.Opening {
		if t := strings.TrimSpace(in.Text); t != "" {
			msgs = append(msgs, llm.Message{Role: "user", Content: t})
		}
		in.Tools = nil
		r.in.Tools = nil
	} else {
		if e := EarlyFrom(ctx); e != nil && !e.Confirmed() {
			// An early turn: the model's provider is asked now, with the
			// words the turn was begun on, and nothing else happens until
			// the end of turn is confirmed.
			asked := r.clock.Now()
			if st, ok := stt.StreamedFrom(ctx); ok && d.EarlyModel != nil && in.Text == "" {
				if text := strings.TrimSpace(st.Text); text != "" {
					draft := append(append([]llm.Message(nil), msgs...), llm.Message{Role: "user", Content: text})
					r.pre = llm.StartPrefetch(ctx, d.EarlyModel, r.request(draft, false))
					defer r.pre.Cancel()
				}
			}
			if err := e.wait(ctx); err != nil {
				r.res.Cancelled = true
				return r.res, err
			}
			if e.utterance != nil {
				in.Utterance, r.in.Utterance = e.utterance, e.utterance
			}
			r.start = r.clock.Now()
			r.lead = r.start.Sub(asked)
		}
		tr := stt.Transcript{Text: in.Text}
		if in.Text == "" {
			var err error
			tr, err = d.STT.Transcribe(ctx, in.Utterance, in.Lang)
			if err != nil {
				return r.res, err
			}
		}
		tr.Text = strings.TrimSpace(tr.Text)
		r.res.Transcript = tr.Text
		r.res.Language, r.res.Confidence, r.res.NoSpeechProb = tr.Language, tr.Confidence, tr.NoSpeechProb
		r.res.LanguageDetected = tr.LanguageDetected
		r.res.Timing.Transcribed = r.since()
		if r.res.Transcript != "" && d.Ignore != nil && d.Ignore(tr) {
			r.res.Ignored = true
		}
		if d.OnTranscribed != nil {
			d.OnTranscribed(tr)
		}
		if d.OnTranscript != nil {
			d.OnTranscript(r.res.Transcript)
		}
		if d.FixedReply != nil && !r.res.Ignored && ctx.Err() == nil {
			fixed = strings.TrimSpace(d.FixedReply(tr))
		}
		if r.res.Ignored || r.res.Transcript == "" && fixed == "" {
			return r.res, ctx.Err()
		}
		if r.res.Transcript != "" {
			user := llm.Message{Role: "user", Content: r.res.Transcript}
			msgs = append(msgs, user)
			r.res.Messages = append(r.res.Messages, user)
		}
	}

	voiceLang := in.VoiceLang
	if voiceLang == "" {
		voiceLang = in.Lang
	}
	if fixed != "" && d.Lines != nil {
		r.d.Voice = d.Lines
	}
	r.sp = newSpeaker(r, voiceLang)
	if fixed != "" {
		idx := len(r.res.Messages)
		r.res.Messages = append(r.res.Messages, llm.Message{Role: "assistant", Content: fixed})
		for _, s := range SplitSentences(fixed) {
			r.say(s, KindReply, idx, -1, "")
		}
		return r.finish(nil, nil)
	}

	maxRounds := in.MaxToolRounds
	if maxRounds <= 0 {
		maxRounds = MaxToolRounds
	}
	var runErr error
	retried := false
	toolsRan := false
	kept := map[int]bool{} // rounds whose assistant message was kept
	fallback := func(cause FallbackCause) {
		r.res.Fallback = cause
		retried = true
		if in.Fallback != "" {
			r.say(in.Fallback, KindFallback, -1, -1, "")
		}
	}
	for round := 0; ; round++ {
		retry := retried
		req := r.request(msgs, retry)
		msgIdx := len(r.res.Messages)
		said, calls, err := r.round(req, msgIdx, round)
		if ctx.Err() != nil {
			if said != "" { // kept so the session can trim it to what was heard
				r.res.Messages = append(r.res.Messages, llm.Message{Role: "assistant", Content: said})
				kept[round] = true
			}
			break
		}
		if err != nil {
			if retry {
				runErr = err
				break
			}
			fallback(FallbackModelError)
			continue
		}
		if retry {
			calls = nil // tools were not offered; a stray call is dropped
		}
		if len(calls) > 0 {
			assistant := llm.Message{Role: "assistant", Content: said, ToolCalls: calls}
			msgs = append(msgs, assistant)
			r.res.Messages = append(r.res.Messages, assistant)
			kept[round] = true
			r.res.ToolCalls = append(r.res.ToolCalls, calls...)
			for _, tm := range r.runTools(calls, msgs) {
				msgs = append(msgs, tm)
				r.res.Messages = append(r.res.Messages, tm)
			}
			toolsRan = true
			r.res.Timing.ToolRounds++
			if ctx.Err() != nil {
				break
			}
			if d.Interjections != nil {
				for _, t := range d.Interjections(ctx) {
					if t = strings.TrimSpace(t); t != "" {
						um := llm.Message{Role: "user", Content: t}
						msgs = append(msgs, um)
						r.res.Messages = append(r.res.Messages, um)
					}
				}
				if ctx.Err() != nil {
					break
				}
			}
			if r.res.Timing.ToolRounds >= maxRounds {
				if retry {
					break
				}
				fallback(FallbackMaxRounds)
			}
			continue
		}
		// The model answered in words (or not at all): did the caller get audio?
		r.sp.wait()
		heard := r.sp.replyAudio(round) > 0
		if heard || retry || ctx.Err() != nil {
			if said != "" {
				assistant := llm.Message{Role: "assistant", Content: said}
				msgs = append(msgs, assistant)
				r.res.Messages = append(r.res.Messages, assistant)
				kept[round] = true
			}
			break
		}
		switch {
		case said != "":
			fallback(FallbackVoiceError)
		case toolsRan:
			fallback(FallbackToolOnly)
		default:
			fallback(FallbackEmpty)
		}
	}
	return r.finish(kept, runErr)
}

func (r *run) finish(kept map[int]bool, runErr error) (Result, error) {
	ctx := r.ctx
	r.sp.close()
	sp := r.sp
	r.res.Sentences = sp.sentences
	for i := range r.res.Sentences {
		if rd := sp.rounds[i]; rd >= 0 && !kept[rd] {
			r.res.Sentences[i].Message = -1
		}
	}
	var reply []string
	for _, m := range r.res.Messages {
		if m.Role == "assistant" && m.Content != "" {
			reply = append(reply, m.Content)
		}
	}
	r.res.Reply = strings.Join(reply, " ")
	if !sp.firstAudio.IsZero() {
		r.res.Timing.FirstAudio = sp.firstAudio.Sub(r.start)
	}
	r.res.Timing.Done = r.since()
	r.res.AudioMs = sp.samples * 1000 / tts.SampleRate
	r.res.VoiceErr = sp.voiceErr
	if runErr != nil {
		return r.res, runErr
	}
	if ctx.Err() != nil {
		r.res.Cancelled = true
		return r.res, ctx.Err()
	}
	return r.res, nil
}

// round streams one model answer, speaking sentences as they complete.
func (r *run) round(req llm.Request, msgIdx, round int) (said string, calls []llm.ToolCall, err error) {
	ctx := r.ctx
	if pre := r.pre; pre != nil {
		// Only the turn's first request can be the one sent early. A
		// Prefetched model under Model's wrappers takes its answer if the
		// request reaches it unchanged; otherwise it is given up.
		r.pre = nil
		ctx = llm.WithPrefetch(ctx, pre)
		defer func() {
			if pre.Taken() {
				r.res.Timing.EarlyLead = r.lead
			} else {
				pre.Cancel()
			}
		}()
	}
	ch, err := r.d.Model.Stream(ctx, req)
	if err != nil {
		return "", nil, err
	}
	sp := splitter{canSplitFirstClause: r.in.CanSplitFirstClause}
	var text strings.Builder
	fillerSaid := false
	for ev := range ch {
		if ev.Err != nil {
			err = ev.Err
			for range ch { // let the stream finish
			}
			break
		}
		// An event a wrapping Model put in (a holding line, say) is acted on
		// below but is not the model's first token.
		if !r.gotToken && !ev.Injected && (ev.Text != "" || len(ev.ToolCalls) > 0 || ev.ToolStart != "") {
			r.gotToken = true
			r.res.Timing.FirstToken = r.since()
		}
		if name := ev.ToolStart; name != "" {
			lines := r.in.ToolLines[name]
			switch {
			case lines.Start != "" && !r.startSaid[name]:
				r.startSaid[name] = true
				if rest := stripThink(sp.flush()); rest != "" { // words before the call go first
					r.say(rest, KindReply, msgIdx, round, "")
				}
				r.say(lines.Start, KindToolLine, -1, -1, name)
			case lines.Start == "" && !fillerSaid && (lines.Filler != "" || r.in.Filler != ""):
				fillerSaid = true
				if rest := stripThink(sp.flush()); rest != "" {
					r.say(rest, KindReply, msgIdx, round, "")
				}
				filler := lines.Filler
				if filler == "" {
					filler = r.in.Filler
				}
				r.say(filler, KindFiller, -1, -1, name)
			}
		}
		if ev.Text != "" {
			text.WriteString(ev.Text)
			for _, s := range sp.push(stripThink(ev.Text)) {
				r.say(s, KindReply, msgIdx, round, "")
			}
		}
		calls = append(calls, ev.ToolCalls...)
	}
	if rest := stripThink(sp.flush()); rest != "" {
		r.say(rest, KindReply, msgIdx, round, "")
	}
	return strings.TrimSpace(stripThink(text.String())), calls, err
}

// say queues speech. Model words arrive already split; fixed lines are split
// here so a line cache holds them sentence by sentence.
func (r *run) say(text string, kind Kind, msgIdx, round int, tool string) {
	if r.ctx.Err() != nil || strings.TrimSpace(text) == "" {
		return
	}
	parts := []string{text}
	if kind != KindReply {
		parts = SplitSentences(text)
	}
	for _, p := range parts {
		if !r.spokeFirst {
			r.spokeFirst = true
			r.res.Timing.FirstSpoken = r.since()
		}
		r.sp.enqueue(item{text: p, kind: kind, msg: msgIdx, round: round, tool: tool})
	}
}
