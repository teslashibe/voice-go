package turn

import (
	"context"
	"strconv"
	"sync"
	"time"

	"github.com/teslashibe/voice-go/tts"
)

type item struct {
	context     context.Context
	canStart    func() bool
	onDelivered func()
	onDone      func()
	ready       time.Duration
	text        string
	kind        Kind
	msg         int // assistant message index, -1 for fixed lines
	round       int // model round, -1 for fixed lines
	tool        string
}

// speaker voices queued sentences in order on one goroutine and sends them
// down the line, one mark per sentence.
type speaker struct {
	r     *run
	lang  string
	queue chan item
	done  chan struct{}

	mu         sync.Mutex
	cond       *sync.Cond
	pending    int       // queued or being spoken
	audioEnd   time.Time // when the audio sent so far should finish playing
	firstAudio time.Time
	samples    int64
	reply      map[int]int64 // reply samples by round
	sentences  []Sentence
	rounds     []int
	voiceErr   error
	marks      int
	sequence   int
}

func newSpeaker(r *run, lang string) *speaker {
	s := &speaker{r: r, lang: lang, queue: make(chan item, 64), done: make(chan struct{}), reply: map[int]int64{}}
	s.cond = sync.NewCond(&s.mu)
	go s.loop()
	return s
}

func (s *speaker) enqueue(it item) {
	s.mu.Lock()
	if s.r.d.OnSentenceTiming != nil {
		it.ready = s.r.since()
	}
	s.pending++
	s.mu.Unlock()
	s.queue <- it
}

// wait blocks until everything queued has been spoken or dropped.
func (s *speaker) wait() {
	s.mu.Lock()
	for s.pending > 0 {
		s.cond.Wait()
	}
	s.mu.Unlock()
}

func (s *speaker) close() {
	close(s.queue)
	<-s.done
}

func (s *speaker) replyAudio(round int) int64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.reply[round]
}

// busyFor says how long until the agent's audio is expected to finish. It
// is a short recheck interval while speech is still being made.
func (s *speaker) busyFor(now time.Time) time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pending > 0 {
		return 250 * time.Millisecond
	}
	if s.audioEnd.After(now) {
		return s.audioEnd.Sub(now)
	}
	return 0
}

// quietFor says how long the turn's agent audio has been over, or zero
// while it plays or is still being made.
func (s *speaker) quietFor(now time.Time) time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pending > 0 || s.audioEnd.After(now) {
		return 0
	}
	if s.audioEnd.IsZero() {
		return now.Sub(s.r.start)
	}
	return now.Sub(s.audioEnd)
}

func (s *speaker) loop() {
	defer close(s.done)
	for it := range s.queue {
		s.speak(it)
		s.mu.Lock()
		s.pending--
		s.cond.Broadcast()
		s.mu.Unlock()
	}
}

func samplesDur(n int64) time.Duration { return time.Duration(n) * time.Second / tts.SampleRate }

func (s *speaker) speak(it item) {
	if it.onDone != nil {
		defer it.onDone()
	}
	ctx := s.r.ctx
	if it.context != nil {
		ctx = it.context
	}
	if ctx.Err() != nil {
		return
	}
	d := s.r.d
	voice := d.Voice
	if it.kind != KindReply && d.Lines != nil {
		voice = d.Lines
	}
	sen := Sentence{Text: it.text, Kind: it.kind, Tool: it.tool, Message: it.msg}
	sctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var timing SentenceTiming
	if d.OnSentenceTiming != nil {
		s.sequence++
		timing = SentenceTiming{TurnID: s.r.in.ID, Sequence: s.sequence, Ready: it.ready, SynthesisStart: s.r.since()}
		defer func() { d.OnSentenceTiming(timing) }()
	}
	var n int64
	ch, err := voice.Speak(sctx, it.text, s.lang)
	if err != nil {
		s.fail(err)
	} else {
		ok := true
		for c := range ch {
			if !ok {
				continue // let the stream end
			}
			if c.Err != nil {
				s.fail(c.Err)
				ok = false
				cancel()
				continue
			}
			if len(c.PCM) == 0 {
				continue
			}
			if ctx.Err() != nil {
				ok = false
				cancel()
				continue
			}
			if n == 0 && it.canStart != nil && !it.canStart() {
				ok = false
				cancel()
				continue
			}
			now := s.r.clock.Now()
			if n == 0 {
				sen.Sent = now
				if d.OnSentenceTiming != nil {
					timing.FirstAudio = now.Sub(s.r.start)
					timing.HasAudio = true
				}
			}
			if d.Play != nil {
				if err := d.Play(ctx, c.PCM, ""); err != nil {
					ok = false
					cancel()
					continue
				}
			}
			if n == 0 && it.onDelivered != nil && d.Play != nil {
				it.onDelivered()
			}
			if n == 0 && d.OnSentenceTiming != nil && d.Play != nil {
				timing.FirstPlay = s.r.since()
				timing.Played = true
			}
			n += int64(len(c.PCM))
			s.mu.Lock()
			if s.firstAudio.IsZero() {
				s.firstAudio = now
			}
			if s.audioEnd.Before(now) {
				s.audioEnd = now
			}
			s.audioEnd = s.audioEnd.Add(samplesDur(int64(len(c.PCM))))
			s.mu.Unlock()
		}
		sen.Audio = samplesDur(n)
		if n > 0 && ok && ctx.Err() == nil {
			s.mu.Lock()
			s.marks++
			sen.Mark = s.r.in.ID + "." + strconv.Itoa(s.marks)
			if s.r.in.ID == "" {
				sen.Mark = strconv.Itoa(s.marks)
			}
			s.mu.Unlock()
			if d.OnSentence != nil {
				d.OnSentence(sen)
			}
			if d.Play != nil {
				if err := d.Play(ctx, nil, sen.Mark); err != nil {
					sen.Mark = ""
				}
			}
		}
	}
	s.mu.Lock()
	s.samples += n
	if it.kind == KindReply && n > 0 {
		s.reply[it.round] += n
	}
	s.sentences = append(s.sentences, sen)
	s.rounds = append(s.rounds, it.round)
	s.mu.Unlock()
}

func (s *speaker) fail(err error) {
	s.mu.Lock()
	if s.voiceErr == nil {
		s.voiceErr = err
	}
	s.mu.Unlock()
}
