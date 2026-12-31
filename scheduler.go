package main

import (
	"ais/providers"
	"container/heap"
	"context"
	"errors"
	"fmt"
	"log"
	"math/rand"
	"strings"
	"sync"
	"time"
)

const defaultWakeInterval = 5 * time.Second

// StreamEvent is a single SSE event emitted for an is_stream job.
type StreamEvent struct {
	Event string // "meta" | "delta" | "done" | "error"
	Data  map[string]interface{}
}

// --- Job Definition ---

// Job represents a single queued AI prompt request.
type Job struct {
	ID           string
	Prompt       interface{}
	MaxToken     *int
	MinToken     *int
	Priority     int // 1 = highest, 3 = lowest
	TaskType     string
	ResponseType string
	Reasoning    *bool
	IsStream     bool
	Ctx          context.Context  // client request context for streaming jobs
	Events       chan StreamEvent // closed when streaming job reaches a terminal state
	Trials       int
	ArrivalTime  time.Time
	TriedProvs   map[string]bool // providers attempted for this job
	Errors       []string
}

// --- Priority Queue Implementation ---

// priorityQueue implements heap.Interface for Job pointers.
// Jobs are sorted by Priority (ascending: 1 first), then ArrivalTime (FIFO for ties).
type priorityQueue []*Job

func (pq priorityQueue) Len() int { return len(pq) }

func (pq priorityQueue) Less(i, j int) bool {
	if pq[i].Priority != pq[j].Priority {
		return pq[i].Priority < pq[j].Priority // lower number = higher priority
	}
	return pq[i].ArrivalTime.Before(pq[j].ArrivalTime) // FIFO for same priority
}

func (pq priorityQueue) Swap(i, j int) { pq[i], pq[j] = pq[j], pq[i] }

func (pq *priorityQueue) Push(x interface{}) {
	*pq = append(*pq, x.(*Job))
}

func (pq *priorityQueue) Pop() interface{} {
	old := *pq
	n := len(old)
	item := old[n-1]
	*pq = old[:n-1]
	return item
}

// --- Scheduler ---

// Scheduler manages the priority queue and dispatches jobs to available providers.
type Scheduler struct {
	mu        sync.Mutex
	pq        priorityQueue
	signal    chan struct{} // receives a signal when a job is added, a slot frees up, or providers swap
	providers map[string]providers.Provider
	maxTrials int
	wakeEvery time.Duration
}

// NewScheduler initializes and returns a ready scheduler.
func NewScheduler(provs map[string]providers.Provider, maxTrials int) *Scheduler {
	if maxTrials <= 0 {
		maxTrials = defaultMaxTrials
	}
	copied := make(map[string]providers.Provider, len(provs))
	for name, p := range provs {
		copied[name] = p
	}
	s := &Scheduler{
		pq:        make(priorityQueue, 0),
		signal:    make(chan struct{}, 64),
		providers: copied,
		maxTrials: maxTrials,
		wakeEvery: defaultWakeInterval,
	}
	heap.Init(&s.pq)
	return s
}

// SwapProviders atomically replaces the active provider map and maxTrials without dropping
// queued or in-flight jobs. In-flight goroutines keep their existing provider reference.
func (s *Scheduler) SwapProviders(provs map[string]providers.Provider, maxTrials int) {
	copied := make(map[string]providers.Provider, len(provs))
	for name, p := range provs {
		copied[name] = p
	}

	s.mu.Lock()
	s.providers = copied
	if maxTrials > 0 {
		s.maxTrials = maxTrials
	}
	s.mu.Unlock()

	s.notify()
}

// Enqueue adds a job to the priority queue and wakes up the dispatch loop.
func (s *Scheduler) Enqueue(job *Job) {
	s.mu.Lock()
	if job.TriedProvs == nil {
		job.TriedProvs = make(map[string]bool)
	}
	heap.Push(&s.pq, job)
	s.mu.Unlock()

	s.notify()
}

func (s *Scheduler) notify() {
	select {
	case s.signal <- struct{}{}:
	default:
	}
}

// QueueSize returns the number of jobs currently waiting in the queue.
func (s *Scheduler) QueueSize() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.pq.Len()
}

// HasAnyCapableProvider reports whether any active weighted provider supports (taskType, reasoning).
func (s *Scheduler) HasAnyCapableProvider(taskType string, reasoning *bool) bool {
	snap := s.snapshotProviders()
	for _, p := range snap {
		if p.Weight() > 0 && p.Supports(taskType, reasoning) {
			return true
		}
	}
	return false
}

// ProviderSnapshots returns status snapshots for all active providers thread-safely.
func (s *Scheduler) ProviderSnapshots() map[string]interface{} {
	snap := s.snapshotProviders()
	out := make(map[string]interface{}, len(snap))
	for name, p := range snap {
		out[name] = p.GetStatus()
	}
	return out
}

func (s *Scheduler) snapshotProviders() map[string]providers.Provider {
	s.mu.Lock()
	defer s.mu.Unlock()
	snap := make(map[string]providers.Provider, len(s.providers))
	for name, p := range s.providers {
		snap[name] = p
	}
	return snap
}

func (s *Scheduler) getMaxTrials() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.maxTrials
}

// Run starts the scheduler loop and blocks until the process exits.
func (s *Scheduler) Run(db *JobDB) {
	s.RunWithContext(context.Background(), db)
}

// RunWithContext starts the scheduler loop and exits when ctx is cancelled.
// A periodic wake-up ensures jobs waiting on provider cooldown expiration are retried.
func (s *Scheduler) RunWithContext(ctx context.Context, db *JobDB) {
	wakeEvery := s.wakeEvery
	if wakeEvery <= 0 {
		wakeEvery = defaultWakeInterval
	}
	ticker := time.NewTicker(wakeEvery)
	defer ticker.Stop()

	for {
		s.dispatchAvailable(db)

		select {
		case <-ctx.Done():
			return
		case <-s.signal:
		case <-ticker.C:
		}
	}
}

func (s *Scheduler) dispatchAvailable(db *JobDB) {
	var deferred []*Job

	for {
		s.mu.Lock()
		if s.pq.Len() == 0 {
			for _, j := range deferred {
				heap.Push(&s.pq, j)
			}
			s.mu.Unlock()
			return
		}
		job := heap.Pop(&s.pq).(*Job)
		s.mu.Unlock()

		// Skip jobs that already finished (e.g. double-signal edge case) or disconnected stream clients.
		if job.IsStream {
			if job.Ctx != nil && job.Ctx.Err() != nil {
				close(job.Events)
				continue
			}
		} else if db.IsTerminal(job.ID) {
			continue
		}

		// Fail fast if no active weighted provider can ever serve this job.
		if !s.HasAnyCapableProvider(job.TaskType, job.Reasoning) {
			detail := fmt.Sprintf("no active provider supports task_type=%q (reasoning=%s)", job.TaskType, formatReasoning(job.Reasoning))
			if job.IsStream {
				sendStreamEvent(job.Ctx, job.Events, StreamEvent{
					Event: "error",
					Data: map[string]interface{}{
						"error":  detail,
						"job_id": job.ID,
					},
				})
				close(job.Events)
			} else {
				db.SetFailedDetail(job.ID, detail)
			}
			log.Printf("[scheduler] job %s failed immediately: %s", job.ID, detail)
			continue
		}

		provName, prov := s.acquireProvider(job)
		if prov == nil {
			// All capable providers are busy or cooling down right now — keep scanning so other jobs aren't blocked.
			deferred = append(deferred, job)
			continue
		}

		if job.TriedProvs == nil {
			job.TriedProvs = make(map[string]bool)
		}
		job.TriedProvs[provName] = true
		job.Trials++

		trialNum := job.Trials
		triedSnapshot := mapKeys(job.TriedProvs)

		if job.IsStream {
			go s.runStreamJob(job, prov, provName, trialNum, triedSnapshot)
			continue
		}

		go func(job *Job, prov providers.Provider, provName string, trialNum int, triedSnapshot []string) {
			defer func() {
				prov.ReleaseSlot()
				s.notify()
			}()

			log.Printf("[scheduler] dispatching job %s (trial %d) → %s", job.ID, trialNum, provName)

			timeout := prov.Timeout()
			if timeout <= 0 {
				timeout = defaultTimeoutSeconds * time.Second
			}
			execCtx, cancel := context.WithTimeout(context.Background(), timeout)
			defer cancel()

			result, err := prov.Execute(execCtx, job.Prompt, job.MaxToken, job.MinToken, job.TaskType, job.ResponseType, job.Reasoning)
			if err != nil {
				log.Printf("[scheduler] job %s failed on %s: %v", job.ID, provName, err)
				job.Errors = append(job.Errors, provName+": "+err.Error())

				if trialNum < s.getMaxTrials() {
					s.Enqueue(job)
				} else {
					db.SetFailed(job.ID, job.Errors)
				}
				return
			}

			if result == nil {
				result = map[string]interface{}{}
			}
			result["job_id"] = job.ID
			result["trials"] = trialNum
			result["priority"] = job.Priority
			result["tried_providers"] = triedSnapshot

			db.SetCompleted(job.ID, result)
			log.Printf("[scheduler] job %s completed via %s (trial %d)", job.ID, provName, trialNum)
		}(job, prov, provName, trialNum, triedSnapshot)
	}
}

func (s *Scheduler) runStreamJob(job *Job, prov providers.Provider, provName string, trialNum int, triedSnapshot []string) {
	defer func() {
		prov.ReleaseSlot()
		s.notify()
	}()

	reqCtx := job.Ctx
	if reqCtx == nil {
		reqCtx = context.Background()
	}

	log.Printf("[scheduler] streaming job %s (trial %d) → %s", job.ID, trialNum, provName)

	onStart := func(meta providers.StreamMeta) error {
		if !sendStreamEvent(reqCtx, job.Events, StreamEvent{
			Event: "meta",
			Data: map[string]interface{}{
				"job_id":   job.ID,
				"provider": meta.Provider,
				"model":    meta.Model,
				"trial":    trialNum,
			},
		}) {
			return reqCtx.Err()
		}
		return nil
	}

	onDelta := func(text string) error {
		if !sendStreamEvent(reqCtx, job.Events, StreamEvent{
			Event: "delta",
			Data: map[string]interface{}{
				"content": text,
			},
		}) {
			return reqCtx.Err()
		}
		return nil
	}

	result, err := prov.ExecuteStream(reqCtx, job.Prompt, job.MaxToken, job.MinToken, job.TaskType, job.ResponseType, job.Reasoning, onStart, onDelta)
	if err != nil {
		if reqCtx.Err() != nil {
			close(job.Events)
			log.Printf("[scheduler] stream job %s aborted (client disconnected) on %s", job.ID, provName)
			return
		}

		if errors.Is(err, providers.ErrStreamInterrupted) {
			log.Printf("[scheduler] stream job %s interrupted on %s: %v", job.ID, provName, err)
			sendStreamEvent(reqCtx, job.Events, StreamEvent{
				Event: "error",
				Data: map[string]interface{}{
					"error":    err.Error(),
					"job_id":   job.ID,
					"provider": provName,
					"partial":  true,
				},
			})
			close(job.Events)
			return
		}

		log.Printf("[scheduler] stream job %s failed before output on %s: %v", job.ID, provName, err)
		job.Errors = append(job.Errors, provName+": "+err.Error())

		if trialNum < s.getMaxTrials() {
			s.Enqueue(job)
			return
		}

		sendStreamEvent(reqCtx, job.Events, StreamEvent{
			Event: "error",
			Data: map[string]interface{}{
				"error":  fmt.Sprintf("failed after max trials: %s", strings.Join(job.Errors, "; ")),
				"job_id": job.ID,
			},
		})
		close(job.Events)
		return
	}

	if result == nil {
		result = map[string]interface{}{}
	}
	result["job_id"] = job.ID
	result["trials"] = trialNum
	result["priority"] = job.Priority
	result["tried_providers"] = triedSnapshot

	sendStreamEvent(reqCtx, job.Events, StreamEvent{
		Event: "done",
		Data:  result,
	})
	close(job.Events)
	log.Printf("[scheduler] stream job %s completed via %s (trial %d)", job.ID, provName, trialNum)
}

func sendStreamEvent(ctx context.Context, ch chan StreamEvent, ev StreamEvent) bool {
	if ctx == nil {
		ch <- ev
		return true
	}
	select {
	case ch <- ev:
		return true
	case <-ctx.Done():
		return false
	}
}

type providerCandidate struct {
	name   string
	prov   providers.Provider
	weight float64
}

// pickProvider selects an available weighted provider name supporting the job without acquiring a slot.
// Prefers untried providers; strictly ignores any provider with Weight() <= 0.
func (s *Scheduler) pickProvider(job *Job) string {
	untried, tried := s.capableCandidates(job)
	if len(untried) > 0 {
		if idx := weightedChoice(untried); idx >= 0 {
			return untried[idx].name
		}
	}
	if len(tried) > 0 {
		if idx := weightedChoice(tried); idx >= 0 {
			return tried[idx].name
		}
	}
	return ""
}

// acquireProvider selects and atomically reserves a slot on an available weighted provider.
// If AcquireSlot returns false due to a race, it removes that candidate and tries the next one.
func (s *Scheduler) acquireProvider(job *Job) (string, providers.Provider) {
	untried, tried := s.capableCandidates(job)

	if name, prov := acquireFromList(untried); prov != nil {
		return name, prov
	}
	return acquireFromList(tried)
}

func (s *Scheduler) capableCandidates(job *Job) (untried, tried []providerCandidate) {
	snap := s.snapshotProviders()
	for name, p := range snap {
		w := p.Weight()
		if w <= 0 || !p.HasSpace() || !p.Supports(job.TaskType, job.Reasoning) {
			continue
		}
		cand := providerCandidate{name: name, prov: p, weight: w}
		if !job.TriedProvs[name] {
			untried = append(untried, cand)
		} else {
			tried = append(tried, cand)
		}
	}
	return untried, tried
}

func acquireFromList(candidates []providerCandidate) (string, providers.Provider) {
	for len(candidates) > 0 {
		idx := weightedChoice(candidates)
		if idx < 0 {
			return "", nil
		}
		cand := candidates[idx]
		if cand.prov.AcquireSlot() {
			return cand.name, cand.prov
		}
		candidates[idx] = candidates[len(candidates)-1]
		candidates = candidates[:len(candidates)-1]
	}
	return "", nil
}

// weightedChoice returns the index of a chosen candidate using positive weights only.
// Returns -1 if no candidate has Weight > 0.
func weightedChoice(candidates []providerCandidate) int {
	total := 0.0
	lastPositive := -1
	for i, c := range candidates {
		if c.weight <= 0 {
			continue
		}
		total += c.weight
		lastPositive = i
	}
	if total <= 0 || lastPositive < 0 {
		return -1
	}

	r := rand.Float64() * total
	cumulative := 0.0
	for i, c := range candidates {
		if c.weight <= 0 {
			continue
		}
		cumulative += c.weight
		if r <= cumulative {
			return i
		}
	}
	return lastPositive
}

func formatReasoning(r *bool) string {
	if r == nil {
		return "any"
	}
	if *r {
		return "true"
	}
	return "false"
}

// mapKeys extracts the keys of a bool map into a string slice.
func mapKeys(m map[string]bool) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return keys
}
