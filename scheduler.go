package main

import (
	"ais/providers"
	"container/heap"
	"context"
	"log"
	"math/rand"
	"sync"
	"time"
)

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
	signal    chan struct{} // receives a signal when a new job is added or a slot frees up
	providers map[string]providers.Provider
	weights   map[string]float64 // used for weighted random selection of first-try provider
}

// NewScheduler initializes and returns a ready scheduler.
func NewScheduler(provs map[string]providers.Provider) *Scheduler {
	s := &Scheduler{
		pq:        make(priorityQueue, 0),
		signal:    make(chan struct{}, 64), // buffered so senders never block
		providers: provs,
		// Traffic distribution optimized from live latency benchmarks:
		// Groq (fastest, high concurrency) + DeepSeek (1.5s) take 75% of load.
		// Gemini (fast) + Cohere (reliable) handle 24%. OpenRouter handles 1%.
		weights: map[string]float64{
			"groq":       0.60,
			"deepseek":   0.15,
			"gemini":     0.10,
			"cohere":     0.10,
			"openrouter": 0.05,
		},
	}
	heap.Init(&s.pq)
	return s
}

// Enqueue adds a job to the priority queue and wakes up the dispatch loop.
func (s *Scheduler) Enqueue(job *Job) {
	s.mu.Lock()
	heap.Push(&s.pq, job)
	s.mu.Unlock()

	// Signal the dispatch loop that there is work to do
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

// Run starts the scheduler loop. It blocks — call it in its own goroutine.
func (s *Scheduler) Run(db *JobDB) {
	const maxTrials = 4

	for range s.signal {
		for {
			s.mu.Lock()
			if s.pq.Len() == 0 {
				s.mu.Unlock()
				break
			}

			job := heap.Pop(&s.pq).(*Job)
			s.mu.Unlock()

			// Skip jobs that already finished (e.g. double-signal edge case)
			if db.IsTerminal(job.ID) {
				continue
			}

			// Pick an available provider for this job
			provName := s.pickProvider(job)
			if provName == "" {
				// No provider has space right now — put the job back and wait
				s.mu.Lock()
				heap.Push(&s.pq, job)
				s.mu.Unlock()
				break
			}

			// Dispatch to the chosen provider in a goroutine
			prov := s.providers[provName]
			prov.AcquireSlot()
			job.TriedProvs[provName] = true
			job.Trials++

			go func(job *Job, prov providers.Provider, provName string) {
				defer func() {
					prov.ReleaseSlot()
					// Wake up the scheduler loop so it can pick up the next job
					select {
					case s.signal <- struct{}{}:
					default:
					}
				}()

				log.Printf("[scheduler] dispatching job %s (trial %d) → %s", job.ID, job.Trials, provName)

				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				defer cancel()

				result, err := prov.Execute(ctx, job.Prompt, job.MaxToken, job.MinToken, job.TaskType, job.ResponseType)
				if err != nil {
					log.Printf("[scheduler] job %s failed on %s: %v", job.ID, provName, err)
					job.Errors = append(job.Errors, provName+": "+err.Error())

					if job.Trials < maxTrials {
						// Requeue — the scheduler will pick a different provider next time
						s.Enqueue(job)
					} else {
						db.SetFailed(job.ID, job.Errors)
					}
					return
				}

				// Attach metadata to the result
				if result == nil {
					result = map[string]interface{}{}
				}
				result["job_id"] = job.ID
				result["trials"] = job.Trials
				result["priority"] = job.Priority
				result["tried_providers"] = mapKeys(job.TriedProvs)

				db.SetCompleted(job.ID, result)
				log.Printf("[scheduler] job %s completed via %s (trial %d)", job.ID, provName, job.Trials)
			}(job, prov, provName)
		}
	}
}

// pickProvider selects the best available provider for the job.
// It first tries untried providers with weighted random selection.
// Falls back to any provider with space if all have been tried.
// Only providers that support the job's task type are considered.
func (s *Scheduler) pickProvider(job *Job) string {
	// Collect untried providers that have available concurrency slots AND support this task type
	var untried []string
	for name, p := range s.providers {
		if !job.TriedProvs[name] && p.HasSpace() && p.SupportsTaskType(job.TaskType) {
			untried = append(untried, name)
		}
	}

	if len(untried) > 0 {
		return weightedChoice(untried, s.weights)
	}

	// All untried providers are at capacity — try any with space, preferring untried ones
	var available []string
	for name, p := range s.providers {
		if p.HasSpace() && p.SupportsTaskType(job.TaskType) {
			available = append(available, name)
		}
	}

	if len(available) == 0 {
		return "" // nothing free right now
	}

	// Prefer untried even in the fallback set
	for _, name := range available {
		if !job.TriedProvs[name] {
			return name
		}
	}

	// All have been tried — just pick any available one
	return available[rand.Intn(len(available))]
}

// weightedChoice picks one name from the list using the provided weight map.
// Providers not in the weight map get a default weight of 1.0.
func weightedChoice(names []string, weights map[string]float64) string {
	total := 0.0
	for _, name := range names {
		w := weights[name]
		if w <= 0 {
			w = 1.0
		}
		total += w
	}

	r := rand.Float64() * total
	cumulative := 0.0
	for _, name := range names {
		w := weights[name]
		if w <= 0 {
			w = 1.0
		}
		cumulative += w
		if r <= cumulative {
			return name
		}
	}

	return names[len(names)-1] // fallback
}

// mapKeys extracts the keys of a bool map into a string slice.
func mapKeys(m map[string]bool) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return keys
}
