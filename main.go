package main

import (
	"ais/providers"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// ─── Constants ────────────────────────────────────────────────────────────────

const (
	configFile     = "ai.json"
	listenAddr     = ":8000"
	jobTTL         = 15 * time.Minute // how long completed/failed jobs are kept in memory
	cleanupEvery   = 1 * time.Minute  // how often the cleanup goroutine runs
	slotsPerKeyDefault = 2            // concurrent requests per API key (default)
)

// Groq is fastest so it gets more slots per key than other providers.
var slotsPerKey = map[string]int{
	"groq": 3,
}

// ─── JobDB ────────────────────────────────────────────────────────────────────

// JobRecord is what we store in memory per job.
type JobRecord struct {
	Status    string                 // "pending" | "completed" | "failed"
	Result    map[string]interface{} // set on completion
	Detail    string                 // error detail on failure
	CreatedAt time.Time
}

// JobDB is a thread-safe in-memory store for job results.
type JobDB struct {
	mu   sync.RWMutex
	jobs map[string]*JobRecord
}

func NewJobDB() *JobDB {
	return &JobDB{jobs: make(map[string]*JobRecord)}
}

// CreatePending creates a new job record in pending state and returns its ID.
func (db *JobDB) CreatePending(id string) {
	db.mu.Lock()
	db.jobs[id] = &JobRecord{Status: "pending", CreatedAt: time.Now()}
	db.mu.Unlock()
}

// SetCompleted stores the successful result for a job.
func (db *JobDB) SetCompleted(id string, result map[string]interface{}) {
	db.mu.Lock()
	if rec, ok := db.jobs[id]; ok {
		rec.Status = "completed"
		rec.Result = result
	}
	db.mu.Unlock()
}

// SetFailed marks a job as failed with a combined error message.
func (db *JobDB) SetFailed(id string, errors []string) {
	db.mu.Lock()
	if rec, ok := db.jobs[id]; ok {
		rec.Status = "failed"
		rec.Detail = fmt.Sprintf("failed after max trials: %s", strings.Join(errors, "; "))
	}
	db.mu.Unlock()
}

// Get returns the record for a job id, or nil if not found.
func (db *JobDB) Get(id string) *JobRecord {
	db.mu.RLock()
	defer db.mu.RUnlock()
	return db.jobs[id]
}

// IsTerminal returns true if the job is in a completed or failed state.
func (db *JobDB) IsTerminal(id string) bool {
	db.mu.RLock()
	defer db.mu.RUnlock()
	rec, ok := db.jobs[id]
	return ok && (rec.Status == "completed" || rec.Status == "failed")
}

// Cleanup removes job records older than the TTL to prevent memory leaks.
func (db *JobDB) Cleanup(ttl time.Duration) {
	cutoff := time.Now().Add(-ttl)
	db.mu.Lock()
	for id, rec := range db.jobs {
		if rec.CreatedAt.Before(cutoff) {
			delete(db.jobs, id)
		}
	}
	db.mu.Unlock()
}

// ─── Request & Response Types ─────────────────────────────────────────────────

// PromptRequest is the JSON body for POST /prompt.
type PromptRequest struct {
	Origin       int         `json:"origin"`       // Priority: 1 (highest) to 3 (lowest)
	Prompt       interface{} `json:"prompt"`       // string or array of chat messages
	MaxToken     *int        `json:"maxtoken"`     // optional token guardrail
	MinToken     *int        `json:"mintoken"`     // optional minimum tokens
	TaskType     string      `json:"task_type"`    // "text" or "coding"
	ResponseType string      `json:"response_type"` // "json" or "text"
}

// ─── HTTP Handlers ────────────────────────────────────────────────────────────

// handlePrompt accepts a new job request, queues it, and immediately returns the job ID.
// The client should then poll GET /response/{job_id} to retrieve the result.
func handlePrompt(scheduler *Scheduler, db *JobDB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req PromptRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "invalid request body: " + err.Error(),
			})
			return
		}

		// Validate origin (priority)
		if req.Origin < 1 || req.Origin > 3 {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "origin must be between 1 and 3",
			})
			return
		}

		// Default task_type and response_type if not provided
		if req.TaskType == "" {
			req.TaskType = "text"
		}
		if req.ResponseType == "" {
			req.ResponseType = "json"
		}

		jobID := uuid.New().String()
		db.CreatePending(jobID)

		job := &Job{
			ID:           jobID,
			Prompt:       req.Prompt,
			MaxToken:     req.MaxToken,
			MinToken:     req.MinToken,
			Priority:     req.Origin,
			TaskType:     req.TaskType,
			ResponseType: req.ResponseType,
			ArrivalTime:  time.Now(),
			TriedProvs:   make(map[string]bool),
		}

		scheduler.Enqueue(job)

		log.Printf("[server] queued job %s (priority=%d, task=%s, queue_size=%d)",
			jobID, req.Origin, req.TaskType, scheduler.QueueSize())

		writeJSON(w, http.StatusOK, map[string]string{
			"job_id": jobID,
			"status": "pending",
		})
	}
}

// handleResponse is the polling endpoint. Returns 202 while pending, 200 when done, 500 on failure.
func handleResponse(db *JobDB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Go 1.22+ supports path wildcards: /response/{job_id}
		jobID := r.PathValue("job_id")
		if jobID == "" {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing job_id"})
			return
		}

		rec := db.Get(jobID)
		if rec == nil {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "job not found"})
			return
		}

		switch rec.Status {
		case "pending":
			// 202 Accepted tells the client to keep polling
			writeJSON(w, http.StatusAccepted, map[string]string{
				"status": "pending",
				"job_id": jobID,
			})
		case "completed":
			writeJSON(w, http.StatusOK, rec.Result)
		case "failed":
			writeJSON(w, http.StatusInternalServerError, map[string]string{
				"error":  rec.Detail,
				"job_id": jobID,
			})
		}
	}
}

// handleStatus returns a live snapshot of the queue and all provider states.
func handleStatus(scheduler *Scheduler, provs map[string]providers.Provider) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		providerStatus := make(map[string]interface{})
		for name, p := range provs {
			providerStatus[name] = p.GetStatus()
		}

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":     "online",
			"queue_size": scheduler.QueueSize(),
			"providers":  providerStatus,
		})
	}
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

// writeJSON serializes v as JSON and writes it with the given status code.
func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Printf("[server] failed to encode response: %v", err)
	}
}

// ─── Main ─────────────────────────────────────────────────────────────────────

func main() {
	// Load ai.json configuration
	cfg, err := LoadConfig(configFile)
	if err != nil {
		log.Fatalf("[startup] failed to load config: %v", err)
	}

	// Initialize providers from configuration
	provs := buildProviders(cfg)
	if len(provs) == 0 {
		log.Fatal("[startup] no providers could be initialized — check ai.json")
	}

	// Initialize the job database and scheduler
	db := NewJobDB()
	scheduler := NewScheduler(provs)

	// Start scheduler dispatch loop in background
	go scheduler.Run(db)

	// Start memory cleanup goroutine
	go func() {
		ticker := time.NewTicker(cleanupEvery)
		defer ticker.Stop()
		for range ticker.C {
			db.Cleanup(jobTTL)
			log.Printf("[cleanup] purged jobs older than %v", jobTTL)
		}
	}()

	// Register HTTP routes (Go 1.22+ method+path matching)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /prompt", handlePrompt(scheduler, db))
	mux.HandleFunc("GET /response/{job_id}", handleResponse(db))
	mux.HandleFunc("GET /status", handleStatus(scheduler, provs))

	log.Printf("[startup] Multi-AI Coordinator listening on %s", listenAddr)
	log.Printf("[startup] initialized %d provider(s): %s", len(provs), providerNames(provs))

	if err := http.ListenAndServe(listenAddr, mux); err != nil {
		log.Fatalf("[server] fatal error: %v", err)
	}
}

// buildProviders creates a Provider instance for each entry in the config.
func buildProviders(cfg *Config) map[string]providers.Provider {
	provs := make(map[string]providers.Provider)

	type entry struct {
		name   string
		config providers.ProviderConfig
		build  func(providers.ProviderConfig, int) providers.Provider
	}

	entries := []entry{
		{"groq", toProviderConfig(cfg.Groq), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewGroqProvider(c, s)
		}},
		{"cohere", toProviderConfig(cfg.Cohere), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewCohereProvider(c, s)
		}},
		{"deepseek", toProviderConfig(cfg.DeepSeek), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewDeepSeekProvider(c, s)
		}},
		{"mistral", toProviderConfig(cfg.Mistral), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewMistralProvider(c, s)
		}},
		{"openrouter", toProviderConfig(cfg.OpenRouter), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewOpenRouterProvider(c, s)
		}},
		{"gemini", toProviderConfig(cfg.Gemini), func(c providers.ProviderConfig, s int) providers.Provider {
			return providers.NewGeminiProvider(c, s)
		}},
	}

	for _, e := range entries {
		if len(e.config.APIKeys) == 0 {
			log.Printf("[startup] skipping %s — no API keys in config", e.name)
			continue
		}
		slots := slotsPerKey[e.name]
		if slots == 0 {
			slots = slotsPerKeyDefault
		}
		p := e.build(e.config, slots)
		provs[e.name] = p
		log.Printf("[startup] initialized %s (%d key(s), %d slots/key, max_concurrency=%d)",
			e.name, len(e.config.APIKeys), slots, slots*len(e.config.APIKeys))
	}

	return provs
}

// toProviderConfig converts the main package's Config types into providers.ProviderConfig.
func toProviderConfig(cfg ProviderConfig) providers.ProviderConfig {
	models := make(map[string][]providers.ModelEntry)
	for taskType, entries := range cfg.Models {
		var converted []providers.ModelEntry
		for _, m := range entries {
			converted = append(converted, providers.ModelEntry{Name: m.Name, ID: m.ID})
		}
		models[taskType] = converted
	}
	return providers.ProviderConfig{
		Models:  models,
		APIKeys: cfg.APIKeys,
	}
}

// providerNames returns a comma-separated list of provider names.
func providerNames(provs map[string]providers.Provider) string {
	names := make([]string, 0, len(provs))
	for name := range provs {
		names = append(names, name)
	}
	return strings.Join(names, ", ")
}
