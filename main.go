package main

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

const (
	maxPromptBodyBytes = 4 << 20 // 4 MiB
	maxAdminBodyBytes  = 1 << 20 // 1 MiB
)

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

// CreatePending creates a new job record in pending state.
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

// SetFailed marks a job as failed after exhausting retry trials.
func (db *JobDB) SetFailed(id string, errors []string) {
	db.SetFailedDetail(id, fmt.Sprintf("failed after max trials: %s", strings.Join(errors, "; ")))
}

// SetFailedDetail marks a job as failed with a specific detail message.
func (db *JobDB) SetFailedDetail(id, detail string) {
	db.mu.Lock()
	if rec, ok := db.jobs[id]; ok {
		rec.Status = "failed"
		rec.Detail = detail
	}
	db.mu.Unlock()
}

// Get returns a snapshot copy of the record for a job id, or nil if not found.
func (db *JobDB) Get(id string) *JobRecord {
	db.mu.RLock()
	defer db.mu.RUnlock()
	rec, ok := db.jobs[id]
	if !ok {
		return nil
	}
	cp := *rec
	return &cp
}

// IsTerminal returns true if the job is in a completed or failed state.
func (db *JobDB) IsTerminal(id string) bool {
	db.mu.RLock()
	defer db.mu.RUnlock()
	rec, ok := db.jobs[id]
	return ok && (rec.Status == "completed" || rec.Status == "failed")
}

// Cleanup removes job records older than the TTL and returns the number purged.
func (db *JobDB) Cleanup(ttl time.Duration) int {
	cutoff := time.Now().Add(-ttl)
	deleted := 0
	db.mu.Lock()
	for id, rec := range db.jobs {
		if rec.CreatedAt.Before(cutoff) {
			delete(db.jobs, id)
			deleted++
		}
	}
	db.mu.Unlock()
	return deleted
}

// ─── AuthState ────────────────────────────────────────────────────────────────

// AuthState stores the live Bearer token used to protect admin endpoints.
type AuthState struct {
	mu          sync.RWMutex
	reloadToken string
}

func NewAuthState(token string) *AuthState {
	return &AuthState{reloadToken: strings.TrimSpace(token)}
}

func (a *AuthState) GetToken() string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.reloadToken
}

func (a *AuthState) SetToken(token string) {
	a.mu.Lock()
	a.reloadToken = strings.TrimSpace(token)
	a.mu.Unlock()
}

// requireAdminToken protects admin endpoints with constant-time Bearer token comparison.
// If no reload_token is configured, it fails closed with 503 Service Unavailable.
func requireAdminToken(getToken func() string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		expected := strings.TrimSpace(getToken())
		if expected == "" {
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{
				"error": "admin endpoints disabled: reload_token is not configured",
			})
			return
		}

		const bearerPrefix = "Bearer "
		authHeader := r.Header.Get("Authorization")
		if !strings.HasPrefix(authHeader, bearerPrefix) {
			writeJSON(w, http.StatusUnauthorized, map[string]string{
				"error": "unauthorized",
			})
			return
		}

		provided := strings.TrimPrefix(authHeader, bearerPrefix)
		if subtle.ConstantTimeCompare([]byte(provided), []byte(expected)) != 1 {
			writeJSON(w, http.StatusUnauthorized, map[string]string{
				"error": "unauthorized",
			})
			return
		}

		next(w, r)
	}
}

// ─── Request Types ────────────────────────────────────────────────────────────

// streamKeepAliveInterval controls how often SSE comment heartbeats are flushed while waiting/idle.
var streamKeepAliveInterval = 10 * time.Second

// PromptRequest is the JSON body for POST /prompt.
type PromptRequest struct {
	Origin       int         `json:"origin"`        // Priority: 1 (highest) to 3 (lowest)
	Prompt       interface{} `json:"prompt"`        // non-empty string or non-empty array of messages
	MaxToken     *int        `json:"maxtoken"`      // optional token guardrail
	MinToken     *int        `json:"mintoken"`      // optional minimum tokens
	TaskType     string      `json:"task_type"`     // default "text/chat"
	ResponseType string      `json:"response_type"` // default "json"
	Reasoning    *bool       `json:"reasoning"`     // optional: true, false, or omitted (any)
	IsStream     bool        `json:"is_stream"`     // optional: true streams SSE on the same connection
}

func isValidPrompt(p interface{}) bool {
	if p == nil {
		return false
	}
	switch v := p.(type) {
	case string:
		return strings.TrimSpace(v) != ""
	case []interface{}:
		return len(v) > 0
	default:
		return true
	}
}

// ─── HTTP Handlers ────────────────────────────────────────────────────────────

// handlePrompt validates and queues a prompt request, returning the job ID immediately.
func handlePrompt(scheduler *Scheduler, db *JobDB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, maxPromptBodyBytes)
		var req PromptRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "invalid request body: " + err.Error(),
			})
			return
		}

		if req.Origin < 1 || req.Origin > 3 {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "origin must be between 1 and 3",
			})
			return
		}

		if !isValidPrompt(req.Prompt) {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "prompt must not be empty",
			})
			return
		}

		req.TaskType = strings.TrimSpace(req.TaskType)
		if req.TaskType == "" {
			req.TaskType = "text/chat"
		}
		req.ResponseType = strings.TrimSpace(req.ResponseType)
		if req.ResponseType == "" {
			req.ResponseType = "json"
		}

		if !scheduler.HasAnyCapableProvider(req.TaskType, req.Reasoning) {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": fmt.Sprintf("no active provider supports task_type=%q (reasoning=%s)", req.TaskType, formatReasoning(req.Reasoning)),
			})
			return
		}

		jobID := uuid.New().String()

		if req.IsStream {
			streamPrompt(w, r, scheduler, jobID, req)
			return
		}

		db.CreatePending(jobID)

		job := &Job{
			ID:           jobID,
			Prompt:       req.Prompt,
			MaxToken:     req.MaxToken,
			MinToken:     req.MinToken,
			Priority:     req.Origin,
			TaskType:     req.TaskType,
			ResponseType: req.ResponseType,
			Reasoning:    req.Reasoning,
			ArrivalTime:  time.Now(),
			TriedProvs:   make(map[string]bool),
		}

		scheduler.Enqueue(job)

		log.Printf("[server] queued job %s (priority=%d, task=%s, reasoning=%s, queue_size=%d)",
			jobID, req.Origin, req.TaskType, formatReasoning(req.Reasoning), scheduler.QueueSize())

		writeJSON(w, http.StatusOK, map[string]string{
			"job_id": jobID,
			"status": "pending",
		})
	}
}

func streamPrompt(w http.ResponseWriter, r *http.Request, scheduler *Scheduler, jobID string, req PromptRequest) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, http.StatusInternalServerError, map[string]string{
			"error": "streaming is not supported by this response writer",
		})
		return
	}

	events := make(chan StreamEvent, 64)
	job := &Job{
		ID:           jobID,
		Prompt:       req.Prompt,
		MaxToken:     req.MaxToken,
		MinToken:     req.MinToken,
		Priority:     req.Origin,
		TaskType:     req.TaskType,
		ResponseType: req.ResponseType,
		Reasoning:    req.Reasoning,
		IsStream:     true,
		Ctx:          r.Context(),
		Events:       events,
		ArrivalTime:  time.Now(),
		TriedProvs:   make(map[string]bool),
	}

	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	_, _ = fmt.Fprint(w, ": queued\n\n")
	flusher.Flush()

	scheduler.Enqueue(job)
	log.Printf("[server] queued stream job %s (priority=%d, task=%s, reasoning=%s, queue_size=%d)",
		jobID, req.Origin, req.TaskType, formatReasoning(req.Reasoning), scheduler.QueueSize())

	keepAlive := time.NewTicker(streamKeepAliveInterval)
	defer keepAlive.Stop()

	gotMeta := false
	for {
		select {
		case <-r.Context().Done():
			return
		case <-keepAlive.C:
			comment := ": queued\n\n"
			if gotMeta {
				comment = ": keepalive\n\n"
			}
			if _, err := fmt.Fprint(w, comment); err != nil {
				return
			}
			flusher.Flush()
		case ev, open := <-events:
			if !open {
				return
			}
			if ev.Event == "meta" {
				gotMeta = true
			}
			payload, err := json.Marshal(ev.Data)
			if err != nil {
				log.Printf("[server] failed to encode stream event for %s: %v", jobID, err)
				continue
			}
			if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Event, payload); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}

// handleResponse is the polling endpoint. Returns 202 while pending, 200 when done, 500 on failure.
func handleResponse(db *JobDB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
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

// handleStatus returns a live snapshot of the queue and all currently active provider states.
func handleStatus(scheduler *Scheduler) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		providerStatus := scheduler.ProviderSnapshots()

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":           "online",
			"queue_size":       scheduler.QueueSize(),
			"active_providers": len(providerStatus),
			"providers":        providerStatus,
		})
	}
}

// handleReload re-reads and validates config/providers.json and config/env.json, then atomically
// swaps the active providers on the scheduler without dropping queued or in-flight jobs.
func handleReload(store *ConfigStore, scheduler *Scheduler, authState *AuthState) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		pf, ef, provs, warnings, err := store.Load()
		if err != nil {
			status := http.StatusInternalServerError
			if isValidationError(err) {
				status = http.StatusBadRequest
			}
			writeJSON(w, status, map[string]string{"error": err.Error()})
			return
		}

		scheduler.SwapProviders(provs, pf.Server.MaxTrials)
		authState.SetToken(ef.ReloadToken)

		names := sortedMapKeys(provs)
		for _, warn := range warnings {
			log.Printf("[reload] warning: %s", warn)
		}
		log.Printf("[reload] reloaded %d active provider(s): %s", len(names), strings.Join(names, ", "))

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":    "reloaded",
			"providers": names,
			"warnings":  nonNilStrings(warnings),
		})
	}
}

// handleUpsertProvider creates or updates a provider entry and/or appends deduplicated API keys,
// atomically persists the config files, and hot-reloads the scheduler.
func handleUpsertProvider(store *ConfigStore, scheduler *Scheduler, authState *AuthState) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, maxAdminBodyBytes)
		var req UpsertProviderRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "invalid request body: " + err.Error(),
			})
			return
		}

		res, err := store.UpsertProviderAndBuild(req)
		if err != nil {
			writeJSON(w, httpStatusForConfigErr(err), map[string]string{"error": err.Error()})
			return
		}

		scheduler.SwapProviders(res.Providers, res.Server.MaxTrials)
		authState.SetToken(res.ReloadToken)

		for _, warn := range res.Warnings {
			log.Printf("[providers] warning: %s", warn)
		}

		statusCode := http.StatusOK
		statusLabel := "updated"
		if res.Created {
			statusCode = http.StatusCreated
			statusLabel = "created"
		}

		log.Printf("[providers] %s provider %q (added_keys=%d, active_providers=%d)",
			statusLabel, res.Name, res.AddedKeys, len(res.Providers))

		writeJSON(w, statusCode, map[string]interface{}{
			"status":     statusLabel,
			"provider":   res.Name,
			"created":    res.Created,
			"added_keys": res.AddedKeys,
			"reloaded":   true,
			"warnings":   nonNilStrings(res.Warnings),
		})
	}
}

// handleUpdateProvider patches an existing provider (404 if absent), persists atomically,
// and hot-reloads the scheduler.
func handleUpdateProvider(store *ConfigStore, scheduler *Scheduler, authState *AuthState) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		r.Body = http.MaxBytesReader(w, r.Body, maxAdminBodyBytes)
		var req UpdateProviderRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, map[string]string{
				"error": "invalid request body: " + err.Error(),
			})
			return
		}

		res, err := store.UpdateProviderAndBuild(name, req)
		if err != nil {
			writeJSON(w, httpStatusForConfigErr(err), map[string]string{"error": err.Error()})
			return
		}

		scheduler.SwapProviders(res.Providers, res.Server.MaxTrials)
		authState.SetToken(res.ReloadToken)

		for _, warn := range res.Warnings {
			log.Printf("[providers] warning: %s", warn)
		}
		log.Printf("[providers] updated provider %q (added_keys=%d, active_providers=%d)",
			res.Name, res.AddedKeys, len(res.Providers))

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":     "updated",
			"provider":   res.Name,
			"added_keys": res.AddedKeys,
			"reloaded":   true,
			"warnings":   nonNilStrings(res.Warnings),
		})
	}
}

// handleDeleteProvider deletes a provider (and its keys unless keep_keys=true),
// persists atomically, and hot-reloads the scheduler.
func handleDeleteProvider(store *ConfigStore, scheduler *Scheduler, authState *AuthState) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		keepKeys := strings.EqualFold(r.URL.Query().Get("keep_keys"), "true")

		res, err := store.DeleteProviderAndBuild(name, keepKeys)
		if err != nil {
			writeJSON(w, httpStatusForConfigErr(err), map[string]string{"error": err.Error()})
			return
		}

		scheduler.SwapProviders(res.Providers, res.Server.MaxTrials)
		authState.SetToken(res.ReloadToken)

		for _, warn := range res.Warnings {
			log.Printf("[providers] warning: %s", warn)
		}
		log.Printf("[providers] deleted provider %q (deleted_keys=%d, active_providers=%d)",
			res.Name, res.DeletedKeys, len(res.Providers))

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":       "deleted",
			"provider":     res.Name,
			"deleted_keys": res.DeletedKeys,
			"reloaded":     true,
			"warnings":     nonNilStrings(res.Warnings),
		})
	}
}

// handleDeleteModel removes a single model by id from a provider's task_type group.
func handleDeleteModel(store *ConfigStore, scheduler *Scheduler, authState *AuthState) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		taskType := r.URL.Query().Get("task_type")
		modelID := r.URL.Query().Get("id")

		res, err := store.DeleteModelAndBuild(name, taskType, modelID)
		if err != nil {
			writeJSON(w, httpStatusForConfigErr(err), map[string]string{"error": err.Error()})
			return
		}

		scheduler.SwapProviders(res.Providers, res.Server.MaxTrials)
		authState.SetToken(res.ReloadToken)

		for _, warn := range res.Warnings {
			log.Printf("[providers] warning: %s", warn)
		}
		log.Printf("[providers] deleted model %q from %q (%s)", strings.TrimSpace(modelID), res.Name, strings.TrimSpace(taskType))

		writeJSON(w, http.StatusOK, map[string]interface{}{
			"status":    "deleted",
			"provider":  res.Name,
			"task_type": strings.TrimSpace(taskType),
			"id":        strings.TrimSpace(modelID),
			"reloaded":  true,
			"warnings":  nonNilStrings(res.Warnings),
		})
	}
}

func httpStatusForConfigErr(err error) int {
	switch {
	case isNotFoundError(err):
		return http.StatusNotFound
	case isValidationError(err):
		return http.StatusBadRequest
	default:
		return http.StatusInternalServerError
	}
}

// buildMux constructs the HTTP route mux so main() and tests share identical routing.
func buildMux(store *ConfigStore, scheduler *Scheduler, db *JobDB, authState *AuthState) *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /prompt", requireAdminToken(authState.GetToken, handlePrompt(scheduler, db)))
	mux.HandleFunc("GET /response/{job_id}", requireAdminToken(authState.GetToken, handleResponse(db)))
	mux.HandleFunc("GET /status", requireAdminToken(authState.GetToken, handleStatus(scheduler)))
	mux.HandleFunc("POST /reload", requireAdminToken(authState.GetToken, handleReload(store, scheduler, authState)))
	mux.HandleFunc("POST /providers", requireAdminToken(authState.GetToken, handleUpsertProvider(store, scheduler, authState)))
	mux.HandleFunc("PATCH /providers/{name}", requireAdminToken(authState.GetToken, handleUpdateProvider(store, scheduler, authState)))
	mux.HandleFunc("DELETE /providers/{name}", requireAdminToken(authState.GetToken, handleDeleteProvider(store, scheduler, authState)))
	mux.HandleFunc("DELETE /providers/{name}/models", requireAdminToken(authState.GetToken, handleDeleteModel(store, scheduler, authState)))
	return mux
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Printf("[server] failed to encode response: %v", err)
	}
}

func nonNilStrings(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// ─── Main ─────────────────────────────────────────────────────────────────────

func main() {
	store := NewConfigStore(defaultProvidersPath, defaultEnvPath)

	pf, ef, provs, warnings, err := store.Load()
	if err != nil {
		log.Fatalf("[startup] failed to load config: %v", err)
	}
	for _, warn := range warnings {
		log.Printf("[startup] warning: %s", warn)
	}

	if len(provs) == 0 {
		log.Printf("[startup] warning: 0 active providers initialized — requests will fail until providers are configured and reloaded")
	}

	authState := NewAuthState(ef.ReloadToken)
	if authState.GetToken() == "" {
		log.Printf("[startup] warning: reload_token is not set in %s — all endpoints will return 503", defaultEnvPath)
	}

	db := NewJobDB()
	scheduler := NewScheduler(provs, pf.Server.MaxTrials)

	go scheduler.Run(db)

	jobTTL := time.Duration(pf.Server.JobTTLMinutes) * time.Minute
	cleanupEvery := time.Duration(pf.Server.CleanupIntervalSeconds) * time.Second
	go func() {
		ticker := time.NewTicker(cleanupEvery)
		defer ticker.Stop()
		for range ticker.C {
			if deleted := db.Cleanup(jobTTL); deleted > 0 {
				log.Printf("[cleanup] purged %d job(s) older than %v", deleted, jobTTL)
			}
		}
	}()

	mux := buildMux(store, scheduler, db, authState)

	listenAddr := fmt.Sprintf(":%d", pf.Server.Port)
	activeNames := sortedMapKeys(provs)
	log.Printf("[startup] Multi-AI Coordinator listening on %s", listenAddr)
	log.Printf("[startup] initialized %d active provider(s): %s", len(activeNames), strings.Join(activeNames, ", "))

	if err := http.ListenAndServe(listenAddr, mux); err != nil {
		log.Fatalf("[server] fatal error: %v", err)
	}
}
