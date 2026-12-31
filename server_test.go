package main

import (
	"ais/providers"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func boolPtr(b bool) *bool    { return &b }
func intPtr(i int) *int       { return &i }
func floatPtr(f float64) *float64 { return &f }
func strPtr(s string) *string { return &s }

// fakeProvider is a deterministic in-memory providers.Provider for scheduler & reload tests.
type fakeProvider struct {
	name      string
	weight    float64
	timeout   time.Duration
	maxSlots  int32
	inFlight  atomic.Int32
	available atomic.Bool
	models    map[string][]providers.ModelSpec

	mu           sync.Mutex
	execCalls    int
	releaseCalls int
	lastReason   *bool
	lastTask     string
	execFn       func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool) (map[string]interface{}, error)
	streamFn     func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error)
}

func newFakeProvider(name string, weight float64, maxSlots int32, models map[string][]providers.ModelSpec) *fakeProvider {
	fp := &fakeProvider{
		name:     name,
		weight:   weight,
		timeout:  5 * time.Second,
		maxSlots: maxSlots,
		models:   models,
	}
	fp.available.Store(true)
	return fp
}

func (f *fakeProvider) Name() string           { return f.name }
func (f *fakeProvider) Weight() float64        { return f.weight }
func (f *fakeProvider) Timeout() time.Duration { return f.timeout }

func (f *fakeProvider) HasSpace() bool {
	return f.available.Load() && f.inFlight.Load() < f.maxSlots
}

func (f *fakeProvider) Supports(taskType string, reasoning *bool) bool {
	specs, ok := f.models[taskType]
	if !ok || len(specs) == 0 {
		return false
	}
	if reasoning == nil {
		return true
	}
	for _, s := range specs {
		if s.Reasoning == *reasoning {
			return true
		}
	}
	return false
}

func (f *fakeProvider) AcquireSlot() bool {
	for {
		cur := f.inFlight.Load()
		if cur >= f.maxSlots {
			return false
		}
		if f.inFlight.CompareAndSwap(cur, cur+1) {
			return true
		}
	}
}

func (f *fakeProvider) ReleaseSlot() {
	f.inFlight.Add(-1)
	f.mu.Lock()
	f.releaseCalls++
	f.mu.Unlock()
}

func (f *fakeProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
	f.mu.Lock()
	f.execCalls++
	f.lastTask = taskType
	if reasoning != nil {
		v := *reasoning
		f.lastReason = &v
	} else {
		f.lastReason = nil
	}
	fn := f.execFn
	f.mu.Unlock()

	if fn != nil {
		return fn(ctx, prompt, taskType, responseType, reasoning)
	}
	return map[string]interface{}{
		"provider": f.name,
		"content":  "ok",
	}, nil
}

func (f *fakeProvider) ExecuteStream(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
	f.mu.Lock()
	f.execCalls++
	f.lastTask = taskType
	if reasoning != nil {
		v := *reasoning
		f.lastReason = &v
	} else {
		f.lastReason = nil
	}
	fn := f.streamFn
	f.mu.Unlock()

	if fn != nil {
		return fn(ctx, prompt, taskType, responseType, reasoning, onStart, onDelta)
	}
	if onStart != nil {
		if err := onStart(providers.StreamMeta{Provider: f.name, Model: "fake-model"}); err != nil {
			return nil, err
		}
	}
	if onDelta != nil {
		if err := onDelta("ok"); err != nil {
			return nil, err
		}
	}
	return map[string]interface{}{
		"provider": f.name,
		"model":    "fake-model",
	}, nil
}

func (f *fakeProvider) GetStatus() map[string]interface{} {
	return map[string]interface{}{
		"name":      f.name,
		"weight":    f.weight,
		"in_flight": f.inFlight.Load(),
		"max_slots": f.maxSlots,
	}
}

func (f *fakeProvider) ExecCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.execCalls
}

func (f *fakeProvider) ReleaseCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.releaseCalls
}

func waitForJobTerminal(t *testing.T, db *JobDB, id string, timeout time.Duration) *JobRecord {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if rec := db.Get(id); rec != nil && (rec.Status == "completed" || rec.Status == "failed") {
			return rec
		}
		time.Sleep(10 * time.Millisecond)
	}
	rec := db.Get(id)
	t.Fatalf("timed out waiting for job %s to finish; current=%+v", id, rec)
	return nil
}

func newFakeOpenAIServer(t *testing.T, content string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"id":      "chatcmpl-test",
			"model":   "test-model",
			"created": 1234567890,
			"choices": []map[string]interface{}{
				{
					"message": map[string]interface{}{
						"role":    "assistant",
						"content": content,
					},
				},
			},
			"usage": map[string]interface{}{
				"prompt_tokens":     1,
				"completion_tokens": 1,
				"total_tokens":      2,
			},
		})
	}))
	t.Cleanup(srv.Close)
	return srv
}

func writeTestFiles(t *testing.T, pf *ProvidersFile, ef *EnvFile) (*ConfigStore, string, string) {
	t.Helper()
	dir := t.TempDir()
	provPath := filepath.Join(dir, "providers.json")
	envPath := filepath.Join(dir, "env.json")

	if pf != nil {
		if err := writeJSONAtomic(provPath, pf, providersFilePerm); err != nil {
			t.Fatalf("write providers.json: %v", err)
		}
	}
	if ef != nil {
		if err := writeJSONAtomic(envPath, ef, envFilePerm); err != nil {
			t.Fatalf("write env.json: %v", err)
		}
	}
	return NewConfigStore(provPath, envPath), provPath, envPath
}

// ─── Config Loading & Validation Tests ────────────────────────────────────────

func TestBuildRuntimeConfig(t *testing.T) {
	baseModels := map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1", Reasoning: false}},
	}

	t.Run("defaults applied and special states handled", func(t *testing.T) {
		pf := &ProvidersFile{
			Providers: map[string]providers.ProviderConfig{
				"Alpha": {
					Driver:         "openai",
					Endpoint:       "https://example.com/v1/chat/completions",
					MaxConcurrency: 2,
					Weight:         1.0,
					Models:         baseModels,
				},
				"disabled_prov": {
					Enabled:        boolPtr(false),
					Driver:         "openai",
					Endpoint:       "https://example.com/v1/chat/completions",
					MaxConcurrency: 2,
					Weight:         1.0,
					Models:         baseModels,
				},
				"zero_weight": {
					Driver:         "openai",
					Endpoint:       "https://example.com/v1/chat/completions",
					MaxConcurrency: 2,
					Weight:         0,
					Models:         baseModels,
				},
				"no_keys": {
					Driver:         "openai",
					Endpoint:       "https://example.com/v1/chat/completions",
					MaxConcurrency: 2,
					Weight:         1.0,
					Models:         baseModels,
				},
				"keyless_local": {
					Driver:         "openai",
					Endpoint:       "http://127.0.0.1:11434/v1/chat/completions",
					Auth:           providers.AuthConfig{Type: "none"},
					MaxConcurrency: 1,
					Weight:         0.5,
					Models:         baseModels,
				},
			},
		}
		ef := &EnvFile{
			Keys: map[string][]string{
				"ALPHA":      {"secret-alpha"},
				"ghost_prov": {"orphan-secret"},
			},
		}

		provs, warnings, err := BuildRuntimeConfig(pf, ef)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if len(provs) != 2 {
			t.Fatalf("expected 2 active providers (alpha, keyless_local), got %d: %v", len(provs), sortedMapKeys(provs))
		}
		if _, ok := provs["alpha"]; !ok {
			t.Fatalf("expected normalized provider 'alpha' to be active")
		}
		if _, ok := provs["keyless_local"]; !ok {
			t.Fatalf("expected auth.type=none provider 'keyless_local' to be active")
		}
		if provs["alpha"].Timeout() != defaultTimeoutSeconds*time.Second {
			t.Fatalf("expected default timeout %ds, got %v", defaultTimeoutSeconds, provs["alpha"].Timeout())
		}

		joined := strings.Join(warnings, "\n")
		for _, want := range []string{"ghost_prov", "disabled_prov", "zero_weight", "no_keys"} {
			if !strings.Contains(joined, want) {
				t.Errorf("expected warning mentioning %q; got:\n%s", want, joined)
			}
		}
	})

	t.Run("invalid driver rejected", func(t *testing.T) {
		pf := &ProvidersFile{
			Providers: map[string]providers.ProviderConfig{
				"bad": {
					Driver:         "not_a_driver",
					Endpoint:       "https://example.com",
					MaxConcurrency: 1,
					Weight:         1,
					Models:         baseModels,
				},
			},
		}
		if _, _, err := BuildRuntimeConfig(pf, &EnvFile{}); err == nil {
			t.Fatal("expected error for invalid driver")
		}
	})

	t.Run("negative weight rejected", func(t *testing.T) {
		pf := &ProvidersFile{
			Providers: map[string]providers.ProviderConfig{
				"bad": {
					Driver:         "openai",
					Endpoint:       "https://example.com",
					MaxConcurrency: 1,
					Weight:         -0.5,
					Models:         baseModels,
				},
			},
		}
		if _, _, err := BuildRuntimeConfig(pf, &EnvFile{}); err == nil {
			t.Fatal("expected error for negative weight")
		}
	})

	t.Run("bad max_concurrency rejected", func(t *testing.T) {
		pf := &ProvidersFile{
			Providers: map[string]providers.ProviderConfig{
				"bad": {
					Driver:         "openai",
					Endpoint:       "https://example.com",
					MaxConcurrency: 0,
					Weight:         1,
					Models:         baseModels,
				},
			},
		}
		if _, _, err := BuildRuntimeConfig(pf, &EnvFile{}); err == nil {
			t.Fatal("expected error for max_concurrency <= 0")
		}
	})

	t.Run("store load applies server defaults", func(t *testing.T) {
		store, _, _ := writeTestFiles(t, &ProvidersFile{
			Providers: map[string]providers.ProviderConfig{},
		}, nil)
		pf, ef, provs, _, err := store.Load()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if pf.Server.Port != 8000 || pf.Server.JobTTLMinutes != 15 || pf.Server.CleanupIntervalSeconds != 60 || pf.Server.MaxTrials != 4 {
			t.Fatalf("unexpected server defaults: %+v", pf.Server)
		}
		if pf.Defaults.TimeoutSeconds != 30 || pf.Defaults.RateLimitSeconds != 60 || pf.Defaults.RetryDelaySeconds != 2 {
			t.Fatalf("unexpected provider defaults: %+v", pf.Defaults)
		}
		if ef.ReloadToken != "" || len(provs) != 0 {
			t.Fatalf("expected empty token and 0 providers when env.json missing")
		}
	})
}

// ─── Admin Auth Guard Tests ───────────────────────────────────────────────────

func TestAdminAuthGuard(t *testing.T) {
	upstream := newFakeOpenAIServer(t, `{"hello":"world"}`)
	store, _, _ := writeTestFiles(t, &ProvidersFile{
		Providers: map[string]providers.ProviderConfig{
			"p1": {
				Driver:         "openai",
				Endpoint:       upstream.URL,
				Auth:           providers.AuthConfig{Type: "none"},
				MaxConcurrency: 2,
				Weight:         1,
				Models:         map[string][]providers.ModelSpec{"text/chat": {{ID: "m1", Reasoning: false}}},
			},
		},
	}, &EnvFile{
		ReloadToken: "",
		Keys:        map[string][]string{},
	})

	_, _, provs, _, err := store.Load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	db := NewJobDB()
	sched := NewScheduler(provs, 4)
	authState := NewAuthState("")
	ts := httptest.NewServer(buildMux(store, sched, db, authState))
	defer ts.Close()

	upsertBody := `{"name":"p2","provider":{"driver":"openai","endpoint":"` + upstream.URL + `","auth":{"type":"none"},"max_concurrency":1,"weight":1,"models":{"text/chat":[{"id":"m2","reasoning":false}]}}}`

	// 1. Empty reload_token -> 503 on ALL endpoints.
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodPost, "/prompt", `{"origin":1,"prompt":"hi"}`},
		{http.MethodGet, "/response/abc", ""},
		{http.MethodGet, "/status", ""},
		{http.MethodPost, "/reload", ""},
		{http.MethodPost, "/providers", upsertBody},
		{http.MethodPatch, "/providers/p1", `{"provider":{"weight":0.5}}`},
		{http.MethodDelete, "/providers/p1", ""},
		{http.MethodDelete, "/providers/p1/models?task_type=text/chat&id=m1", ""},
	} {
		req, _ := http.NewRequest(tc.method, ts.URL+tc.path, strings.NewReader(tc.body))
		req.Header.Set("Authorization", "Bearer anything")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", tc.method, tc.path, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("%s %s with empty reload_token: got %d, want 503", tc.method, tc.path, resp.StatusCode)
		}
	}

	// Configure a token on disk and in authState.
	const token = "super-secret-admin-token"
	authState.SetToken(token)
	if err := writeJSONAtomic(store.envPath, &EnvFile{ReloadToken: token, Keys: map[string][]string{}}, envFilePerm); err != nil {
		t.Fatalf("write env: %v", err)
	}

	badHeaders := []string{"", "Basic dXNlcjpwYXNz", "Bearer", "Bearer ", "Bearer wrong", token}
	for _, tc := range []struct {
		method string
		path   string
		body   string
	}{
		{http.MethodPost, "/prompt", `{"origin":1,"prompt":"hi"}`},
		{http.MethodGet, "/response/abc", ""},
		{http.MethodGet, "/status", ""},
		{http.MethodPost, "/reload", ""},
		{http.MethodPost, "/providers", upsertBody},
		{http.MethodPatch, "/providers/p1", `{"provider":{"weight":0.5}}`},
		{http.MethodDelete, "/providers/p1", ""},
		{http.MethodDelete, "/providers/p1/models?task_type=text/chat&id=m1", ""},
	} {
		for _, hdr := range badHeaders {
			req, _ := http.NewRequest(tc.method, ts.URL+tc.path, strings.NewReader(tc.body))
			if hdr != "" {
				req.Header.Set("Authorization", hdr)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("%s %s (%q): %v", tc.method, tc.path, hdr, err)
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusUnauthorized {
				t.Errorf("%s %s header=%q: got %d, want 401", tc.method, tc.path, hdr, resp.StatusCode)
			}
		}
	}

	// Valid token -> 200 on /status, 200 on /reload, and 201 on /providers.
	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/status", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("GET /status valid: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /status valid: got %d, want 200", resp.StatusCode)
	}

	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/reload", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /reload valid: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /reload valid: got %d, want 200", resp.StatusCode)
	}

	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/providers", strings.NewReader(upsertBody))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /providers valid: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("POST /providers valid: got %d, want 201", resp.StatusCode)
	}
}

// ─── POST /providers Upsert Tests ─────────────────────────────────────────────

func TestUpsertProviderHTTP(t *testing.T) {
	upstream := newFakeOpenAIServer(t, `{"answer":42}`)
	const token = "upsert-token"

	store, provPath, envPath := writeTestFiles(t, &ProvidersFile{
		Providers: map[string]providers.ProviderConfig{},
	}, &EnvFile{
		ReloadToken: token,
		Keys:        map[string][]string{},
	})

	pf, ef, provs, _, err := store.Load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	db := NewJobDB()
	sched := NewScheduler(provs, pf.Server.MaxTrials)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	ts := httptest.NewServer(buildMux(store, sched, db, NewAuthState(ef.ReloadToken)))
	defer ts.Close()

	post := func(body interface{}) (int, string) {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/providers", bytes.NewReader(raw))
		req.Header.Set("Authorization", "Bearer "+token)
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST /providers: %v", err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}

	// 1. Create brand-new provider with duplicate/blank keys in one call.
	secret1 := "sk-never-echo-one"
	secret2 := "sk-never-echo-two"
	code, respBody := post(UpsertProviderRequest{
		Name: "MyNewProv",
		Provider: &ProviderPatch{
			Driver:         strPtr("openai"),
			Endpoint:       strPtr(upstream.URL),
			Auth:           &providers.AuthConfig{Type: "header", Header: "Authorization", Prefix: "Bearer "},
			MaxConcurrency: intPtr(2),
			Weight:         floatPtr(1.5),
			Models: map[string][]providers.ModelSpec{
				"text/chat": {
					{ID: "model-a", Reasoning: false, ContextLength: 4096},
				},
			},
		},
		APIKeys: []string{secret1, " " + secret1 + " ", "", secret2},
	})
	if code != http.StatusCreated {
		t.Fatalf("create: got %d, body=%s", code, respBody)
	}
	if strings.Contains(respBody, secret1) || strings.Contains(respBody, secret2) {
		t.Fatalf("response leaked API key: %s", respBody)
	}
	var createResp struct {
		Status    string `json:"status"`
		Provider  string `json:"provider"`
		Created   bool   `json:"created"`
		AddedKeys int    `json:"added_keys"`
		Reloaded  bool   `json:"reloaded"`
	}
	if err := json.Unmarshal([]byte(respBody), &createResp); err != nil {
		t.Fatalf("unmarshal createResp: %v", err)
	}
	if createResp.Status != "created" || createResp.Provider != "mynewprov" || !createResp.Created || createResp.AddedKeys != 2 || !createResp.Reloaded {
		t.Fatalf("unexpected create response: %+v", createResp)
	}

	// Verify file permissions on disk (env.json must be 0600, providers.json 0644).
	envInfo, err := os.Stat(envPath)
	if err != nil {
		t.Fatalf("stat env.json: %v", err)
	}
	if envInfo.Mode().Perm() != 0o600 {
		t.Errorf("env.json perm = %o, want 0600", envInfo.Mode().Perm())
	}
	provInfo, err := os.Stat(provPath)
	if err != nil {
		t.Fatalf("stat providers.json: %v", err)
	}
	if provInfo.Mode().Perm() != 0o644 {
		t.Errorf("providers.json perm = %o, want 0644", provInfo.Mode().Perm())
	}

	// 2. Merge a new model, update existing model by id, and append 1 new + 1 duplicate key.
	secret3 := "sk-never-echo-three"
	code, respBody = post(UpsertProviderRequest{
		Name: "mynewprov",
		Provider: &ProviderPatch{
			Models: map[string][]providers.ModelSpec{
				"text/chat": {
					{ID: "model-a", Reasoning: true, ContextLength: 8192},
					{ID: "model-b", Reasoning: false, ContextLength: 16384},
				},
				"text/code": {
					{ID: "coder-1", Reasoning: false},
				},
			},
		},
		APIKeys: []string{secret1, secret3},
	})
	if code != http.StatusOK {
		t.Fatalf("update: got %d, body=%s", code, respBody)
	}
	if strings.Contains(respBody, secret1) || strings.Contains(respBody, secret3) {
		t.Fatalf("update response leaked API key: %s", respBody)
	}
	var updResp struct {
		Status    string `json:"status"`
		Created   bool   `json:"created"`
		AddedKeys int    `json:"added_keys"`
	}
	_ = json.Unmarshal([]byte(respBody), &updResp)
	if updResp.Status != "updated" || updResp.Created || updResp.AddedKeys != 1 {
		t.Fatalf("unexpected update response: %+v", updResp)
	}

	// Verify persisted models & keys on disk.
	savedPF, err := loadProvidersFile(provPath)
	if err != nil {
		t.Fatalf("load saved providers.json: %v", err)
	}
	chatModels := savedPF.Providers["mynewprov"].Models["text/chat"]
	if len(chatModels) != 2 {
		t.Fatalf("expected 2 merged text/chat models, got %+v", chatModels)
	}
	if chatModels[0].ID != "model-a" || !chatModels[0].Reasoning || chatModels[0].ContextLength != 8192 {
		t.Fatalf("expected model-a updated in place, got %+v", chatModels[0])
	}
	if chatModels[1].ID != "model-b" || chatModels[1].Reasoning || chatModels[1].ContextLength != 16384 {
		t.Fatalf("expected model-b appended, got %+v", chatModels[1])
	}
	if len(savedPF.Providers["mynewprov"].Models["text/code"]) != 1 {
		t.Fatalf("expected text/code model merged")
	}

	savedEF, err := loadEnvFile(envPath)
	if err != nil {
		t.Fatalf("load saved env.json: %v", err)
	}
	if got := savedEF.Keys["mynewprov"]; len(got) != 3 || got[0] != secret1 || got[1] != secret2 || got[2] != secret3 {
		t.Fatalf("unexpected saved keys: %v", got)
	}

	// 3. Invalid patch must return 400 and leave disk untouched.
	beforeBytes, _ := os.ReadFile(provPath)
	code, _ = post(UpsertProviderRequest{
		Name: "mynewprov",
		Provider: &ProviderPatch{
			Driver: strPtr("bogus"),
		},
	})
	if code != http.StatusBadRequest {
		t.Fatalf("invalid driver upsert: got %d, want 400", code)
	}
	afterBytes, _ := os.ReadFile(provPath)
	if !bytes.Equal(beforeBytes, afterBytes) {
		t.Fatalf("providers.json was mutated despite validation error")
	}

	// 4. Verify live routing works through the newly upserted provider.
	promptReq, _ := http.NewRequest(http.MethodPost, ts.URL+"/prompt", strings.NewReader(`{"origin":1,"prompt":"hi","reasoning":true}`))
	promptReq.Header.Set("Content-Type", "application/json")
	promptReq.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(promptReq)
	if err != nil {
		t.Fatalf("POST /prompt: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("POST /prompt: got %d, body=%s", resp.StatusCode, string(b))
	}
	var queued struct {
		JobID string `json:"job_id"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&queued)
	rec := waitForJobTerminal(t, db, queued.JobID, 3*time.Second)
	if rec.Status != "completed" || rec.Result["provider"] != "mynewprov" {
		t.Fatalf("expected job completed via mynewprov, got %+v", rec)
	}
}

// ─── Atomic Reload Swap Tests ─────────────────────────────────────────────────

func TestReloadAtomicSwapScheduler(t *testing.T) {
	models := map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1", Reasoning: false}},
	}

	started := make(chan struct{})
	unblock := make(chan struct{})
	oldProv := newFakeProvider("old", 1.0, 1, models)
	oldProv.execFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
		close(started)
		<-unblock
		return map[string]interface{}{"provider": "old", "content": "from-old"}, nil
	}

	newProv := newFakeProvider("new", 1.0, 2, models)

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"old": oldProv}, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	// Job 1 fills oldProv's single slot and blocks in-flight.
	db.CreatePending("j1")
	sched.Enqueue(&Job{ID: "j1", Prompt: "first", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})
	<-started

	// Job 2 waits in queue because oldProv is full.
	db.CreatePending("j2")
	sched.Enqueue(&Job{ID: "j2", Prompt: "second", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})
	time.Sleep(30 * time.Millisecond)

	// Atomically swap to newProv while j1 is in-flight and j2 is queued.
	sched.SwapProviders(map[string]providers.Provider{"new": newProv}, 4)

	// j2 should complete immediately on newProv even while j1 is still blocked on oldProv!
	rec2 := waitForJobTerminal(t, db, "j2", 2*time.Second)
	if rec2.Status != "completed" || rec2.Result["provider"] != "new" {
		t.Fatalf("expected j2 completed on new, got %+v", rec2)
	}

	// Unblock j1 — it must still complete safely and release its slot on oldProv.
	close(unblock)
	rec1 := waitForJobTerminal(t, db, "j1", 2*time.Second)
	if rec1.Status != "completed" || rec1.Result["provider"] != "old" {
		t.Fatalf("expected j1 completed on old, got %+v", rec1)
	}
	deadline := time.Now().Add(time.Second)
	for oldProv.ReleaseCalls() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if oldProv.ReleaseCalls() != 1 || oldProv.inFlight.Load() != 0 {
		t.Fatalf("expected oldProv slot released once with 0 inFlight, got releases=%d inFlight=%d",
			oldProv.ReleaseCalls(), oldProv.inFlight.Load())
	}
}

func TestReloadHTTP(t *testing.T) {
	up1 := newFakeOpenAIServer(t, `{"from":"one"}`)
	up2 := newFakeOpenAIServer(t, `{"from":"two"}`)
	const token = "reload-tok"
	models := map[string][]providers.ModelSpec{"text/chat": {{ID: "m1", Reasoning: false}}}

	store, provPath, _ := writeTestFiles(t, &ProvidersFile{
		Providers: map[string]providers.ProviderConfig{
			"one": {Driver: "openai", Endpoint: up1.URL, Auth: providers.AuthConfig{Type: "none"}, MaxConcurrency: 1, Weight: 1, Models: models},
		},
	}, &EnvFile{ReloadToken: token})

	pf, ef, provs, _, err := store.Load()
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	db := NewJobDB()
	sched := NewScheduler(provs, pf.Server.MaxTrials)
	authState := NewAuthState(ef.ReloadToken)
	ts := httptest.NewServer(buildMux(store, sched, db, authState))
	defer ts.Close()

	// Bad config on disk -> /reload returns 400 and keeps "one" live.
	if err := os.WriteFile(provPath, []byte(`{"providers":{"bad":{"driver":"nope","endpoint":"http://x","max_concurrency":1,"weight":1}}}`), providersFilePerm); err != nil {
		t.Fatalf("write bad config: %v", err)
	}
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/reload", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("reload bad: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("bad reload: got %d, want 400", resp.StatusCode)
	}
	if _, ok := sched.ProviderSnapshots()["one"]; !ok {
		t.Fatalf("expected old provider 'one' to remain live after failed reload")
	}

	// Valid replacement config on disk -> /reload returns 200 and swaps to "two".
	if err := writeJSONAtomic(provPath, &ProvidersFile{
		Providers: map[string]providers.ProviderConfig{
			"two": {Driver: "openai", Endpoint: up2.URL, Auth: providers.AuthConfig{Type: "none"}, MaxConcurrency: 1, Weight: 1, Models: models},
		},
	}, providersFilePerm); err != nil {
		t.Fatalf("write new config: %v", err)
	}
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/reload", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("reload good: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("good reload: got %d, want 200", resp.StatusCode)
	}
	snaps := sched.ProviderSnapshots()
	if _, ok := snaps["two"]; !ok {
		t.Fatalf("expected 'two' active after reload, got %v", snaps)
	}
	if _, ok := snaps["one"]; ok {
		t.Fatalf("expected 'one' removed after reload, got %v", snaps)
	}
}

// ─── Weight 0 Exclusion Tests ─────────────────────────────────────────────────

func TestWeightZeroExcluded(t *testing.T) {
	models := map[string][]providers.ModelSpec{"text/chat": {{ID: "m1", Reasoning: false}}}
	zero := newFakeProvider("zero", 0, 5, models)

	// Subtest 1: When weighted provider is full, weight=0 is never selected.
	t.Run("never picked even when weighted provider is full", func(t *testing.T) {
		weighted := newFakeProvider("weighted", 1.0, 1, models)
		unblock := make(chan struct{})
		started := make(chan struct{})
		var once sync.Once
		weighted.execFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
			once.Do(func() { close(started) })
			<-unblock
			return map[string]interface{}{"provider": "weighted"}, nil
		}

		db := NewJobDB()
		sched := NewScheduler(map[string]providers.Provider{"zero": zero, "weighted": weighted}, 4)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		go sched.RunWithContext(ctx, db)

		db.CreatePending("hold")
		sched.Enqueue(&Job{ID: "hold", Prompt: "p", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})
		<-started

		db.CreatePending("queued")
		sched.Enqueue(&Job{ID: "queued", Prompt: "p2", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})
		time.Sleep(100 * time.Millisecond)

		if zero.ExecCalls() != 0 {
			t.Fatalf("weight=0 provider was called %d times", zero.ExecCalls())
		}
		if rec := db.Get("queued"); rec == nil || rec.Status != "pending" {
			t.Fatalf("expected queued job to remain pending while weighted is full, got %+v", rec)
		}

		close(unblock)
		rec := waitForJobTerminal(t, db, "queued", 2*time.Second)
		if rec.Status != "completed" || rec.Result["provider"] != "weighted" {
			t.Fatalf("expected queued job to complete on weighted, got %+v", rec)
		}
		if zero.ExecCalls() != 0 {
			t.Fatalf("weight=0 provider was called %d times", zero.ExecCalls())
		}
	})

	// Subtest 2: When ONLY weight=0 exists, job fails immediately instead of hanging pending.
	t.Run("only weight zero fails immediately", func(t *testing.T) {
		db := NewJobDB()
		sched := NewScheduler(map[string]providers.Provider{"zero": zero}, 4)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		go sched.RunWithContext(ctx, db)

		db.CreatePending("j_zero")
		sched.Enqueue(&Job{ID: "j_zero", Prompt: "p", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})

		rec := waitForJobTerminal(t, db, "j_zero", 1*time.Second)
		if rec.Status != "failed" {
			t.Fatalf("expected immediate failure when only weight=0 provider exists, got %+v", rec)
		}
		if zero.ExecCalls() != 0 {
			t.Fatalf("weight=0 provider must never execute")
		}
	})
}

// ─── Reasoning Routing & Prompt Validation Tests ──────────────────────────────

func TestReasoningRouting(t *testing.T) {
	nonReason := newFakeProvider("fast", 1.0, 4, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "fast-m", Reasoning: false}},
	})
	reasonOnly := newFakeProvider("think", 1.0, 4, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "think-m", Reasoning: true}},
	})

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{
		"fast":  nonReason,
		"think": reasonOnly,
	}, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	store, _, _ := writeTestFiles(t, &ProvidersFile{}, &EnvFile{})
	const testToken = "reasoning-test-token"
	ts := httptest.NewServer(buildMux(store, sched, db, NewAuthState(testToken)))
	defer ts.Close()

	// reasoning: true -> strictly "think".
	for i := 0; i < 5; i++ {
		id := fmt.Sprintf("rt-%d", i)
		db.CreatePending(id)
		sched.Enqueue(&Job{ID: id, Prompt: "hard", Priority: 1, TaskType: "text/chat", ResponseType: "json", Reasoning: boolPtr(true), ArrivalTime: time.Now()})
		rec := waitForJobTerminal(t, db, id, 2*time.Second)
		if rec.Status != "completed" || rec.Result["provider"] != "think" {
			t.Fatalf("reasoning=true routed to %+v, want think", rec)
		}
	}

	// reasoning: false -> strictly "fast".
	for i := 0; i < 5; i++ {
		id := fmt.Sprintf("rf-%d", i)
		db.CreatePending(id)
		sched.Enqueue(&Job{ID: id, Prompt: "simple", Priority: 1, TaskType: "text/chat", ResponseType: "json", Reasoning: boolPtr(false), ArrivalTime: time.Now()})
		rec := waitForJobTerminal(t, db, id, 2*time.Second)
		if rec.Status != "completed" || rec.Result["provider"] != "fast" {
			t.Fatalf("reasoning=false routed to %+v, want fast", rec)
		}
	}

	// reasoning: nil -> succeeds on either.
	db.CreatePending("rnil")
	sched.Enqueue(&Job{ID: "rnil", Prompt: "any", Priority: 1, TaskType: "text/chat", ResponseType: "json", Reasoning: nil, ArrivalTime: time.Now()})
	rec := waitForJobTerminal(t, db, "rnil", 2*time.Second)
	if rec.Status != "completed" {
		t.Fatalf("reasoning=nil failed: %+v", rec)
	}

	// Unsupported task_type (including removed legacy alias "text" and "coding") -> HTTP 400.
	for _, body := range []string{
		`{"origin":1,"prompt":"hi","task_type":"text"}`,
		`{"origin":1,"prompt":"hi","task_type":"coding"}`,
		`{"origin":1,"prompt":"hi","task_type":"vision/ocr"}`,
		`{"origin":0,"prompt":"hi"}`,
		`{"origin":4,"prompt":"hi"}`,
		`{"origin":1,"prompt":""}`,
		`{"origin":1,"prompt":"   "}`,
		`{"origin":1,"prompt":[]}`,
		`{"origin":1}`,
	} {
		req, _ := http.NewRequest(http.MethodPost, ts.URL+"/prompt", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+testToken)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST /prompt %s: %v", body, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("POST /prompt %s: got %d, want 400", body, resp.StatusCode)
		}
	}

	// Default task_type ("text/chat") succeeds via HTTP.
	defReq, _ := http.NewRequest(http.MethodPost, ts.URL+"/prompt", strings.NewReader(`{"origin":1,"prompt":"hello"}`))
	defReq.Header.Set("Content-Type", "application/json")
	defReq.Header.Set("Authorization", "Bearer "+testToken)
	resp, err := http.DefaultClient.Do(defReq)
	if err != nil {
		t.Fatalf("POST /prompt default: %v", err)
	}
	var out struct {
		JobID string `json:"job_id"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&out)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || out.JobID == "" {
		t.Fatalf("default POST /prompt failed: status=%d id=%q", resp.StatusCode, out.JobID)
	}
	rec = waitForJobTerminal(t, db, out.JobID, 2*time.Second)
	if rec.Status != "completed" {
		t.Fatalf("default job failed: %+v", rec)
	}

	// 5. Also verify GET /response/{job_id} works with Bearer token.
	pollReq, _ := http.NewRequest(http.MethodGet, ts.URL+"/response/"+out.JobID, nil)
	pollReq.Header.Set("Authorization", "Bearer "+testToken)
	pollResp, err := http.DefaultClient.Do(pollReq)
	if err != nil {
		t.Fatalf("GET /response: %v", err)
	}
	pollResp.Body.Close()
	if pollResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /response valid token: got %d, want 200", pollResp.StatusCode)
	}

	// Queued unsupported job after reload fails immediately in scheduler (no hang).
	sched.SwapProviders(map[string]providers.Provider{"fast": nonReason}, 4)
	db.CreatePending("no_think")
	sched.Enqueue(&Job{ID: "no_think", Prompt: "need reasoning", Priority: 1, TaskType: "text/chat", ResponseType: "json", Reasoning: boolPtr(true), ArrivalTime: time.Now()})
	rec = waitForJobTerminal(t, db, "no_think", 1*time.Second)
	if rec.Status != "failed" {
		t.Fatalf("expected immediate failure for unsupported reasoning=true, got %+v", rec)
	}
}

func TestSchedulerPeriodicWakeup(t *testing.T) {
	p := newFakeProvider("cool", 1.0, 1, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1", Reasoning: false}},
	})
	p.available.Store(false)

	var attempts atomic.Int32
	p.execFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
		if attempts.Add(1) == 1 {
			return nil, errors.New("temporary error")
		}
		return map[string]interface{}{"provider": "cool"}, nil
	}

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"cool": p}, 4)
	sched.wakeEvery = 50 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	db.CreatePending("wake")
	sched.Enqueue(&Job{ID: "wake", Prompt: "hi", Priority: 1, TaskType: "text/chat", ResponseType: "json", ArrivalTime: time.Now()})
	time.Sleep(40 * time.Millisecond)

	// Make provider available without sending any scheduler signal.
	p.available.Store(true)
	rec := waitForJobTerminal(t, db, "wake", 2*time.Second)
	if rec.Status != "completed" {
		t.Fatalf("expected wakeup retry to succeed, got %+v", rec)
	}
}
