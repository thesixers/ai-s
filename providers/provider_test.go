package providers

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func boolPtr(v bool) *bool { return &v }
func intPtr(v int) *int    { return &v }

func baseTestConfig(driver, endpoint string) ProviderConfig {
	return ProviderConfig{
		Name:           "test-" + driver,
		Driver:         driver,
		Endpoint:       endpoint,
		MaxConcurrency: 2,
		Weight:         1.5,
		Models: map[string][]ModelSpec{
			"text": {
				{ID: "fast-model", Reasoning: false},
				{ID: "think-model", Reasoning: true},
			},
			"coding": {
				{ID: "code-think-model", Reasoning: true},
			},
		},
		APIKeys: []string{"key-a", "key-b"},
	}
}

func TestSupportedDriversAndIsValidDriver(t *testing.T) {
	drivers := SupportedDrivers()
	want := []string{"openai", "cohere_v2", "gemini_interactions"}
	if !reflect.DeepEqual(drivers, want) {
		t.Fatalf("SupportedDrivers() = %v, want %v", drivers, want)
	}

	// Mutating returned slice must not affect package state.
	drivers[0] = "mutated"
	if SupportedDrivers()[0] != "openai" {
		t.Fatalf("SupportedDrivers() exposed internal backing slice")
	}

	for _, d := range want {
		if !IsValidDriver(d) {
			t.Errorf("IsValidDriver(%q) = false, want true", d)
		}
	}
	for _, bad := range []string{"", "groq", "deepseek", "mistral", "openrouter", "cohere", "gemini", "unknown"} {
		if IsValidDriver(bad) {
			t.Errorf("IsValidDriver(%q) = true, want false", bad)
		}
	}
}

func TestNewProviderValidationAndDefaults(t *testing.T) {
	for _, driver := range SupportedDrivers() {
		cfg := baseTestConfig(driver, "https://example.invalid/v1/chat")
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider(%q) unexpected error: %v", driver, err)
		}
		if p.Name() != cfg.Name {
			t.Errorf("Name() = %q, want %q", p.Name(), cfg.Name)
		}
		if p.Weight() != 1.5 {
			t.Errorf("Weight() = %v, want 1.5", p.Weight())
		}
		if p.Timeout() != 30*time.Second {
			t.Errorf("Timeout() = %v, want 30s", p.Timeout())
		}
	}

	tests := []struct {
		name string
		cfg  ProviderConfig
	}{
		{
			name: "empty driver",
			cfg:  baseTestConfig("", "https://example.invalid"),
		},
		{
			name: "unknown driver",
			cfg:  baseTestConfig("custom_vendor", "https://example.invalid"),
		},
		{
			name: "empty endpoint",
			cfg:  baseTestConfig("openai", "   "),
		},
		{
			name: "zero max_concurrency",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.MaxConcurrency = 0
				return c
			}(),
		},
		{
			name: "negative weight",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.Weight = -0.1
				return c
			}(),
		},
		{
			name: "NaN weight",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.Weight = math.NaN()
				return c
			}(),
		},
		{
			name: "Inf weight",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.Weight = math.Inf(1)
				return c
			}(),
		},
		{
			name: "missing API keys with default auth",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.APIKeys = nil
				return c
			}(),
		},
		{
			name: "missing API keys with header auth",
			cfg: func() ProviderConfig {
				c := baseTestConfig("cohere_v2", "https://example.invalid")
				c.Auth = AuthConfig{Type: "header"}
				c.APIKeys = []string{}
				return c
			}(),
		},
		{
			name: "unsupported auth type",
			cfg: func() ProviderConfig {
				c := baseTestConfig("openai", "https://example.invalid")
				c.Auth = AuthConfig{Type: "oauth2"}
				return c
			}(),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewProvider(tc.cfg); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}

	// Direct constructor driver mismatch checks.
	if _, err := NewOpenAIProvider(baseTestConfig("cohere_v2", "https://example.invalid")); err == nil {
		t.Errorf("expected mismatch error for NewOpenAIProvider with cohere_v2")
	}
	if _, err := NewCohereV2Provider(baseTestConfig("openai", "https://example.invalid")); err == nil {
		t.Errorf("expected mismatch error for NewCohereV2Provider with openai")
	}
	if _, err := NewGeminiInteractionsProvider(baseTestConfig("openai", "https://example.invalid")); err == nil {
		t.Errorf("expected mismatch error for NewGeminiInteractionsProvider with openai")
	}
}

func TestGetModelAndSupports(t *testing.T) {
	cfg := baseTestConfig("openai", "https://example.invalid")
	cfg.Models["empty-id"] = []ModelSpec{
		{ID: "", Reasoning: false},
		{ID: "valid-model", Reasoning: false},
	}
	p, err := NewOpenAIProvider(cfg)
	if err != nil {
		t.Fatalf("NewOpenAIProvider error: %v", err)
	}

	if spec, ok := p.GetModel("text", nil); !ok || spec.ID != "fast-model" {
		t.Fatalf("GetModel(text, nil) = (%v, %v), want fast-model", spec, ok)
	}
	if spec, ok := p.GetModel("text", boolPtr(false)); !ok || spec.ID != "fast-model" {
		t.Fatalf("GetModel(text, false) = (%v, %v), want fast-model", spec, ok)
	}
	if spec, ok := p.GetModel("text", boolPtr(true)); !ok || spec.ID != "think-model" {
		t.Fatalf("GetModel(text, true) = (%v, %v), want think-model", spec, ok)
	}
	if !p.Supports("coding", nil) || !p.Supports("coding", boolPtr(true)) {
		t.Fatalf("expected coding to support nil and true reasoning")
	}
	if p.Supports("coding", boolPtr(false)) {
		t.Fatalf("expected coding not to support reasoning=false")
	}
	if p.Supports("vision", nil) {
		t.Fatalf("expected missing task type not to be supported")
	}
	if spec, ok := p.GetModel("empty-id", nil); !ok || spec.ID != "valid-model" {
		t.Fatalf("expected empty ID model to be skipped, got (%v, %v)", spec, ok)
	}

	_, err = p.Execute(context.Background(), "hi", nil, nil, "coding", "text", boolPtr(false))
	if err == nil {
		t.Fatalf("expected Execute to fail when no model matches reasoning preference")
	}
}

func TestOpenAIExecuteShapingAndDefaults(t *testing.T) {
	var gotAuth string
	var gotStaticHeader string
	var gotPayload map[string]interface{}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotStaticHeader = r.Header.Get("X-Custom-Source")
		if err := json.NewDecoder(r.Body).Decode(&gotPayload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"id":      "req-1",
			"model":   "think-model",
			"created": 1700000000,
			"choices": []interface{}{
				map[string]interface{}{
					"message": map[string]interface{}{
						"content": "```json\n{\"ok\":true}\n```",
					},
				},
			},
			"usage": map[string]interface{}{
				"completion_tokens": 12,
				"total_tokens":      30,
			},
		})
	}))
	defer srv.Close()

	cfg := baseTestConfig("openai", srv.URL)
	cfg.Name = "custom-relay"
	cfg.APIKeys = []string{"secret-1"}
	cfg.Headers = map[string]string{
		"X-Custom-Source": "unit-test",
		"Authorization":   "should-be-overridden",
	}
	cfg.DefaultParams = map[string]interface{}{
		"model":           "wrong-model",
		"messages":        "wrong-messages",
		"response_format": map[string]interface{}{"type": "text"},
		"temperature":     0.4,
		"max_tokens":      500,
		"extra":           map[string]interface{}{"nested": true},
	}

	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}

	res, err := p.Execute(context.Background(), "hello world", intPtr(120), nil, "text", "json", boolPtr(true))
	if err != nil {
		t.Fatalf("Execute error: %v", err)
	}

	if gotAuth != "Bearer secret-1" {
		t.Errorf("Authorization header = %q, want %q", gotAuth, "Bearer secret-1")
	}
	if gotStaticHeader != "unit-test" {
		t.Errorf("X-Custom-Source header = %q, want %q", gotStaticHeader, "unit-test")
	}
	if gotPayload["model"] != "think-model" {
		t.Errorf("payload.model = %v, want think-model", gotPayload["model"])
	}
	if gotPayload["temperature"] != 0.4 {
		t.Errorf("payload.temperature = %v, want 0.4", gotPayload["temperature"])
	}
	if gotPayload["max_tokens"] != float64(120) {
		t.Errorf("payload.max_tokens = %v, want 120 (explicit maxToken must override default)", gotPayload["max_tokens"])
	}
	rf, _ := gotPayload["response_format"].(map[string]interface{})
	if rf["type"] != "json_object" {
		t.Errorf("payload.response_format = %v, want type=json_object", gotPayload["response_format"])
	}
	msgs, ok := gotPayload["messages"].([]interface{})
	if !ok || len(msgs) != 1 {
		t.Fatalf("payload.messages = %#v, want 1 message", gotPayload["messages"])
	}

	// Verify content is returned raw without stripping backticks.
	wantContent := "```json\n{\"ok\":true}\n```"
	if res["content"] != wantContent {
		t.Errorf("res.content = %q, want %q", res["content"], wantContent)
	}
	if res["provider"] != "custom-relay" {
		t.Errorf("res.provider = %q, want %q", res["provider"], "custom-relay")
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 12 || usage["total_tokens"] != 30 {
		t.Errorf("unexpected usage: %#v", usage)
	}

	// Second call with maxToken=nil should preserve default max_tokens.
	if _, err := p.Execute(context.Background(), "hello again", nil, nil, "text", "text", nil); err != nil {
		t.Fatalf("second Execute error: %v", err)
	}
	if gotPayload["max_tokens"] != float64(500) {
		t.Errorf("payload.max_tokens = %v, want default 500 when maxToken is nil", gotPayload["max_tokens"])
	}
}

func TestExplicitHeaderPreservesEmptyPrefix(t *testing.T) {
	var gotKey string
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("X-API-Key")
		gotAuth = r.Header.Get("Authorization")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"choices": []interface{}{
				map[string]interface{}{"message": map[string]interface{}{"content": "ok"}},
			},
		})
	}))
	defer srv.Close()

	cfg := baseTestConfig("openai", srv.URL)
	cfg.APIKeys = []string{"raw-key"}
	cfg.Auth = AuthConfig{Type: "header", Header: "X-API-Key", Prefix: ""}

	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}
	if _, err := p.Execute(context.Background(), "ping", nil, nil, "text", "text", nil); err != nil {
		t.Fatalf("Execute error: %v", err)
	}
	if gotKey != "raw-key" {
		t.Errorf("X-API-Key = %q, want %q", gotKey, "raw-key")
	}
	if gotAuth != "" {
		t.Errorf("Authorization = %q, want empty", gotAuth)
	}
}

func TestAuthNoneKeylessSlot(t *testing.T) {
	var callCount int32
	var gotAuth string
	var gotGoogKey string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotGoogKey = r.Header.Get("x-goog-api-key")
		if atomic.AddInt32(&callCount, 1) == 1 {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []interface{}{
					map[string]interface{}{"message": map[string]interface{}{"content": "local-ok"}},
				},
			})
			return
		}
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte("slow down"))
	}))
	defer srv.Close()

	cfg := baseTestConfig("openai", srv.URL)
	cfg.Auth = AuthConfig{Type: "NONE"}
	cfg.APIKeys = nil
	cfg.RateLimitSeconds = 60

	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider with auth=none error: %v", err)
	}
	if !p.HasSpace() {
		t.Fatalf("expected HasSpace() == true for keyless provider")
	}
	status := p.GetStatus()
	if status["total_keys"] != 1 || status["available_keys"] != 1 {
		t.Fatalf("unexpected status before call: %#v", status)
	}

	res, err := p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil)
	if err != nil {
		t.Fatalf("Execute error: %v", err)
	}
	if res["content"] != "local-ok" {
		t.Errorf("content = %q, want local-ok", res["content"])
	}
	if gotAuth != "" || gotGoogKey != "" {
		t.Errorf("expected no auth headers, got Authorization=%q x-goog-api-key=%q", gotAuth, gotGoogKey)
	}

	// Trigger 429 on keyless slot — should mark the single slot rate-limited.
	if _, err := p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil); err == nil {
		t.Fatalf("expected error on 429 response")
	}
	if p.HasSpace() {
		t.Fatalf("expected HasSpace() == false after 429 on keyless slot")
	}
	status = p.GetStatus()
	if status["rate_limited_keys"] != 1 || status["available_keys"] != 0 {
		t.Fatalf("unexpected status after 429: %#v", status)
	}
}

func TestCohereV2ExecuteFormattingAndUsage(t *testing.T) {
	var gotAuth string
	var gotPayload map[string]interface{}
	var callNum int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		if err := json.NewDecoder(r.Body).Decode(&gotPayload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		callNum++
		if callNum == 1 {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"id":    "coh-1",
				"model": "fast-model",
				"message": map[string]interface{}{
					"content": []interface{}{
						map[string]interface{}{"type": "thinking", "text": "skip-me"},
						map[string]interface{}{"type": "text", "text": "hello "},
						map[string]interface{}{"type": "text", "text": "cohere"},
					},
				},
				"usage": map[string]interface{}{
					"tokens": map[string]interface{}{
						"input_tokens":     10,
						"output_tokens":    5,
						"reasoning_tokens": 3,
					},
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"message": map[string]interface{}{
				"content": "string-content",
			},
		})
	}))
	defer srv.Close()

	cfg := baseTestConfig("cohere_v2", srv.URL)
	cfg.Name = "my-cohere"
	cfg.APIKeys = []string{"coh-key"}
	cfg.DefaultParams = map[string]interface{}{
		"temperature": 0.2,
		"model":       "should-not-win",
	}

	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}

	prompt := []interface{}{
		map[string]string{"role": "system", "content": "Be concise."},
		map[string]interface{}{"role": "user", "content": "   "},
	}
	res, err := p.Execute(context.Background(), prompt, intPtr(64), nil, "text", "json", nil)
	if err != nil {
		t.Fatalf("Execute error: %v", err)
	}
	if gotAuth != "Bearer coh-key" {
		t.Errorf("Authorization = %q, want Bearer coh-key", gotAuth)
	}
	if gotPayload["model"] != "fast-model" || gotPayload["temperature"] != 0.2 || gotPayload["max_tokens"] != float64(64) {
		t.Errorf("unexpected payload fields: %#v", gotPayload)
	}
	rf, _ := gotPayload["response_format"].(map[string]interface{})
	if rf["type"] != "json_object" {
		t.Errorf("response_format = %#v, want type=json_object", rf)
	}
	msgs := gotPayload["messages"].([]interface{})
	if len(msgs) != 2 {
		t.Fatalf("expected 2 messages (empty dropped, synthetic user added), got %#v", msgs)
	}
	if msgs[1].(map[string]interface{})["role"] != "user" {
		t.Errorf("expected appended user turn, got %#v", msgs[1])
	}
	if res["content"] != "hello cohere" {
		t.Errorf("content = %q, want hello cohere", res["content"])
	}
	if res["provider"] != "my-cohere" {
		t.Errorf("provider = %q, want my-cohere", res["provider"])
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 5 || usage["total_tokens"] != 18 {
		t.Errorf("unexpected usage: %#v", usage)
	}

	res2, err := p.Execute(context.Background(), []interface{}{map[string]string{"role": "user", "content": "   "}}, nil, nil, "text", "text", nil)
	if err != nil {
		t.Fatalf("second Execute error: %v", err)
	}
	if res2["content"] != "string-content" {
		t.Errorf("content = %q, want string-content", res2["content"])
	}
	msgs2 := gotPayload["messages"].([]interface{})
	if len(msgs2) != 1 || msgs2[0].(map[string]interface{})["content"] != "Please proceed." {
		t.Errorf("expected fallback user turn, got %#v", msgs2)
	}
}

func TestGeminiInteractionsExecuteFormattingAndUsage(t *testing.T) {
	var gotKey string
	var gotAuth string
	var gotPayload map[string]interface{}
	var callNum int

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-goog-api-key")
		gotAuth = r.Header.Get("Authorization")
		if err := json.NewDecoder(r.Body).Decode(&gotPayload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		callNum++
		if callNum == 1 {
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"id":          "gem-1",
				"model":       "fast-model",
				"output_text": "direct-output",
				"usage": map[string]interface{}{
					"output_tokens": 9,
					"total_tokens":  25,
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"steps": []interface{}{
				map[string]interface{}{
					"type": "thought",
					"content": []interface{}{
						map[string]interface{}{"text": "ignore-thought"},
					},
				},
				map[string]interface{}{
					"type": "model_output",
					"content": []interface{}{
						map[string]interface{}{"text": "step-"},
						map[string]interface{}{"text": "output"},
					},
				},
			},
			"usage": map[string]interface{}{
				"output_tokens": 4,
				"total_tokens":  11,
			},
		})
	}))
	defer srv.Close()

	cfg := baseTestConfig("gemini_interactions", srv.URL)
	cfg.Name = "my-gemini"
	cfg.APIKeys = []string{"g-key-1"}
	cfg.DefaultParams = map[string]interface{}{
		"model":           "wrong",
		"input":           "wrong",
		"response_format": map[string]interface{}{"mime_type": "text/plain"},
		"safety_level":    "standard",
	}

	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}

	prompt := []interface{}{
		map[string]string{"role": "system", "content": "Rule 1"},
		map[string]interface{}{"role": "user", "content": "Hello"},
	}
	res, err := p.Execute(context.Background(), prompt, intPtr(150), nil, "text", "json", nil)
	if err != nil {
		t.Fatalf("Execute error: %v", err)
	}
	if gotKey != "g-key-1" {
		t.Errorf("x-goog-api-key = %q, want g-key-1", gotKey)
	}
	if gotAuth != "" {
		t.Errorf("Authorization = %q, want empty", gotAuth)
	}
	if gotPayload["model"] != "fast-model" || gotPayload["safety_level"] != "standard" {
		t.Errorf("unexpected payload: %#v", gotPayload)
	}
	wantInput := "SYSTEM: Rule 1\n\nUSER: Hello\n\n[CRITICAL: Keep your response under 150 tokens/words.]"
	if gotPayload["input"] != wantInput {
		t.Errorf("input = %q, want %q", gotPayload["input"], wantInput)
	}
	rf, _ := gotPayload["response_format"].(map[string]interface{})
	if rf["mime_type"] != "application/json" {
		t.Errorf("response_format = %#v, want mime_type=application/json", rf)
	}
	if res["content"] != "direct-output" || res["provider"] != "my-gemini" {
		t.Errorf("unexpected result: %#v", res)
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 9 || usage["total_tokens"] != 25 {
		t.Errorf("unexpected usage: %#v", usage)
	}

	res2, err := p.Execute(context.Background(), "plain string", nil, nil, "text", "text", nil)
	if err != nil {
		t.Fatalf("second Execute error: %v", err)
	}
	if gotPayload["input"] != "plain string" {
		t.Errorf("input = %q, want plain string", gotPayload["input"])
	}
	if res2["content"] != "step-output" {
		t.Errorf("content = %q, want step-output", res2["content"])
	}
}

func TestErrorRulesLongBackoffKeywordAnd429Rotation(t *testing.T) {
	t.Run("402 long backoff skips sleep and rotates", func(t *testing.T) {
		var calls int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if atomic.AddInt32(&calls, 1) == 1 {
				w.WriteHeader(http.StatusPaymentRequired)
				_, _ = w.Write([]byte("insufficient balance"))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []interface{}{
					map[string]interface{}{"message": map[string]interface{}{"content": "rotated-ok"}},
				},
			})
		}))
		defer srv.Close()

		cfg := baseTestConfig("openai", srv.URL)
		cfg.RetryDelaySeconds = 10 // Must be skipped because backoff >= 5m.
		cfg.ErrorRules = []ErrorRule{
			{Status: 402, Keywords: []string{"credit exhausted"}, BackoffSeconds: 86400},
		}
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider error: %v", err)
		}

		start := time.Now()
		res, err := p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("Execute error: %v", err)
		}
		if res["content"] != "rotated-ok" {
			t.Errorf("content = %q, want rotated-ok", res["content"])
		}
		if elapsed > 500*time.Millisecond {
			t.Errorf("expected long backoff to skip retryDelay sleep, took %v", elapsed)
		}
		if p.GetStatus()["rate_limited_keys"] != 1 {
			t.Errorf("expected 1 rate-limited key, got %#v", p.GetStatus())
		}
	})

	t.Run("keyword match case-insensitive rotates without status match", func(t *testing.T) {
		var calls int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if atomic.AddInt32(&calls, 1) == 1 {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte("ACCOUNT CREDIT EXHAUSTED"))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []interface{}{
					map[string]interface{}{"message": map[string]interface{}{"content": "after-kw"}},
				},
			})
		}))
		defer srv.Close()

		cfg := baseTestConfig("openai", srv.URL)
		cfg.RetryDelaySeconds = 10
		cfg.ErrorRules = []ErrorRule{
			{Status: 402, Keywords: []string{"credit exhausted"}, BackoffSeconds: 3600},
		}
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider error: %v", err)
		}

		res, err := p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil)
		if err != nil {
			t.Fatalf("Execute error: %v", err)
		}
		if res["content"] != "after-kw" {
			t.Errorf("content = %q, want after-kw", res["content"])
		}
	})

	t.Run("429 default backoff rotates across keys", func(t *testing.T) {
		var auths []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			auths = append(auths, r.Header.Get("Authorization"))
			if len(auths) == 1 {
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte("rate limited"))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]interface{}{
				"choices": []interface{}{
					map[string]interface{}{"message": map[string]interface{}{"content": "second-key-ok"}},
				},
			})
		}))
		defer srv.Close()

		cfg := baseTestConfig("openai", srv.URL)
		cfg.RetryDelaySeconds = 1
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider error: %v", err)
		}

		res, err := p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil)
		if err != nil {
			t.Fatalf("Execute error: %v", err)
		}
		if res["content"] != "second-key-ok" {
			t.Errorf("content = %q, want second-key-ok", res["content"])
		}
		if len(auths) != 2 || auths[0] == auths[1] {
			t.Errorf("expected rotation across 2 distinct keys, got %v", auths)
		}
	})

	t.Run("non-matching error surfaces immediately", func(t *testing.T) {
		var calls int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			atomic.AddInt32(&calls, 1)
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte("malformed request"))
		}))
		defer srv.Close()

		cfg := baseTestConfig("openai", srv.URL)
		p, err := NewProvider(cfg)
		if err != nil {
			t.Fatalf("NewProvider error: %v", err)
		}

		_, err = p.Execute(context.Background(), "hi", nil, nil, "text", "text", nil)
		if err == nil || !strings.Contains(err.Error(), "malformed request") {
			t.Fatalf("expected immediate malformed request error, got %v", err)
		}
		if atomic.LoadInt32(&calls) != 1 {
			t.Errorf("expected 1 attempt without retry, got %d", calls)
		}
	})
}

func TestContextCancelledSleepReturnsPromptly(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte("too many requests"))
	}))
	defer srv.Close()

	cfg := baseTestConfig("openai", srv.URL)
	cfg.RetryDelaySeconds = 10
	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()

	start := time.Now()
	_, err = p.Execute(ctx, "hi", nil, nil, "text", "text", nil)
	elapsed := time.Since(start)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if elapsed > 500*time.Millisecond {
		t.Errorf("expected prompt cancellation, took %v", elapsed)
	}
}

func TestConcurrencySlots(t *testing.T) {
	cfg := baseTestConfig("openai", "https://example.invalid")
	cfg.MaxConcurrency = 2
	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatalf("NewProvider error: %v", err)
	}

	if !p.AcquireSlot() || !p.AcquireSlot() {
		t.Fatalf("expected first 2 AcquireSlot calls to succeed")
	}
	if p.AcquireSlot() {
		t.Fatalf("expected 3rd AcquireSlot call to fail at max concurrency")
	}
	if p.HasSpace() {
		t.Fatalf("expected HasSpace() == false when saturated")
	}
	p.ReleaseSlot()
	if !p.HasSpace() {
		t.Fatalf("expected HasSpace() == true after ReleaseSlot")
	}
	status := p.GetStatus()
	if status["active_requests"] != 1 || status["max_concurrency"] != 2 {
		t.Errorf("unexpected status: %#v", status)
	}
}
