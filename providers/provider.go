package providers

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	driverOpenAI             = "openai"
	driverCohereV2           = "cohere_v2"
	driverGeminiInteractions = "gemini_interactions"

	defaultTimeoutSeconds    = 30
	defaultRateLimitSeconds  = 60
	defaultRetryDelaySeconds = 2

	longBackoffThreshold = 5 * time.Minute
)

var supportedDrivers = []string{
	driverOpenAI,
	driverCohereV2,
	driverGeminiInteractions,
}

// AuthConfig controls how authentication headers are attached to provider requests.
type AuthConfig struct {
	Type   string `json:"type,omitempty"`   // "header" (default) or "none"
	Header string `json:"header,omitempty"` // e.g. "Authorization", "x-goog-api-key"
	Prefix string `json:"prefix,omitempty"` // e.g. "Bearer ", ""
}

// ErrorRule defines a custom backoff rule matched by HTTP status or error body keywords.
type ErrorRule struct {
	Status         int      `json:"status,omitempty"`
	Keywords       []string `json:"keywords,omitempty"`
	BackoffSeconds int      `json:"backoff_seconds"`
}

// ModelSpec describes a single configured model for a task type.
type ModelSpec struct {
	ID               string   `json:"id"`
	Reasoning        bool     `json:"reasoning"`
	ContextLength    int      `json:"context_length,omitempty"`
	InputModalities  []string `json:"input_modalities,omitempty"`
	OutputModalities []string `json:"output_modalities,omitempty"`
	Tools            *bool    `json:"tools,omitempty"`
	JSONMode         *bool    `json:"json_mode,omitempty"`
}

// ProviderConfig holds the complete configuration for a single provider instance.
type ProviderConfig struct {
	Name              string                 `json:"-"`
	Enabled           *bool                  `json:"enabled,omitempty"`
	Driver            string                 `json:"driver"`
	Endpoint          string                 `json:"endpoint"`
	Auth              AuthConfig             `json:"auth,omitempty"`
	Headers           map[string]string      `json:"headers,omitempty"`
	MaxConcurrency    int                    `json:"max_concurrency"`
	Weight            float64                `json:"weight"`
	TimeoutSeconds    int                    `json:"timeout_seconds,omitempty"`
	RateLimitSeconds  int                    `json:"rate_limit_seconds,omitempty"`
	RetryDelaySeconds int                    `json:"retry_delay_seconds,omitempty"`
	DefaultParams     map[string]interface{} `json:"default_params,omitempty"`
	ErrorRules        []ErrorRule            `json:"error_rules,omitempty"`
	Models            map[string][]ModelSpec `json:"models"`
	APIKeys           []string               `json:"-"`
}

// ErrStreamInterrupted wraps an upstream error that occurred after at least one
// text chunk was already emitted to the caller, signaling that failover must not retry.
var ErrStreamInterrupted = errors.New("stream interrupted after output started")

// errStreamClientAbort marks a failure caused by the downstream callback (e.g. client disconnect)
// so retry loops stop immediately without penalizing the provider key.
var errStreamClientAbort = errors.New("stream consumer aborted")

// StreamMeta identifies the provider and resolved model for an active stream attempt.
type StreamMeta struct {
	Provider string
	Model    string
}

// Provider defines the interface that all LLM backends must implement.
type Provider interface {
	Name() string
	Weight() float64
	Timeout() time.Duration
	HasSpace() bool
	Supports(taskType string, reasoning *bool) bool
	Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool) (map[string]interface{}, error)
	ExecuteStream(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool, onStart func(StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error)
	GetStatus() map[string]interface{}
	AcquireSlot() bool
	ReleaseSlot()
}

// SupportedDrivers returns a copy of the supported protocol driver identifiers.
func SupportedDrivers() []string {
	out := make([]string, len(supportedDrivers))
	copy(out, supportedDrivers)
	return out
}

// IsValidDriver reports whether driver is a supported protocol driver name.
func IsValidDriver(driver string) bool {
	switch driver {
	case driverOpenAI, driverCohereV2, driverGeminiInteractions:
		return true
	default:
		return false
	}
}

// NewProvider constructs a Provider implementation based on cfg.Driver.
func NewProvider(cfg ProviderConfig) (Provider, error) {
	switch cfg.Driver {
	case driverOpenAI:
		return NewOpenAIProvider(cfg)
	case driverCohereV2:
		return NewCohereV2Provider(cfg)
	case driverGeminiInteractions:
		return NewGeminiInteractionsProvider(cfg)
	default:
		return nil, fmt.Errorf("unsupported driver %q (supported: %s)", cfg.Driver, strings.Join(supportedDrivers, ", "))
	}
}

type compiledErrorRule struct {
	status   int
	keywords []string
	backoff  time.Duration
}

// BaseProvider handles validation, auth headers, key rotation, concurrency limits, and backoffs.
type BaseProvider struct {
	name             string
	driver           string
	endpoint         string
	auth             AuthConfig
	headers          map[string]string
	keys             []string
	maxConcurrency   int
	weight           float64
	timeout          time.Duration
	rateLimitBackoff time.Duration
	retryDelay       time.Duration
	defaultParams    map[string]interface{}
	errorRules       []compiledErrorRule
	models           map[string][]ModelSpec

	activeRequests int32    // atomic counter of running requests
	keyIndex       uint32   // atomic index for round-robin rotation
	rateLimitedMap sync.Map // keyIndex (int) -> time.Time (rate limited until)
}

// NewBaseProvider validates cfg and initializes shared provider runtime state.
func NewBaseProvider(cfg ProviderConfig) (*BaseProvider, error) {
	if !IsValidDriver(cfg.Driver) {
		return nil, fmt.Errorf("invalid or empty driver %q (supported: %s)", cfg.Driver, strings.Join(supportedDrivers, ", "))
	}
	endpoint := strings.TrimSpace(cfg.Endpoint)
	if endpoint == "" {
		return nil, fmt.Errorf("provider %q: endpoint is required", cfg.Name)
	}
	if cfg.MaxConcurrency <= 0 {
		return nil, fmt.Errorf("provider %q: max_concurrency must be > 0", cfg.Name)
	}
	if cfg.Weight < 0 || math.IsNaN(cfg.Weight) || math.IsInf(cfg.Weight, 0) {
		return nil, fmt.Errorf("provider %q: weight must be a finite number >= 0", cfg.Name)
	}

	authType := strings.ToLower(strings.TrimSpace(cfg.Auth.Type))
	if authType == "" {
		authType = "header"
	}
	if authType != "header" && authType != "none" {
		return nil, fmt.Errorf("provider %q: unsupported auth type %q", cfg.Name, cfg.Auth.Type)
	}

	auth := AuthConfig{
		Type:   authType,
		Header: strings.TrimSpace(cfg.Auth.Header),
		Prefix: cfg.Auth.Prefix,
	}
	if auth.Type == "header" {
		if len(cfg.APIKeys) == 0 {
			return nil, fmt.Errorf("provider %q: at least one API key is required when auth type is %q", cfg.Name, auth.Type)
		}
		if auth.Header == "" {
			switch cfg.Driver {
			case driverGeminiInteractions:
				auth.Header = "x-goog-api-key"
				auth.Prefix = ""
			default:
				auth.Header = "Authorization"
				auth.Prefix = "Bearer "
			}
		}
	}

	timeoutSec := cfg.TimeoutSeconds
	if timeoutSec <= 0 {
		timeoutSec = defaultTimeoutSeconds
	}
	rateLimitSec := cfg.RateLimitSeconds
	if rateLimitSec <= 0 {
		rateLimitSec = defaultRateLimitSeconds
	}
	retryDelaySec := cfg.RetryDelaySeconds
	if retryDelaySec <= 0 {
		retryDelaySec = defaultRetryDelaySeconds
	}

	var keys []string
	if len(cfg.APIKeys) > 0 {
		keys = make([]string, len(cfg.APIKeys))
		copy(keys, cfg.APIKeys)
	}

	headers := make(map[string]string, len(cfg.Headers))
	for k, v := range cfg.Headers {
		headers[k] = v
	}

	models := make(map[string][]ModelSpec, len(cfg.Models))
	for task, specs := range cfg.Models {
		copied := make([]ModelSpec, len(specs))
		for i, s := range specs {
			specCopy := s
			if len(s.InputModalities) > 0 {
				specCopy.InputModalities = append([]string(nil), s.InputModalities...)
			}
			if len(s.OutputModalities) > 0 {
				specCopy.OutputModalities = append([]string(nil), s.OutputModalities...)
			}
			if s.Tools != nil {
				v := *s.Tools
				specCopy.Tools = &v
			}
			if s.JSONMode != nil {
				v := *s.JSONMode
				specCopy.JSONMode = &v
			}
			copied[i] = specCopy
		}
		models[task] = copied
	}

	rateLimitBackoff := time.Duration(rateLimitSec) * time.Second
	errorRules := make([]compiledErrorRule, 0, len(cfg.ErrorRules))
	for _, r := range cfg.ErrorRules {
		kws := make([]string, 0, len(r.Keywords))
		for _, kw := range r.Keywords {
			if trimmed := strings.ToLower(strings.TrimSpace(kw)); trimmed != "" {
				kws = append(kws, trimmed)
			}
		}
		backoff := time.Duration(r.BackoffSeconds) * time.Second
		if backoff <= 0 {
			backoff = rateLimitBackoff
		}
		errorRules = append(errorRules, compiledErrorRule{
			status:   r.Status,
			keywords: kws,
			backoff:  backoff,
		})
	}

	return &BaseProvider{
		name:             cfg.Name,
		driver:           cfg.Driver,
		endpoint:         endpoint,
		auth:             auth,
		headers:          headers,
		keys:             keys,
		maxConcurrency:   cfg.MaxConcurrency,
		weight:           cfg.Weight,
		timeout:          time.Duration(timeoutSec) * time.Second,
		rateLimitBackoff: rateLimitBackoff,
		retryDelay:       time.Duration(retryDelaySec) * time.Second,
		defaultParams:    cloneMap(cfg.DefaultParams),
		errorRules:       errorRules,
		models:           models,
	}, nil
}

func (p *BaseProvider) label() string {
	if p.name != "" {
		return p.name
	}
	return p.driver
}

// Name returns the configured provider name.
func (p *BaseProvider) Name() string {
	return p.name
}

// Weight returns the configured routing weight.
func (p *BaseProvider) Weight() float64 {
	return p.weight
}

// Timeout returns the configured request timeout duration.
func (p *BaseProvider) Timeout() time.Duration {
	return p.timeout
}

// AcquireSlot increments activeRequests atomically if under maxConcurrency.
func (p *BaseProvider) AcquireSlot() bool {
	for {
		active := atomic.LoadInt32(&p.activeRequests)
		if active >= int32(p.maxConcurrency) {
			return false
		}
		if atomic.CompareAndSwapInt32(&p.activeRequests, active, active+1) {
			return true
		}
	}
}

// ReleaseSlot decrements activeRequests atomically.
func (p *BaseProvider) ReleaseSlot() {
	atomic.AddInt32(&p.activeRequests, -1)
}

func (p *BaseProvider) keyCount() int {
	if p.auth.Type == "none" {
		return 1
	}
	return len(p.keys)
}

func (p *BaseProvider) keyAt(idx int) string {
	if p.auth.Type == "none" {
		return ""
	}
	return p.keys[idx]
}

// GetNextAvailableKey picks the next available key slot using round-robin and cooldown checks.
func (p *BaseProvider) GetNextAvailableKey() (int, string) {
	n := p.keyCount()
	if n == 0 {
		return -1, ""
	}

	now := time.Now()
	for offset := 0; offset < n; offset++ {
		idx := int(atomic.AddUint32(&p.keyIndex, 1) % uint32(n))
		if val, ok := p.rateLimitedMap.Load(idx); ok {
			until := val.(time.Time)
			if now.Before(until) {
				continue
			}
		}
		return idx, p.keyAt(idx)
	}
	return -1, ""
}

// MarkRateLimited sets a backoff duration for a specific key slot.
func (p *BaseProvider) MarkRateLimited(idx int, backoff time.Duration) {
	p.rateLimitedMap.Store(idx, time.Now().Add(backoff))
}

// HasSpace checks if provider has free concurrency slots and at least one non-rate-limited key slot.
func (p *BaseProvider) HasSpace() bool {
	active := atomic.LoadInt32(&p.activeRequests)
	if active >= int32(p.maxConcurrency) {
		return false
	}

	n := p.keyCount()
	if n == 0 {
		return false
	}

	now := time.Now()
	for idx := 0; idx < n; idx++ {
		if val, ok := p.rateLimitedMap.Load(idx); ok {
			until := val.(time.Time)
			if now.Before(until) {
				continue
			}
		}
		return true
	}
	return false
}

// GetStatus returns metadata regarding active concurrency and key availability.
func (p *BaseProvider) GetStatus() map[string]interface{} {
	n := p.keyCount()
	rateLimitedCount := 0
	now := time.Now()

	for idx := 0; idx < n; idx++ {
		if val, ok := p.rateLimitedMap.Load(idx); ok {
			until := val.(time.Time)
			if now.Before(until) {
				rateLimitedCount++
			}
		}
	}

	return map[string]interface{}{
		"driver":            p.driver,
		"active_requests":   int(atomic.LoadInt32(&p.activeRequests)),
		"max_concurrency":   p.maxConcurrency,
		"has_space":         p.HasSpace(),
		"total_keys":        n,
		"rate_limited_keys": rateLimitedCount,
		"available_keys":    n - rateLimitedCount,
	}
}

// GetModel picks the first model under models[taskType] matching reasoning.
// A nil reasoning selects the first configured model with a non-empty ID.
func (p *BaseProvider) GetModel(taskType string, reasoning *bool) (ModelSpec, bool) {
	list := p.models[taskType]
	for _, spec := range list {
		if spec.ID == "" {
			continue
		}
		if reasoning == nil || spec.Reasoning == *reasoning {
			return spec, true
		}
	}
	return ModelSpec{}, false
}

// Supports reports whether a model is configured for taskType and reasoning preference.
func (p *BaseProvider) Supports(taskType string, reasoning *bool) bool {
	_, ok := p.GetModel(taskType, reasoning)
	return ok
}

func (p *BaseProvider) buildHeaders(apiKey string) map[string]string {
	headers := make(map[string]string, len(p.headers)+1)
	for k, v := range p.headers {
		headers[k] = v
	}
	if p.auth.Type != "none" {
		headers[p.auth.Header] = p.auth.Prefix + apiKey
	}
	return headers
}

func (p *BaseProvider) matchErrorRule(statusCode int, err error) (time.Duration, bool) {
	errLower := strings.ToLower(err.Error())
	for _, rule := range p.errorRules {
		statusMatch := rule.status != 0 && statusCode == rule.status
		keywordMatch := false
		if !statusMatch && len(rule.keywords) > 0 {
			for _, kw := range rule.keywords {
				if strings.Contains(errLower, kw) {
					keywordMatch = true
					break
				}
			}
		}
		if statusMatch || keywordMatch {
			return rule.backoff, true
		}
	}
	if statusCode == http.StatusTooManyRequests {
		return p.rateLimitBackoff, true
	}
	return 0, false
}

func (p *BaseProvider) executeWithKeys(
	ctx context.Context,
	taskType string,
	reasoning *bool,
	call func(ctx context.Context, model string, headers map[string]string) (map[string]interface{}, int, error),
) (map[string]interface{}, error) {
	spec, ok := p.GetModel(taskType, reasoning)
	if !ok {
		return nil, fmt.Errorf("%s: no model configured for task_type=%q (reasoning=%s)", p.label(), taskType, formatReasoningPtr(reasoning))
	}

	totalKeys := p.keyCount()
	if totalKeys == 0 {
		return nil, fmt.Errorf("%s: no API keys configured", p.label())
	}

	tried := make(map[int]bool, totalKeys)
	var lastErr error

	for len(tried) < totalKeys {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		keyIdx, apiKey := p.GetNextAvailableKey()
		if keyIdx == -1 || tried[keyIdx] {
			if err := sleepCtx(ctx, p.retryDelay); err != nil {
				return nil, err
			}
			keyIdx, apiKey = p.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

		headers := p.buildHeaders(apiKey)
		res, statusCode, err := call(ctx, spec.ID, headers)
		if err == nil {
			return res, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}

		backoff, matched := p.matchErrorRule(statusCode, err)
		if !matched {
			return nil, err
		}

		lastErr = err
		p.MarkRateLimited(keyIdx, backoff)
		if backoff >= longBackoffThreshold {
			log.Printf("[%s] key[%d] hit long backoff (%s) — marked unavailable", p.label(), keyIdx, backoff)
			continue
		}
		if len(tried) < totalKeys {
			if sleepErr := sleepCtx(ctx, p.retryDelay); sleepErr != nil {
				return nil, sleepErr
			}
		}
	}

	if lastErr == nil {
		return nil, fmt.Errorf("%s: all %d key(s) currently unavailable", p.label(), totalKeys)
	}
	return nil, fmt.Errorf("%s: all %d key(s) unavailable — last error: %w", p.label(), totalKeys, lastErr)
}

func (p *BaseProvider) executeStreamWithKeys(
	ctx context.Context,
	taskType string,
	reasoning *bool,
	onStart func(StreamMeta) error,
	onDelta func(string) error,
	call func(ctx context.Context, model string, headers map[string]string, emit func(string) error) (map[string]interface{}, int, error),
) (map[string]interface{}, error) {
	spec, ok := p.GetModel(taskType, reasoning)
	if !ok {
		return nil, fmt.Errorf("%s: no model configured for task_type=%q (reasoning=%s)", p.label(), taskType, formatReasoningPtr(reasoning))
	}

	totalKeys := p.keyCount()
	if totalKeys == 0 {
		return nil, fmt.Errorf("%s: no API keys configured", p.label())
	}

	tried := make(map[int]bool, totalKeys)
	var lastErr error

	for len(tried) < totalKeys {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		keyIdx, apiKey := p.GetNextAvailableKey()
		if keyIdx == -1 || tried[keyIdx] {
			if err := sleepCtx(ctx, p.retryDelay); err != nil {
				return nil, err
			}
			keyIdx, apiKey = p.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

		started := false
		emitted := false
		emit := func(text string) error {
			if text == "" {
				return nil
			}
			if !started {
				started = true
				if onStart != nil {
					if err := onStart(StreamMeta{Provider: p.name, Model: spec.ID}); err != nil {
						return fmt.Errorf("%w: %v", errStreamClientAbort, err)
					}
				}
			}
			emitted = true
			if onDelta != nil {
				if err := onDelta(text); err != nil {
					return fmt.Errorf("%w: %v", errStreamClientAbort, err)
				}
			}
			return nil
		}

		headers := p.buildHeaders(apiKey)
		res, statusCode, err := call(ctx, spec.ID, headers, emit)
		if err == nil {
			return res, nil
		}
		if errors.Is(err, errStreamClientAbort) {
			return nil, err
		}
		if ctx.Err() != nil {
			if emitted {
				return nil, fmt.Errorf("%w: %v", ErrStreamInterrupted, ctx.Err())
			}
			return nil, ctx.Err()
		}
		if emitted || started {
			return nil, fmt.Errorf("%w: %v", ErrStreamInterrupted, err)
		}

		backoff, matched := p.matchErrorRule(statusCode, err)
		if !matched {
			return nil, err
		}

		lastErr = err
		p.MarkRateLimited(keyIdx, backoff)
		if backoff >= longBackoffThreshold {
			log.Printf("[%s] key[%d] hit long backoff (%s) — marked unavailable", p.label(), keyIdx, backoff)
			continue
		}
		if len(tried) < totalKeys {
			if sleepErr := sleepCtx(ctx, p.retryDelay); sleepErr != nil {
				return nil, sleepErr
			}
		}
	}

	if lastErr == nil {
		return nil, fmt.Errorf("%s: all %d key(s) currently unavailable", p.label(), totalKeys)
	}
	return nil, fmt.Errorf("%s: all %d key(s) unavailable — last error: %w", p.label(), totalKeys, lastErr)
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func formatReasoningPtr(r *bool) string {
	if r == nil {
		return "any"
	}
	if *r {
		return "true"
	}
	return "false"
}

func cloneMap(src map[string]interface{}) map[string]interface{} {
	dst := make(map[string]interface{}, len(src))
	for k, v := range src {
		dst[k] = cloneValue(v)
	}
	return dst
}

func cloneValue(v interface{}) interface{} {
	switch val := v.(type) {
	case map[string]interface{}:
		return cloneMap(val)
	case []interface{}:
		out := make([]interface{}, len(val))
		for i, item := range val {
			out[i] = cloneValue(item)
		}
		return out
	default:
		return val
	}
}

// Client is a shared, reusable HTTP client with connection pooling enabled.
var Client = &http.Client{
	Timeout: 30 * time.Second,
}

// StreamClient is a shared HTTP client without an overall body timeout so long
// SSE responses aren't cut off mid-generation. Header and idle-chunk timeouts
// are enforced inside PostSSE.
var StreamClient = &http.Client{
	Timeout: 0,
	Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		MaxIdleConns:          100,
		MaxIdleConnsPerHost:   20,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 60 * time.Second,
	},
}

const maxSSEErrorBodyBytes = 64 * 1024

// PostSSE performs a streaming JSON POST request and invokes onEvent for each SSE
// event frame. headerTimeout guards both the initial response-header wait and
// idle pauses between incoming lines without capping total stream duration.
func PostSSE(ctx context.Context, url string, headers map[string]string, payload interface{}, headerTimeout time.Duration, onEvent func(event, data string) error) (int, error) {
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return 0, fmt.Errorf("failed to marshal request payload: %w", err)
	}

	if headerTimeout <= 0 {
		headerTimeout = defaultTimeoutSeconds * time.Second
	}

	reqCtx, cancelReq := context.WithCancel(ctx)
	defer cancelReq()

	var timedOut atomic.Bool
	timer := time.AfterFunc(headerTimeout, func() {
		timedOut.Store(true)
		cancelReq()
	})
	defer timer.Stop()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(bodyBytes))
	if err != nil {
		return 0, fmt.Errorf("failed to create http request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := StreamClient.Do(req)
	if err != nil {
		if timedOut.Load() {
			return 0, fmt.Errorf("stream timed out waiting for response headers after %s", headerTimeout)
		}
		return 0, fmt.Errorf("http stream request failed: %w", err)
	}
	timer.Stop()
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusPaymentRequired {
		respBody, _ := io.ReadAll(io.LimitReader(resp.Body, maxSSEErrorBodyBytes))
		return resp.StatusCode, fmt.Errorf("rate limit or credit exceeded (%d): %s", resp.StatusCode, string(respBody))
	}

	if resp.StatusCode >= 400 {
		respBody, _ := io.ReadAll(io.LimitReader(resp.Body, maxSSEErrorBodyBytes))
		return resp.StatusCode, fmt.Errorf("API error (status %d): %s", resp.StatusCode, string(respBody))
	}

	reader := bufio.NewReader(resp.Body)
	var eventName string
	var dataLines []string

	flushEvent := func() error {
		if len(dataLines) == 0 {
			eventName = ""
			return nil
		}
		data := strings.Join(dataLines, "\n")
		ev := eventName
		eventName = ""
		dataLines = dataLines[:0]
		return onEvent(ev, data)
	}

	for {
		idleTimer := time.AfterFunc(headerTimeout, func() {
			timedOut.Store(true)
			cancelReq()
		})
		line, readErr := reader.ReadString('\n')
		idleTimer.Stop()

		if len(line) > 0 {
			line = strings.TrimRight(line, "\r\n")
			switch {
			case line == "":
				if err := flushEvent(); err != nil {
					return resp.StatusCode, err
				}
			case strings.HasPrefix(line, ":"):
				// SSE comment / keepalive — ignore.
			case strings.HasPrefix(line, "event:"):
				eventName = strings.TrimPrefix(strings.TrimPrefix(line, "event:"), " ")
			case strings.HasPrefix(line, "data:"):
				dataLines = append(dataLines, strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " "))
			}
		}

		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if err := flushEvent(); err != nil {
					return resp.StatusCode, err
				}
				return resp.StatusCode, nil
			}
			if timedOut.Load() {
				return resp.StatusCode, fmt.Errorf("stream idle timeout after %s", headerTimeout)
			}
			if ctx.Err() != nil {
				return resp.StatusCode, ctx.Err()
			}
			return resp.StatusCode, fmt.Errorf("failed reading stream: %w", readErr)
		}
	}
}

// PostJSON performs a JSON POST request, sets headers, and decodes the response.
func PostJSON(ctx context.Context, url string, headers map[string]string, payload interface{}, target interface{}) (int, error) {
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return 0, fmt.Errorf("failed to marshal request payload: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(bodyBytes))
	if err != nil {
		return 0, fmt.Errorf("failed to create http request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := Client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("http request failed: %w", err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return resp.StatusCode, fmt.Errorf("failed to read response body: %w", err)
	}

	if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusPaymentRequired {
		return resp.StatusCode, fmt.Errorf("rate limit or credit exceeded (%d): %s", resp.StatusCode, string(respBody))
	}

	if resp.StatusCode >= 400 {
		return resp.StatusCode, fmt.Errorf("API error (status %d): %s", resp.StatusCode, string(respBody))
	}

	if err := json.Unmarshal(respBody, target); err != nil {
		return resp.StatusCode, fmt.Errorf("failed to unmarshal response payload: %w. Raw body: %s", err, string(respBody))
	}

	return resp.StatusCode, nil
}
