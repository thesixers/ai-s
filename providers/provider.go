package providers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ModelEntry represents a single model option from configuration.
type ModelEntry struct {
	Name string
	ID   string
}

// ProviderConfig represents configuration for a specific provider.
type ProviderConfig struct {
	Models  map[string][]ModelEntry
	APIKeys []string
}

// Provider defines the interface that all LLM backends must implement.
type Provider interface {
	Name() string
	HasSpace() bool
	SupportsTaskType(taskType string) bool
	Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error)
	GetStatus() map[string]interface{}
	AcquireSlot() bool
	ReleaseSlot()
}

// BaseProvider handles key rotation, concurrency limits, and rate limit backoffs.
type BaseProvider struct {
	name                string
	keys                []string
	maxConcurrency      int
	activeRequests      int32    // atomic counter of running requests
	keyIndex            uint32   // atomic index for round-robin rotation
	rateLimitedMap      sync.Map // keyIndex (int) -> time.Time (rate limited until)
	models              map[string]string // taskType -> modelName
	configuredTaskTypes map[string]bool   // task types explicitly set in ai.json (not just defaults)
}

// NewBaseProvider initializes base concurrency limits, model name mappings, and key rotation.
func NewBaseProvider(name string, config ProviderConfig, defaults map[string]string, maxConcurrency int, preferField string) *BaseProvider {
	models := make(map[string]string)
	configuredTaskTypes := make(map[string]bool)
	for _, t := range []string{"text", "coding"} {
		models[t] = defaults[t] // default fallback
		if list, ok := config.Models[t]; ok && len(list) > 0 {
			val := ""
			if preferField == "id" {
				val = list[0].ID
				if val == "" {
					val = list[0].Name
				}
			} else {
				val = list[0].Name
				if val == "" {
					val = list[0].ID
				}
			}
			if val != "" {
				models[t] = val
				configuredTaskTypes[t] = true // explicitly set from ai.json
			}
		}
	}

	return &BaseProvider{
		name:                name,
		keys:                config.APIKeys,
		maxConcurrency:      maxConcurrency,
		models:              models,
		configuredTaskTypes: configuredTaskTypes,
	}
}

// Name returns the provider name.
func (p *BaseProvider) Name() string {
	return p.name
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

// GetNextAvailableKey picks the next available key index using round-robin and rate-limit checks.
func (p *BaseProvider) GetNextAvailableKey() (int, string) {
	n := len(p.keys)
	if n == 0 {
		return -1, ""
	}

	now := time.Now()
	for offset := 0; offset < n; offset++ {
		// Atomic round-robin index lookup
		idx := int(atomic.AddUint32(&p.keyIndex, 1) % uint32(n))
		
		// Check rate-limit expiration
		if val, ok := p.rateLimitedMap.Load(idx); ok {
			until := val.(time.Time)
			if now.Before(until) {
				continue
			}
		}
		return idx, p.keys[idx]
	}
	return -1, ""
}

// MarkRateLimited sets a backoff duration for a specific key index.
func (p *BaseProvider) MarkRateLimited(idx int, backoff time.Duration) {
	p.rateLimitedMap.Store(idx, time.Now().Add(backoff))
}

// HasSpace checks if provider has free concurrency slots and at least one non-rate-limited key.
func (p *BaseProvider) HasSpace() bool {
	active := atomic.LoadInt32(&p.activeRequests)
	if active >= int32(p.maxConcurrency) {
		return false
	}

	n := len(p.keys)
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
		return true // Found at least one available key
	}
	return false
}

// GetStatus returns metadata regarding active concurrency and keys.
func (p *BaseProvider) GetStatus() map[string]interface{} {
	n := len(p.keys)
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
		"active_requests":   int(atomic.LoadInt32(&p.activeRequests)),
		"max_concurrency":   p.maxConcurrency,
		"has_space":         p.HasSpace(),
		"total_keys":        n,
		"rate_limited_keys": rateLimitedCount,
		"available_keys":    n - rateLimitedCount,
	}
}

// GetModel gets the resolved model name for the task type.
func (p *BaseProvider) GetModel(taskType string) string {
	if name, ok := p.models[taskType]; ok {
		return name
	}
	return p.models["text"]
}

// SupportsTaskType returns true if a model was explicitly configured for this task type in ai.json.
// This is used by the scheduler to avoid routing jobs to providers that only have a hardcoded fallback.
func (p *BaseProvider) SupportsTaskType(taskType string) bool {
	_, ok := p.configuredTaskTypes[taskType]
	return ok
}

// Client is a shared, reuseable HTTP client with connection pooling enabled.
var Client = &http.Client{
	Timeout: 30 * time.Second,
}

// PostJSON performs a JSON POST request, sets headers, and decodes the response.
func PostJSON(ctx context.Context, url string, headers map[string]string, payload interface{}, target interface{}) (int, error) {
	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return 0, fmt.Errorf("failed to marshal request payload: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewBuffer(bodyBytes))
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

	if resp.StatusCode >= 400 && resp.StatusCode != 429 && resp.StatusCode != 402 {
		// General API errors get surfaced with their response bodies
		return resp.StatusCode, fmt.Errorf("API Error (Status %d): %s", resp.StatusCode, string(respBody))
	}

	// If the status is 429 or 402, we don't try to parse standard responses, 
	// we just pass it to the caller so they can trigger backoffs with the body info
	if resp.StatusCode == 429 || resp.StatusCode == 402 {
		return resp.StatusCode, fmt.Errorf("Rate limit or Credit exceeded (%d): %s", resp.StatusCode, string(respBody))
	}

	if err := json.Unmarshal(respBody, target); err != nil {
		return resp.StatusCode, fmt.Errorf("failed to unmarshal response payload: %w. Raw body: %s", err, string(respBody))
	}

	return resp.StatusCode, nil
}

// stripOuterCodeFence removes a leading ```json or ``` fence and its matching
// closing ``` ONLY when the content starts with one. This preserves any code
// blocks that appear inside the response body.
func stripOuterCodeFence(content string) string {
	trimmed := strings.TrimSpace(content)

	// Determine which opening fence is present (prefer the more specific one).
	var after string
	switch {
	case strings.HasPrefix(trimmed, "```json"):
		after = strings.TrimPrefix(trimmed, "```json")
	case strings.HasPrefix(trimmed, "```"):
		after = strings.TrimPrefix(trimmed, "```")
	default:
		// No outer fence – return as-is.
		return content
	}

	// Strip the optional language specifier / newline right after the opening fence.
	after = strings.TrimLeft(after, " \t")
	if strings.HasPrefix(after, "\n") {
		after = after[1:]
	}

	// Remove the closing fence only if it is the final non-whitespace token.
	after = strings.TrimSpace(after)
	if strings.HasSuffix(after, "```") {
		after = strings.TrimSpace(after[:len(after)-3])
	}

	return after
}
