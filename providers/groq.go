package providers

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// GroqProvider calls the Groq API (OpenAI-compatible format).
type GroqProvider struct {
	*BaseProvider
}

// NewGroqProvider creates a Groq provider from the given config.
// slotsPerKey: number of concurrent requests allowed per API key.
func NewGroqProvider(config ProviderConfig, slotsPerKey int) *GroqProvider {
	base := NewBaseProvider(
		"groq",
		config,
		map[string]string{
			"text":   "llama-3.3-70b-versatile",
			"coding": "openai/gpt-oss-120b",
		},
		slotsPerKey*len(config.APIKeys), // total max concurrency
		"name",
	)
	return &GroqProvider{BaseProvider: base}
}

// Execute sends the prompt to Groq and returns a standard result map.
func (g *GroqProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(g.keys) == 0 {
		return nil, fmt.Errorf("groq: no API keys configured")
	}

	model := g.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	// Try each available key until all are exhausted or rate-limited
	for len(tried) < len(g.keys) {
		keyIdx, apiKey := g.GetNextAvailableKey()

		// If all keys are currently rate-limited, wait a moment and retry once
		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = g.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

		// Build the request payload
		messages := normalizeMessages(prompt)
		payload := map[string]interface{}{
			"model":    model,
			"messages": messages,
		}
		if responseType == "json" {
			payload["response_format"] = map[string]string{"type": "json_object"}
		}
		if maxToken != nil {
			payload["max_tokens"] = *maxToken
		}

		var result map[string]interface{}
		start := time.Now()
		statusCode, err := PostJSON(ctx,
			"https://api.groq.com/openai/v1/chat/completions",
			map[string]string{"Authorization": "Bearer " + apiKey},
			payload,
			&result,
		)
		elapsed := time.Since(start).Seconds()

		if err != nil {
			if statusCode == 429 {
				// Rate-limited — mark key and try another
				lastErr = err
				g.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err // Surface genuine errors immediately
		}

		return buildOpenAIResult(result, responseType, "groq", elapsed), nil
	}

	return nil, fmt.Errorf("groq: all %d key(s) rate-limited — last error: %w", len(g.keys), lastErr)
}

// GetStatus implements Provider and delegates to BaseProvider.
func (g *GroqProvider) GetStatus() map[string]interface{} {
	return g.BaseProvider.GetStatus()
}

// HasSpace implements Provider and delegates to BaseProvider.
func (g *GroqProvider) HasSpace() bool {
	return g.BaseProvider.HasSpace()
}

// SupportsTaskType implements Provider and delegates to BaseProvider.
func (g *GroqProvider) SupportsTaskType(t string) bool {
	return g.BaseProvider.SupportsTaskType(t)
}

// AcquireSlot implements Provider and delegates to BaseProvider.
func (g *GroqProvider) AcquireSlot() bool {
	return g.BaseProvider.AcquireSlot()
}

// ReleaseSlot implements Provider and delegates to BaseProvider.
func (g *GroqProvider) ReleaseSlot() {
	g.BaseProvider.ReleaseSlot()
}

// Name implements Provider and delegates to BaseProvider.
func (g *GroqProvider) Name() string {
	return g.BaseProvider.Name()
}

// --- Shared Helpers ---

// normalizeMessages converts prompt (string or []interface{}) to the OpenAI messages format.
func normalizeMessages(prompt interface{}) []interface{} {
	switch v := prompt.(type) {
	case []interface{}:
		return v // already in message array format
	case string:
		return []interface{}{
			map[string]string{"role": "user", "content": v},
		}
	default:
		return []interface{}{
			map[string]interface{}{"role": "user", "content": v},
		}
	}
}

// buildOpenAIResult extracts the standard fields from an OpenAI-compatible chat completion response.
func buildOpenAIResult(data map[string]interface{}, responseType, providerName string, completionTime float64) map[string]interface{} {
	content := ""

	if choices, ok := data["choices"].([]interface{}); ok && len(choices) > 0 {
		if choice, ok := choices[0].(map[string]interface{}); ok {
			if message, ok := choice["message"].(map[string]interface{}); ok {
				if c, ok := message["content"].(string); ok {
					content = c
				}
			}
		}
	}

	// Strip markdown code fences that some models wrap JSON in
	content = strings.ReplaceAll(content, "```json", "")
	content = strings.ReplaceAll(content, "```", "")

	return map[string]interface{}{
		"id":       safeString(data, "id"),
		"content":  content,
		"model":    safeString(data, "model"),
		"created":  data["created"],
		"usage":    NormalizeUsage(data["usage"], completionTime),
		"res_type": responseType,
		"provider": providerName,
	}
}

// safeString returns a string value from a map, or "" if missing or wrong type.
func safeString(m map[string]interface{}, key string) string {
	if v, ok := m[key]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}
