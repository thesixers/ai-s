package providers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// OpenAIProvider calls any OpenAI-compatible chat completions API.
type OpenAIProvider struct {
	*BaseProvider
}

// NewOpenAIProvider constructs an OpenAI-compatible chat completions provider.
func NewOpenAIProvider(cfg ProviderConfig) (*OpenAIProvider, error) {
	base, err := NewBaseProvider(cfg)
	if err != nil {
		return nil, err
	}
	if cfg.Driver != driverOpenAI {
		return nil, fmt.Errorf("provider %q: driver %q does not match %q", cfg.Name, cfg.Driver, driverOpenAI)
	}
	return &OpenAIProvider{BaseProvider: base}, nil
}

// Execute sends the prompt using the OpenAI chat completions protocol and returns a normalized result map.
func (o *OpenAIProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
	return o.executeWithKeys(ctx, taskType, reasoning, func(ctx context.Context, model string, headers map[string]string) (map[string]interface{}, int, error) {
		payload := cloneMap(o.defaultParams)
		payload["model"] = model
		payload["messages"] = normalizeMessages(prompt)
		if responseType == "json" {
			payload["response_format"] = map[string]string{"type": "json_object"}
		}
		if maxToken != nil {
			payload["max_tokens"] = *maxToken
		}

		var result map[string]interface{}
		start := time.Now()
		statusCode, err := PostJSON(ctx, o.endpoint, headers, payload, &result)
		elapsed := time.Since(start).Seconds()
		if err != nil {
			return nil, statusCode, err
		}

		return buildOpenAIResult(result, responseType, o.name, elapsed), statusCode, nil
	})
}

var errOpenAIStreamDone = errors.New("openai stream done")

// ExecuteStream streams text deltas from an OpenAI-compatible SSE chat completions endpoint.
func (o *OpenAIProvider) ExecuteStream(
	ctx context.Context,
	prompt interface{},
	maxToken, minToken *int,
	taskType, responseType string,
	reasoning *bool,
	onStart func(StreamMeta) error,
	onDelta func(string) error,
) (map[string]interface{}, error) {
	return o.executeStreamWithKeys(ctx, taskType, reasoning, onStart, onDelta, func(ctx context.Context, model string, headers map[string]string, emit func(string) error) (map[string]interface{}, int, error) {
		payload := cloneMap(o.defaultParams)
		payload["model"] = model
		payload["messages"] = normalizeMessages(prompt)
		payload["stream"] = true
		if responseType == "json" {
			payload["response_format"] = map[string]string{"type": "json_object"}
		}
		if maxToken != nil {
			payload["max_tokens"] = *maxToken
		}

		var (
			respID    string
			respModel = model
			created   interface{}
			rawUsage  interface{}
		)

		start := time.Now()
		statusCode, err := PostSSE(ctx, o.endpoint, headers, payload, o.timeout, func(event, data string) error {
			trimmed := strings.TrimSpace(data)
			if trimmed == "" {
				return nil
			}
			if trimmed == "[DONE]" {
				return errOpenAIStreamDone
			}

			var chunk map[string]interface{}
			if err := json.Unmarshal([]byte(trimmed), &chunk); err != nil {
				return fmt.Errorf("failed to unmarshal openai stream chunk: %w", err)
			}

			if errObj, ok := chunk["error"].(map[string]interface{}); ok {
				if msg := safeString(errObj, "message"); msg != "" {
					return fmt.Errorf("upstream stream error: %s", msg)
				}
				return fmt.Errorf("upstream stream error: %s", trimmed)
			}

			if id := safeString(chunk, "id"); id != "" {
				respID = id
			}
			if m := safeString(chunk, "model"); m != "" {
				respModel = m
			}
			if c, ok := chunk["created"]; ok && c != nil {
				created = c
			}
			if u, ok := chunk["usage"]; ok && u != nil {
				rawUsage = u
			}

			if choices, ok := chunk["choices"].([]interface{}); ok && len(choices) > 0 {
				if choice, ok := choices[0].(map[string]interface{}); ok {
					if delta, ok := choice["delta"].(map[string]interface{}); ok {
						// Only emit answer text; reasoning/reasoning_content deltas are skipped.
						if text, ok := delta["content"].(string); ok && text != "" {
							return emit(text)
						}
					}
				}
			}
			return nil
		})
		elapsed := time.Since(start).Seconds()
		if err != nil && !errors.Is(err, errOpenAIStreamDone) {
			return nil, statusCode, err
		}

		return map[string]interface{}{
			"id":       respID,
			"model":    respModel,
			"created":  created,
			"usage":    NormalizeUsage(rawUsage, elapsed),
			"res_type": responseType,
			"provider": o.name,
		}, statusCode, nil
	})
}

// normalizeMessages converts prompt (string or []interface{}) to the OpenAI messages format.
func normalizeMessages(prompt interface{}) []interface{} {
	switch v := prompt.(type) {
	case []interface{}:
		return v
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

// buildOpenAIResult extracts standard fields from an OpenAI-compatible chat completion response.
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
