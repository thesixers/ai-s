package providers

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// CohereV2Provider calls any Cohere V2 chat API-compatible endpoint.
type CohereV2Provider struct {
	*BaseProvider
}

// NewCohereV2Provider constructs a Cohere V2 chat protocol provider.
func NewCohereV2Provider(cfg ProviderConfig) (*CohereV2Provider, error) {
	base, err := NewBaseProvider(cfg)
	if err != nil {
		return nil, err
	}
	if cfg.Driver != driverCohereV2 {
		return nil, fmt.Errorf("provider %q: driver %q does not match %q", cfg.Name, cfg.Driver, driverCohereV2)
	}
	return &CohereV2Provider{BaseProvider: base}, nil
}

// Execute sends the prompt using the Cohere V2 chat protocol and returns a normalized result map.
func (c *CohereV2Provider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
	return c.executeWithKeys(ctx, taskType, reasoning, func(ctx context.Context, model string, headers map[string]string) (map[string]interface{}, int, error) {
		payload := cloneMap(c.defaultParams)
		payload["model"] = model
		payload["messages"] = formatCohereMessages(prompt)
		if responseType == "json" {
			payload["response_format"] = map[string]string{"type": "json_object"}
		}
		if maxToken != nil {
			payload["max_tokens"] = *maxToken
		}

		var result map[string]interface{}
		start := time.Now()
		statusCode, err := PostJSON(ctx, c.endpoint, headers, payload, &result)
		elapsed := time.Since(start).Seconds()
		if err != nil {
			return nil, statusCode, err
		}

		return buildCohereResult(result, responseType, c.name, elapsed), statusCode, nil
	})
}

// ExecuteStream streams text deltas from a Cohere V2 SSE chat endpoint.
func (c *CohereV2Provider) ExecuteStream(
	ctx context.Context,
	prompt interface{},
	maxToken, minToken *int,
	taskType, responseType string,
	reasoning *bool,
	onStart func(StreamMeta) error,
	onDelta func(string) error,
) (map[string]interface{}, error) {
	return c.executeStreamWithKeys(ctx, taskType, reasoning, onStart, onDelta, func(ctx context.Context, model string, headers map[string]string, emit func(string) error) (map[string]interface{}, int, error) {
		payload := cloneMap(c.defaultParams)
		payload["model"] = model
		payload["messages"] = formatCohereMessages(prompt)
		payload["stream"] = true
		if responseType == "json" {
			payload["response_format"] = map[string]string{"type": "json_object"}
		}
		if maxToken != nil {
			payload["max_tokens"] = *maxToken
		}

		var (
			respID   string
			rawUsage interface{}
		)

		start := time.Now()
		statusCode, err := PostSSE(ctx, c.endpoint, headers, payload, c.timeout, func(event, data string) error {
			trimmed := strings.TrimSpace(data)
			if trimmed == "" {
				return nil
			}

			var ev map[string]interface{}
			if err := json.Unmarshal([]byte(trimmed), &ev); err != nil {
				return fmt.Errorf("failed to unmarshal cohere stream event: %w", err)
			}

			evType := event
			if evType == "" {
				evType = safeString(ev, "type")
			}

			switch evType {
			case "message-start":
				if id := safeString(ev, "id"); id != "" {
					respID = id
				}
			case "content-delta":
				if delta, ok := ev["delta"].(map[string]interface{}); ok {
					if msg, ok := delta["message"].(map[string]interface{}); ok {
						if content, ok := msg["content"].(map[string]interface{}); ok {
							// Emit text only; thinking deltas are skipped.
							if text, ok := content["text"].(string); ok && text != "" {
								return emit(text)
							}
						}
					}
				}
			case "message-end":
				if delta, ok := ev["delta"].(map[string]interface{}); ok {
					if u, ok := delta["usage"]; ok && u != nil {
						rawUsage = u
					}
				}
				if u, ok := ev["usage"]; ok && u != nil && rawUsage == nil {
					rawUsage = u
				}
			case "error":
				if msg := safeString(ev, "message"); msg != "" {
					return fmt.Errorf("cohere stream error: %s", msg)
				}
				return fmt.Errorf("cohere stream error: %s", trimmed)
			}
			return nil
		})
		elapsed := time.Since(start).Seconds()
		if err != nil {
			return nil, statusCode, err
		}

		return map[string]interface{}{
			"id":       respID,
			"model":    model,
			"created":  nil,
			"usage":    NormalizeUsage(rawUsage, elapsed),
			"res_type": responseType,
			"provider": c.name,
		}, statusCode, nil
	})
}

// buildCohereResult parses Cohere V2's nested content block structure.
func buildCohereResult(data map[string]interface{}, responseType, providerName string, completionTime float64) map[string]interface{} {
	content := ""

	if message, ok := data["message"].(map[string]interface{}); ok {
		switch contentVal := message["content"].(type) {
		case string:
			content = contentVal
		case []interface{}:
			for _, block := range contentVal {
				if b, ok := block.(map[string]interface{}); ok {
					if b["type"] == "text" {
						if text, ok := b["text"].(string); ok {
							content += text
						}
					}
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

// formatCohereMessages normalizes messages for the Cohere V2 Chat API.
// Cohere V2 requires non-empty content and at least one user turn in the conversation.
func formatCohereMessages(prompt interface{}) []interface{} {
	raw := normalizeMessages(prompt)
	var formatted []interface{}
	hasUser := false

	for _, item := range raw {
		var role, content string
		switch m := item.(type) {
		case map[string]string:
			role = m["role"]
			content = m["content"]
		case map[string]interface{}:
			if r, ok := m["role"].(string); ok {
				role = r
			}
			if c, ok := m["content"].(string); ok {
				content = c
			}
		}

		if strings.TrimSpace(content) == "" {
			continue
		}

		if role == "user" {
			hasUser = true
		}

		formatted = append(formatted, map[string]interface{}{
			"role":    role,
			"content": content,
		})
	}

	if len(formatted) == 0 {
		return []interface{}{
			map[string]interface{}{"role": "user", "content": "Please proceed."},
		}
	}

	if !hasUser {
		formatted = append(formatted, map[string]interface{}{
			"role":    "user",
			"content": "Please proceed according to the instructions above.",
		})
	}

	return formatted
}
