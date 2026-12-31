package providers

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
	"time"
)

// GeminiInteractionsProvider calls any Gemini Interactions API-compatible endpoint.
type GeminiInteractionsProvider struct {
	*BaseProvider
}

// NewGeminiInteractionsProvider constructs a Gemini Interactions protocol provider.
func NewGeminiInteractionsProvider(cfg ProviderConfig) (*GeminiInteractionsProvider, error) {
	base, err := NewBaseProvider(cfg)
	if err != nil {
		return nil, err
	}
	if cfg.Driver != driverGeminiInteractions {
		return nil, fmt.Errorf("provider %q: driver %q does not match %q", cfg.Name, cfg.Driver, driverGeminiInteractions)
	}
	return &GeminiInteractionsProvider{BaseProvider: base}, nil
}

// Execute sends the prompt using the Gemini Interactions protocol and returns a normalized result map.
func (g *GeminiInteractionsProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
	return g.executeWithKeys(ctx, taskType, reasoning, func(ctx context.Context, model string, headers map[string]string) (map[string]interface{}, int, error) {
		inputText := geminiFormatPrompt(prompt)
		if maxToken != nil {
			inputText += fmt.Sprintf("\n\n[CRITICAL: Keep your response under %d tokens/words.]", *maxToken)
		}

		payload := cloneMap(g.defaultParams)
		payload["model"] = model
		payload["input"] = inputText
		if responseType == "json" {
			payload["response_format"] = map[string]string{"mime_type": "application/json"}
		}

		var result map[string]interface{}
		start := time.Now()
		statusCode, err := PostJSON(ctx, g.endpoint, headers, payload, &result)
		elapsed := time.Since(start).Seconds()
		if err != nil {
			return nil, statusCode, err
		}

		return buildGeminiResult(result, responseType, g.name, elapsed), statusCode, nil
	})
}

// ExecuteStream streams text deltas from a Gemini Interactions SSE endpoint (alt=sse).
func (g *GeminiInteractionsProvider) ExecuteStream(
	ctx context.Context,
	prompt interface{},
	maxToken, minToken *int,
	taskType, responseType string,
	reasoning *bool,
	onStart func(StreamMeta) error,
	onDelta func(string) error,
) (map[string]interface{}, error) {
	streamURL, err := withQueryParam(g.endpoint, "alt", "sse")
	if err != nil {
		return nil, fmt.Errorf("%s: invalid endpoint URL: %w", g.label(), err)
	}

	return g.executeStreamWithKeys(ctx, taskType, reasoning, onStart, onDelta, func(ctx context.Context, model string, headers map[string]string, emit func(string) error) (map[string]interface{}, int, error) {
		inputText := geminiFormatPrompt(prompt)
		if maxToken != nil {
			inputText += fmt.Sprintf("\n\n[CRITICAL: Keep your response under %d tokens/words.]", *maxToken)
		}

		payload := cloneMap(g.defaultParams)
		payload["model"] = model
		payload["input"] = inputText
		payload["stream"] = true
		if responseType == "json" {
			payload["response_format"] = map[string]string{"mime_type": "application/json"}
		}

		var (
			respID    string
			respModel = model
			rawUsage  interface{}
			stepTypes = make(map[int]string)
		)

		start := time.Now()
		statusCode, err := PostSSE(ctx, streamURL, headers, payload, g.timeout, func(event, data string) error {
			trimmed := strings.TrimSpace(data)
			if trimmed == "" || trimmed == "[DONE]" {
				return nil
			}

			var ev map[string]interface{}
			if err := json.Unmarshal([]byte(trimmed), &ev); err != nil {
				return fmt.Errorf("failed to unmarshal gemini stream event: %w", err)
			}

			evType := event
			if evType == "" {
				evType = safeString(ev, "event_type")
			}

			switch evType {
			case "interaction.created":
				if inter, ok := ev["interaction"].(map[string]interface{}); ok {
					if id := safeString(inter, "id"); id != "" {
						respID = id
					}
					if m := safeString(inter, "model"); m != "" {
						respModel = m
					}
				}
			case "step.start":
				idx := intFromMap(ev, "index")
				if step, ok := ev["step"].(map[string]interface{}); ok {
					stepTypes[idx] = safeString(step, "type")
				}
			case "step.delta":
				idx := intFromMap(ev, "index")
				if stepTypes[idx] == "thought" {
					return nil
				}
				if delta, ok := ev["delta"].(map[string]interface{}); ok {
					// Only emit model_output text deltas; thought signatures are skipped.
					if deltaType := safeString(delta, "type"); deltaType == "" || deltaType == "text" {
						if text, ok := delta["text"].(string); ok && text != "" {
							return emit(text)
						}
					}
				}
			case "interaction.completed":
				if inter, ok := ev["interaction"].(map[string]interface{}); ok {
					if id := safeString(inter, "id"); id != "" {
						respID = id
					}
					if m := safeString(inter, "model"); m != "" {
						respModel = m
					}
					if u, ok := inter["usage"]; ok && u != nil {
						rawUsage = u
					}
				}
			case "error":
				if errObj, ok := ev["error"].(map[string]interface{}); ok {
					if msg := safeString(errObj, "message"); msg != "" {
						return fmt.Errorf("gemini stream error: %s", msg)
					}
				}
				return fmt.Errorf("gemini stream error: %s", trimmed)
			}
			return nil
		})
		elapsed := time.Since(start).Seconds()
		if err != nil {
			return nil, statusCode, err
		}

		return map[string]interface{}{
			"id":       respID,
			"model":    respModel,
			"created":  nil,
			"usage":    NormalizeUsage(rawUsage, elapsed),
			"res_type": responseType,
			"provider": g.name,
		}, statusCode, nil
	})
}

func withQueryParam(rawURL, key, value string) (string, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return "", err
	}
	q := u.Query()
	q.Set(key, value)
	u.RawQuery = q.Encode()
	return u.String(), nil
}

// geminiFormatPrompt converts a prompt (string or message array) into a single text block.
func geminiFormatPrompt(prompt interface{}) string {
	switch v := prompt.(type) {
	case string:
		return v
	case []interface{}:
		parts := make([]string, 0, len(v))
		for _, msg := range v {
			var role, content string
			switch m := msg.(type) {
			case map[string]string:
				role = strings.ToUpper(m["role"])
				content = m["content"]
			case map[string]interface{}:
				role = strings.ToUpper(fmt.Sprintf("%v", m["role"]))
				content = fmt.Sprintf("%v", m["content"])
			}
			if strings.TrimSpace(content) != "" {
				parts = append(parts, role+": "+content)
			}
		}
		if len(parts) == 0 {
			return "Hello"
		}
		return strings.Join(parts, "\n\n")
	default:
		return fmt.Sprintf("%v", v)
	}
}

// buildGeminiResult extracts fields from a Gemini Interactions response (output_text or steps).
func buildGeminiResult(data map[string]interface{}, responseType, providerName string, completionTime float64) map[string]interface{} {
	content := ""
	if v, ok := data["output_text"].(string); ok && v != "" {
		content = v
	} else if steps, ok := data["steps"].([]interface{}); ok {
		for _, s := range steps {
			if sm, ok := s.(map[string]interface{}); ok {
				if sm["type"] == "model_output" {
					if contents, ok := sm["content"].([]interface{}); ok {
						for _, c := range contents {
							if cm, ok := c.(map[string]interface{}); ok {
								if t, ok := cm["text"].(string); ok {
									content += t
								}
							}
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
