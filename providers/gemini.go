package providers

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// GeminiProvider calls the Google Gemini Interactions API.
// Gemini uses a different request shape than the OpenAI-compatible providers:
//   - Field is "input" (a plain string) instead of "messages" (an array)
//   - JSON mode uses "response_format.mime_type" instead of "type"
//   - max_tokens is not natively supported, so the limit is injected into the prompt text
type GeminiProvider struct {
	*BaseProvider
}

// NewGeminiProvider creates a Gemini provider from the given config.
func NewGeminiProvider(config ProviderConfig, slotsPerKey int) *GeminiProvider {
	base := NewBaseProvider(
		"gemini",
		config,
		map[string]string{
			"text":   "gemini-2.5-flash",
			"coding": "gemini-2.5-flash",
		},
		slotsPerKey*len(config.APIKeys),
		"name",
	)
	return &GeminiProvider{BaseProvider: base}
}

// Execute sends the prompt to Gemini and returns a standard result map.
func (g *GeminiProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(g.keys) == 0 {
		return nil, fmt.Errorf("gemini: no API keys configured")
	}

	model := g.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	for len(tried) < len(g.keys) {
		keyIdx, apiKey := g.GetNextAvailableKey()

		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = g.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

		// Gemini takes a single string input — serialize chat history if needed
		inputText := geminiFormatPrompt(prompt)

		// Inject token guardrail at the prompt level (Gemini doesn't natively support max_tokens)
		if maxToken != nil {
			inputText += fmt.Sprintf("\n\n[CRITICAL: Keep your response under %d tokens/words.]", *maxToken)
		}

		payload := map[string]interface{}{
			"model": model,
			"input": inputText,
		}
		if responseType == "json" {
			payload["response_format"] = map[string]string{"mime_type": "application/json"}
		}

		var result map[string]interface{}
		start := time.Now()
		statusCode, err := PostJSON(ctx,
			"https://generativelanguage.googleapis.com/v1beta/interactions",
			map[string]string{"x-goog-api-key": apiKey},
			payload,
			&result,
		)
		elapsed := time.Since(start).Seconds()

		if err != nil {
			errStr := strings.ToLower(err.Error())
			if statusCode == 429 || isGeminiRateLimitError(errStr) {
				lastErr = err
				g.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err
		}

		return buildGeminiResult(result, responseType, elapsed), nil
	}

	return nil, fmt.Errorf("gemini: all %d key(s) rate-limited — last error: %w", len(g.keys), lastErr)
}

func (g *GeminiProvider) GetStatus() map[string]interface{} { return g.BaseProvider.GetStatus() }
func (g *GeminiProvider) HasSpace() bool                    { return g.BaseProvider.HasSpace() }
func (g *GeminiProvider) SupportsTaskType(t string) bool    { return g.BaseProvider.SupportsTaskType(t) }
func (g *GeminiProvider) AcquireSlot() bool                 { return g.BaseProvider.AcquireSlot() }
func (g *GeminiProvider) ReleaseSlot()                      { g.BaseProvider.ReleaseSlot() }
func (g *GeminiProvider) Name() string                      { return g.BaseProvider.Name() }

// geminiFormatPrompt converts a prompt (string or message array) into a single text block.
// Gemini's interactions endpoint expects plain text, not structured messages.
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

// buildGeminiResult extracts fields from Gemini's response (supports output_text and steps).
func buildGeminiResult(data map[string]interface{}, responseType string, completionTime float64) map[string]interface{} {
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
		"provider": "gemini",
	}
}

// isGeminiRateLimitError detects Gemini-specific rate/quota error strings.
func isGeminiRateLimitError(msg string) bool {
	keywords := []string{"429", "rate limit", "rate_limit", "too many requests", "ratelimit", "quota", "resource_exhausted"}
	for _, kw := range keywords {
		if strings.Contains(msg, kw) {
			return true
		}
	}
	return false
}
