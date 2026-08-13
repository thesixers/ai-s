package providers

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// CohereProvider calls the Cohere V2 chat API.
type CohereProvider struct {
	*BaseProvider
}

// NewCohereProvider creates a Cohere provider from the given config.
func NewCohereProvider(config ProviderConfig, slotsPerKey int) *CohereProvider {
	base := NewBaseProvider(
		"cohere",
		config,
		map[string]string{
			"text":   "command-a-plus-05-2026",
			"coding": "command-a-plus-05-2026",
		},
		slotsPerKey*len(config.APIKeys),
		"name",
	)
	return &CohereProvider{BaseProvider: base}
}

// Execute sends the prompt to Cohere and returns a standard result map.
func (c *CohereProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(c.keys) == 0 {
		return nil, fmt.Errorf("cohere: no API keys configured")
	}

	model := c.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	for len(tried) < len(c.keys) {
		keyIdx, apiKey := c.GetNextAvailableKey()

		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = c.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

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
		statusCode, err := PostJSON(ctx,
			"https://api.cohere.com/v2/chat",
			map[string]string{"Authorization": "Bearer " + apiKey},
			payload,
			&result,
		)

		if err != nil {
			if statusCode == 429 {
				lastErr = err
				c.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err
		}

		return buildCohereResult(result, responseType), nil
	}

	return nil, fmt.Errorf("cohere: all %d key(s) rate-limited — last error: %w", len(c.keys), lastErr)
}

// GetStatus, HasSpace, AcquireSlot, ReleaseSlot, Name delegate to BaseProvider.
func (c *CohereProvider) GetStatus() map[string]interface{} { return c.BaseProvider.GetStatus() }
func (c *CohereProvider) HasSpace() bool                    { return c.BaseProvider.HasSpace() }
func (c *CohereProvider) AcquireSlot() bool                 { return c.BaseProvider.AcquireSlot() }
func (c *CohereProvider) ReleaseSlot()                      { c.BaseProvider.ReleaseSlot() }
func (c *CohereProvider) Name() string                      { return c.BaseProvider.Name() }

// buildCohereResult parses Cohere's nested content block structure.
// Cohere wraps the text response inside message.content[].text, which differs from OpenAI.
func buildCohereResult(data map[string]interface{}, responseType string) map[string]interface{} {
	content := ""

	if message, ok := data["message"].(map[string]interface{}); ok {
		switch contentVal := message["content"].(type) {
		case string:
			// Sometimes it's a plain string
			content = contentVal
		case []interface{}:
			// Usually it's a list of typed content blocks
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

	content = strings.ReplaceAll(content, "```json", "")
	content = strings.ReplaceAll(content, "```", "")

	return map[string]interface{}{
		"id":       safeString(data, "id"),
		"content":  content,
		"model":    safeString(data, "model"),
		"created":  data["created"],
		"usage":    data["usage"],
		"res_type": responseType,
		"provider": "cohere",
	}
}
