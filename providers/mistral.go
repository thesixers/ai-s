package providers

import (
	"context"
	"fmt"
	"time"
)

// MistralProvider calls the Mistral AI API (OpenAI-compatible format).
type MistralProvider struct {
	*BaseProvider
}

// NewMistralProvider creates a Mistral provider from the given config.
func NewMistralProvider(config ProviderConfig, slotsPerKey int) *MistralProvider {
	base := NewBaseProvider(
		"mistral",
		config,
		map[string]string{
			"text":   "mistral-small-latest",
			"coding": "codestral-latest",
		},
		slotsPerKey*len(config.APIKeys),
		"name",
	)
	return &MistralProvider{BaseProvider: base}
}

// Execute sends the prompt to Mistral and returns a standard result map.
func (m *MistralProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(m.keys) == 0 {
		return nil, fmt.Errorf("mistral: no API keys configured")
	}

	model := m.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	for len(tried) < len(m.keys) {
		keyIdx, apiKey := m.GetNextAvailableKey()

		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = m.GetNextAvailableKey()
			if keyIdx == -1 || tried[keyIdx] {
				break
			}
		}
		tried[keyIdx] = true

		messages := normalizeMessages(prompt)
		payload := map[string]interface{}{
			"model":       model,
			"messages":    messages,
			"temperature": 0.7,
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
			"https://api.mistral.ai/v1/chat/completions",
			map[string]string{"Authorization": "Bearer " + apiKey},
			payload,
			&result,
		)
		elapsed := time.Since(start).Seconds()

		if err != nil {
			if statusCode == 429 {
				lastErr = err
				m.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err
		}

		return buildOpenAIResult(result, responseType, "mistral", elapsed), nil
	}

	return nil, fmt.Errorf("mistral: all %d key(s) rate-limited — last error: %w", len(m.keys), lastErr)
}

func (m *MistralProvider) GetStatus() map[string]interface{} { return m.BaseProvider.GetStatus() }
func (m *MistralProvider) HasSpace() bool                    { return m.BaseProvider.HasSpace() }
func (m *MistralProvider) SupportsTaskType(t string) bool    { return m.BaseProvider.SupportsTaskType(t) }
func (m *MistralProvider) AcquireSlot() bool                 { return m.BaseProvider.AcquireSlot() }
func (m *MistralProvider) ReleaseSlot()                      { m.BaseProvider.ReleaseSlot() }
func (m *MistralProvider) Name() string                      { return m.BaseProvider.Name() }
