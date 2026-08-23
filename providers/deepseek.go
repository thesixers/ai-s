package providers

import (
	"context"
	"fmt"
	"time"
)

// DeepSeekProvider calls the DeepSeek API (OpenAI-compatible format).
type DeepSeekProvider struct {
	*BaseProvider
}

// NewDeepSeekProvider creates a DeepSeek provider from the given config.
func NewDeepSeekProvider(config ProviderConfig, slotsPerKey int) *DeepSeekProvider {
	base := NewBaseProvider(
		"deepseek",
		config,
		map[string]string{
			"text":   "deepseek-chat",
			"coding": "deepseek-chat",
		},
		slotsPerKey*len(config.APIKeys),
		"name",
	)
	return &DeepSeekProvider{BaseProvider: base}
}

// Execute sends the prompt to DeepSeek and returns a standard result map.
func (d *DeepSeekProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(d.keys) == 0 {
		return nil, fmt.Errorf("deepseek: no API keys configured")
	}

	model := d.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	for len(tried) < len(d.keys) {
		keyIdx, apiKey := d.GetNextAvailableKey()

		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = d.GetNextAvailableKey()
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
		start := time.Now()
		statusCode, err := PostJSON(ctx,
			"https://api.deepseek.com/chat/completions",
			map[string]string{"Authorization": "Bearer " + apiKey},
			payload,
			&result,
		)
		elapsed := time.Since(start).Seconds()

		if err != nil {
			if statusCode == 429 {
				lastErr = err
				d.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err
		}

		return buildOpenAIResult(result, responseType, "deepseek", elapsed), nil
	}

	return nil, fmt.Errorf("deepseek: all %d key(s) rate-limited — last error: %w", len(d.keys), lastErr)
}

func (d *DeepSeekProvider) GetStatus() map[string]interface{} { return d.BaseProvider.GetStatus() }
func (d *DeepSeekProvider) HasSpace() bool                    { return d.BaseProvider.HasSpace() }
func (d *DeepSeekProvider) SupportsTaskType(t string) bool    { return d.BaseProvider.SupportsTaskType(t) }
func (d *DeepSeekProvider) AcquireSlot() bool                 { return d.BaseProvider.AcquireSlot() }
func (d *DeepSeekProvider) ReleaseSlot()                      { d.BaseProvider.ReleaseSlot() }
func (d *DeepSeekProvider) Name() string                      { return d.BaseProvider.Name() }
