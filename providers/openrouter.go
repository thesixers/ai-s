package providers

import (
	"context"
	"fmt"
	"log"
	"strings"
	"time"
)

// OpenRouterProvider calls the OpenRouter API (OpenAI-compatible format).
// OpenRouter uses model IDs (not names) and has a credit-exhaustion backoff of 24 hours.
type OpenRouterProvider struct {
	*BaseProvider
}

// NewOpenRouterProvider creates an OpenRouter provider from the given config.
func NewOpenRouterProvider(config ProviderConfig, slotsPerKey int) *OpenRouterProvider {
	base := NewBaseProvider(
		"openrouter",
		config,
		map[string]string{
			"text":   "nvidia/nemotron-3-ultra-550b-a55b:free",
			"coding": "poolside/laguna-xs-2.1:free",
		},
		slotsPerKey*len(config.APIKeys),
		"id", // OpenRouter uses "id" field for model selection, not "name"
	)
	return &OpenRouterProvider{BaseProvider: base}
}

// Execute sends the prompt to OpenRouter and returns a standard result map.
func (o *OpenRouterProvider) Execute(ctx context.Context, prompt interface{}, maxToken, minToken *int, taskType, responseType string) (map[string]interface{}, error) {
	if len(o.keys) == 0 {
		return nil, fmt.Errorf("openrouter: no API keys configured")
	}

	model := o.GetModel(taskType)
	tried := make(map[int]bool)
	var lastErr error

	for len(tried) < len(o.keys) {
		keyIdx, apiKey := o.GetNextAvailableKey()

		if keyIdx == -1 || tried[keyIdx] {
			time.Sleep(2 * time.Second)
			keyIdx, apiKey = o.GetNextAvailableKey()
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
			"https://openrouter.ai/api/v1/chat/completions",
			map[string]string{"Authorization": "Bearer " + apiKey},
			payload,
			&result,
		)
		elapsed := time.Since(start).Seconds()

		if err != nil {
			errStr := strings.ToLower(err.Error())

			if statusCode == 402 || isOpenRouterCreditError(errStr) {
				lastErr = err
				o.MarkRateLimited(keyIdx, 24*time.Hour)
				log.Printf("[openrouter] key[%d] credit exhausted — marked unavailable for 24h", keyIdx)
				continue
			}
			if statusCode == 429 || isRateLimitError(errStr) {
				lastErr = err
				o.MarkRateLimited(keyIdx, 60*time.Second)
				time.Sleep(2 * time.Second)
				continue
			}
			return nil, err
		}

		return buildOpenAIResult(result, responseType, "openrouter", elapsed), nil
	}

	return nil, fmt.Errorf("openrouter: all %d key(s) unavailable — last error: %w", len(o.keys), lastErr)
}

func (o *OpenRouterProvider) GetStatus() map[string]interface{} { return o.BaseProvider.GetStatus() }
func (o *OpenRouterProvider) HasSpace() bool                    { return o.BaseProvider.HasSpace() }
func (o *OpenRouterProvider) SupportsTaskType(t string) bool    { return o.BaseProvider.SupportsTaskType(t) }
func (o *OpenRouterProvider) AcquireSlot() bool                 { return o.BaseProvider.AcquireSlot() }
func (o *OpenRouterProvider) ReleaseSlot()                      { o.BaseProvider.ReleaseSlot() }
func (o *OpenRouterProvider) Name() string                      { return o.BaseProvider.Name() }

// isOpenRouterCreditError detects credit/billing exhaustion errors.
func isOpenRouterCreditError(msg string) bool {
	keywords := []string{"insufficient credits", "no credits", "credit", "out of credits", "billing", "payment", "quota exceeded", "usage limit"}
	for _, kw := range keywords {
		if strings.Contains(msg, kw) {
			return true
		}
	}
	return false
}

// isRateLimitError detects generic rate-limit error messages.
func isRateLimitError(msg string) bool {
	keywords := []string{"429", "rate limit", "rate_limit", "too many requests", "ratelimit", "rate_limited"}
	for _, kw := range keywords {
		if strings.Contains(msg, kw) {
			return true
		}
	}
	return false
}
