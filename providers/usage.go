package providers

import "math"

// NormalizeUsage converts the raw provider-specific usage object into
// a unified structure that is consistent across all AI backends.
//
// Target shape:
//
//	{
//	  "completion_tokens": int     — tokens generated in the response (output tokens only)
//	  "completion_time":   float64 — wall-clock seconds the API call took
//	  "total_tokens":      int     — all tokens consumed (input + output + any reasoning)
//	}
func NormalizeUsage(raw interface{}, completionTime float64) map[string]interface{} {
	result := map[string]interface{}{
		"completion_tokens": 0,
		"completion_time":   round2(completionTime),
		"total_tokens":      0,
	}

	m, ok := raw.(map[string]interface{})
	if !ok {
		return result
	}

	// ── Cohere format ───────────────────────────────────────────────────────────
	// { tokens: { input_tokens, output_tokens, reasoning_tokens } }
	if tokens, ok := m["tokens"].(map[string]interface{}); ok {
		inputTokens     := intFromMap(tokens, "input_tokens")
		outputTokens    := intFromMap(tokens, "output_tokens")
		reasoningTokens := intFromMap(tokens, "reasoning_tokens")

		result["completion_tokens"] = outputTokens
		result["total_tokens"]      = inputTokens + outputTokens + reasoningTokens
		return result
	}

	// ── Gemini format ───────────────────────────────────────────────────────────
	// Non-streaming: { output_tokens, total_tokens }
	// Interactions SSE: { total_output_tokens, total_tokens }
	if _, hasOutputTokens := m["output_tokens"]; hasOutputTokens {
		result["completion_tokens"] = intFromMap(m, "output_tokens")
		result["total_tokens"] = intFromMap(m, "total_tokens")
		return result
	}
	if _, hasTotalOutput := m["total_output_tokens"]; hasTotalOutput {
		result["completion_tokens"] = intFromMap(m, "total_output_tokens")
		result["total_tokens"] = intFromMap(m, "total_tokens")
		return result
	}

	// ── OpenAI-compatible format ────────────────────────────────────────────────
	// Groq, DeepSeek, Mistral, OpenRouter all use:
	// { completion_tokens, total_tokens, (optional) completion_tokens_details.reasoning_tokens }
	completionTokens := intFromMap(m, "completion_tokens")
	totalTokens      := intFromMap(m, "total_tokens")

	// DeepSeek includes reasoning tokens inside completion_tokens_details.
	// They are already counted inside total_tokens, so no extra addition needed.
	result["completion_tokens"] = completionTokens
	result["total_tokens"]      = totalTokens
	return result
}

// intFromMap safely reads a numeric value from a map and returns it as int.
// JSON numbers decode as float64 in Go, so we handle that case explicitly.
func intFromMap(m map[string]interface{}, key string) int {
	v, ok := m[key]
	if !ok {
		return 0
	}
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	}
	return 0
}

// round2 rounds a float to 2 decimal places (e.g. 1.2345 → 1.23).
func round2(f float64) float64 {
	return math.Round(f*100) / 100
}
