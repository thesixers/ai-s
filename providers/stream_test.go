package providers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestOpenAIExecuteStream_SkipsReasoningAndCapturesUsage(t *testing.T) {
	var gotStream bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		gotStream, _ = body["stream"].(bool)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		chunks := []string{
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","created":123,"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","choices":[{"index":0,"delta":{"reasoning":"thinking..."}}]}`,
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","choices":[{"index":0,"delta":{"content":null,"reasoning_content":"more thought"}}]}`,
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","choices":[{"index":0,"delta":{"content":"Hello "}}]}`,
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","choices":[{"index":0,"delta":{"content":"world!"}}]}`,
			`data: {"id":"cmpl-1","model":"gpt-oss-20b","choices":[],"usage":{"completion_tokens":5,"total_tokens":12}}`,
			`data: [DONE]`,
		}
		for _, c := range chunks {
			_, _ = fmt.Fprintf(w, "%s\n\n", c)
			flusher.Flush()
		}
	}))
	defer srv.Close()

	p, err := NewOpenAIProvider(ProviderConfig{
		Name:           "groq-test",
		Driver:         "openai",
		Endpoint:       srv.URL,
		MaxConcurrency: 2,
		Weight:         1,
		Models:         map[string][]ModelSpec{"text/chat": {{ID: "gpt-oss-20b", Reasoning: true}}},
		APIKeys:        []string{"k1"},
	})
	if err != nil {
		t.Fatalf("NewOpenAIProvider: %v", err)
	}

	var starts []StreamMeta
	var deltas []string
	res, err := p.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil,
		func(m StreamMeta) error { starts = append(starts, m); return nil },
		func(d string) error { deltas = append(deltas, d); return nil },
	)
	if err != nil {
		t.Fatalf("ExecuteStream: %v", err)
	}
	if !gotStream {
		t.Fatal("expected stream=true in request payload")
	}
	if len(starts) != 1 || starts[0].Provider != "groq-test" || starts[0].Model != "gpt-oss-20b" {
		t.Fatalf("unexpected starts: %+v", starts)
	}
	if strings.Join(deltas, "") != "Hello world!" || len(deltas) != 2 {
		t.Fatalf("unexpected deltas: %q", deltas)
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 5 || usage["total_tokens"] != 12 {
		t.Fatalf("unexpected usage: %+v", usage)
	}
	if res["id"] != "cmpl-1" || res["provider"] != "groq-test" {
		t.Fatalf("unexpected result: %+v", res)
	}
}

func TestCohereV2ExecuteStream_SkipsThinkingAndCapturesUsage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		events := []string{
			"event: message-start\ndata: {\"id\":\"coh-1\",\"type\":\"message-start\"}\n\n",
			"event: content-delta\ndata: {\"type\":\"content-delta\",\"delta\":{\"message\":{\"content\":{\"thinking\":\"pondering\"}}}}\n\n",
			"event: content-delta\ndata: {\"type\":\"content-delta\",\"delta\":{\"message\":{\"content\":{\"text\":\"Hi \"}}}}\n\n",
			"event: content-delta\ndata: {\"type\":\"content-delta\",\"delta\":{\"message\":{\"content\":{\"text\":\"there\"}}}}\n\n",
			"event: message-end\ndata: {\"type\":\"message-end\",\"delta\":{\"usage\":{\"tokens\":{\"input_tokens\":7,\"output_tokens\":3}}}}\n\n",
		}
		for _, e := range events {
			_, _ = fmt.Fprint(w, e)
			flusher.Flush()
		}
	}))
	defer srv.Close()

	p, err := NewCohereV2Provider(ProviderConfig{
		Name:           "cohere-test",
		Driver:         "cohere_v2",
		Endpoint:       srv.URL,
		MaxConcurrency: 2,
		Weight:         1,
		Models:         map[string][]ModelSpec{"text/chat": {{ID: "command-a", Reasoning: true}}},
		APIKeys:        []string{"k1"},
	})
	if err != nil {
		t.Fatalf("NewCohereV2Provider: %v", err)
	}

	var out strings.Builder
	res, err := p.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil, nil,
		func(d string) error { out.WriteString(d); return nil },
	)
	if err != nil {
		t.Fatalf("ExecuteStream: %v", err)
	}
	if out.String() != "Hi there" {
		t.Fatalf("got %q, want %q", out.String(), "Hi there")
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 3 || usage["total_tokens"] != 10 {
		t.Fatalf("unexpected usage: %+v", usage)
	}
	if res["id"] != "coh-1" {
		t.Fatalf("unexpected id: %+v", res["id"])
	}
}

func TestGeminiExecuteStream_AppendsAltSSEAndSkipsThoughts(t *testing.T) {
	var gotAlt string
	var gotKey string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAlt = r.URL.Query().Get("alt")
		gotKey = r.Header.Get("x-goog-api-key")
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		events := []string{
			"event: interaction.created\ndata: {\"interaction\":{\"id\":\"g-1\",\"model\":\"gemini-2.5-flash\"}}\n\n",
			"event: step.start\ndata: {\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n",
			"event: step.delta\ndata: {\"index\":0,\"delta\":{\"signature\":\"abc\",\"text\":\"secret thought\"}}\n\n",
			"event: step.start\ndata: {\"index\":1,\"step\":{\"type\":\"model_output\"}}\n\n",
			"event: step.delta\ndata: {\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Hello, \"}}\n\n",
			"event: step.delta\ndata: {\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Gemini!\"}}\n\n",
			"event: interaction.completed\ndata: {\"interaction\":{\"id\":\"g-1\",\"model\":\"gemini-2.5-flash\",\"usage\":{\"total_tokens\":14,\"total_input_tokens\":8,\"total_output_tokens\":6}}}\n\n",
		}
		for _, e := range events {
			_, _ = fmt.Fprint(w, e)
			flusher.Flush()
		}
	}))
	defer srv.Close()

	p, err := NewGeminiInteractionsProvider(ProviderConfig{
		Name:           "gemini-test",
		Driver:         "gemini_interactions",
		Endpoint:       srv.URL + "/v1beta/interactions",
		MaxConcurrency: 2,
		Weight:         1,
		Models:         map[string][]ModelSpec{"text/chat": {{ID: "gemini-2.5-flash", Reasoning: true}}},
		APIKeys:        []string{"gk1"},
	})
	if err != nil {
		t.Fatalf("NewGeminiInteractionsProvider: %v", err)
	}

	var out strings.Builder
	res, err := p.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil, nil,
		func(d string) error { out.WriteString(d); return nil },
	)
	if err != nil {
		t.Fatalf("ExecuteStream: %v", err)
	}
	if gotAlt != "sse" || gotKey != "gk1" {
		t.Fatalf("unexpected query/header: alt=%q key=%q", gotAlt, gotKey)
	}
	if out.String() != "Hello, Gemini!" {
		t.Fatalf("got %q, want %q", out.String(), "Hello, Gemini!")
	}
	usage := res["usage"].(map[string]interface{})
	if usage["completion_tokens"] != 6 || usage["total_tokens"] != 14 {
		t.Fatalf("unexpected usage: %+v", usage)
	}
}

func TestExecuteStream_PreOutput429RotatesKeysAndMidStreamStops(t *testing.T) {
	var attempts atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		if n == 1 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":"rate limited"}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"2\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
		flusher.Flush()
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	p, err := NewOpenAIProvider(ProviderConfig{
		Name:              "rot",
		Driver:            "openai",
		Endpoint:          srv.URL,
		MaxConcurrency:    2,
		Weight:            1,
		RetryDelaySeconds: 1,
		Models:            map[string][]ModelSpec{"text/chat": {{ID: "m1"}}},
		APIKeys:           []string{"k1", "k2"},
	})
	if err != nil {
		t.Fatalf("NewOpenAIProvider: %v", err)
	}
	// Avoid waiting in test
	p.retryDelay = 0

	var starts int
	var out strings.Builder
	_, err = p.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil,
		func(m StreamMeta) error { starts++; return nil },
		func(d string) error { out.WriteString(d); return nil },
	)
	if err != nil {
		t.Fatalf("expected silent key rotation success, got: %v", err)
	}
	if starts != 1 || out.String() != "ok" || attempts.Load() != 2 {
		t.Fatalf("starts=%d out=%q attempts=%d", starts, out.String(), attempts.Load())
	}

	// Now verify mid-stream error wraps ErrStreamInterrupted and does NOT rotate keys.
	var midAttempts atomic.Int32
	midSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		midAttempts.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"3\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
		flusher.Flush()
		_, _ = fmt.Fprint(w, "data: {\"error\":{\"message\":\"boom\"}}\n\n")
		flusher.Flush()
	}))
	defer midSrv.Close()

	p2, _ := NewOpenAIProvider(ProviderConfig{
		Name:           "mid",
		Driver:         "openai",
		Endpoint:       midSrv.URL,
		MaxConcurrency: 2,
		Weight:         1,
		Models:         map[string][]ModelSpec{"text/chat": {{ID: "m1"}}},
		APIKeys:        []string{"k1", "k2"},
	})
	p2.retryDelay = 0

	_, err = p2.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil, nil,
		func(d string) error { return nil },
	)
	if !errors.Is(err, ErrStreamInterrupted) {
		t.Fatalf("expected ErrStreamInterrupted, got %v", err)
	}
	if midAttempts.Load() != 1 {
		t.Fatalf("expected 1 attempt (no retry after output), got %d", midAttempts.Load())
	}
}

func TestExecuteStream_ClientAbortDoesNotRateLimitKey(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
	}))
	defer srv.Close()

	p, _ := NewOpenAIProvider(ProviderConfig{
		Name:           "abort",
		Driver:         "openai",
		Endpoint:       srv.URL,
		MaxConcurrency: 2,
		Weight:         1,
		Models:         map[string][]ModelSpec{"text/chat": {{ID: "m1"}}},
		APIKeys:        []string{"k1"},
	})

	_, err := p.ExecuteStream(context.Background(), "hi", nil, nil, "text/chat", "text", nil, nil,
		func(d string) error { return errors.New("write broken pipe") },
	)
	if err == nil {
		t.Fatal("expected error when consumer aborts")
	}
	if st := p.GetStatus(); st["rate_limited_keys"] != 0 {
		t.Fatalf("client abort must not rate-limit key, status=%+v", st)
	}
}

func TestPostSSE_IdleTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()

	_, err := PostSSE(context.Background(), srv.URL, nil, map[string]interface{}{"stream": true}, 120*time.Millisecond, func(event, data string) error {
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "timeout") {
		t.Fatalf("expected timeout error, got %v", err)
	}
}
