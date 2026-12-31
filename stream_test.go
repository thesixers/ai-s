package main

import (
	"ais/providers"
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type parsedSSE struct {
	comments []string
	events   []sseFrame
}

type sseFrame struct {
	event string
	data  map[string]interface{}
}

func readAllSSE(t *testing.T, body io.Reader) parsedSSE {
	t.Helper()
	var out parsedSSE
	reader := bufio.NewReader(body)
	var ev string
	var dataLines []string

	flush := func() {
		if len(dataLines) == 0 {
			ev = ""
			return
		}
		var m map[string]interface{}
		raw := strings.Join(dataLines, "\n")
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			t.Fatalf("invalid SSE JSON %q: %v", raw, err)
		}
		out.events = append(out.events, sseFrame{event: ev, data: m})
		ev = ""
		dataLines = dataLines[:0]
	}

	for {
		line, err := reader.ReadString('\n')
		if len(line) > 0 {
			line = strings.TrimRight(line, "\r\n")
			switch {
			case line == "":
				flush()
			case strings.HasPrefix(line, ":"):
				out.comments = append(out.comments, strings.TrimSpace(strings.TrimPrefix(line, ":")))
			case strings.HasPrefix(line, "event:"):
				ev = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
			case strings.HasPrefix(line, "data:"):
				dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				flush()
				return out
			}
			t.Fatalf("read SSE: %v", err)
		}
	}
}

const testStreamToken = "stream-test-token"

func authedPost(url, body string) (*http.Response, error) {
	req, _ := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+testStreamToken)
	return http.DefaultClient.Do(req)
}

func authedGet(url string) (*http.Response, error) {
	req, _ := http.NewRequest(http.MethodGet, url, nil)
	req.Header.Set("Authorization", "Bearer "+testStreamToken)
	return http.DefaultClient.Do(req)
}

func TestPromptStream_HappyPathAndNotBufferedInJobDB(t *testing.T) {
	fp := newFakeProvider("alpha", 1, 2, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1", Reasoning: false}},
	})
	fp.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		if err := onStart(providers.StreamMeta{Provider: "alpha", Model: "m1"}); err != nil {
			return nil, err
		}
		for _, tok := range []string{"Hello ", "stream!"} {
			if err := onDelta(tok); err != nil {
				return nil, err
			}
		}
		return map[string]interface{}{
			"provider": "alpha",
			"model":    "m1",
			"usage":    map[string]interface{}{"completion_tokens": 2, "completion_time": 0.1, "total_tokens": 5},
		}, nil
	}

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"alpha": fp}, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	store := NewConfigStore(filepathJoinTemp(t, "providers.json"), filepathJoinTemp(t, "env.json"))
	srv := httptest.NewServer(buildMux(store, sched, db, NewAuthState(testStreamToken)))
	defer srv.Close()

	resp, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"hi","is_stream":true}`)
	if err != nil {
		t.Fatalf("POST /prompt: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type=%q, want text/event-stream", ct)
	}
	if xb := resp.Header.Get("X-Accel-Buffering"); xb != "no" {
		t.Fatalf("X-Accel-Buffering=%q, want no", xb)
	}

	parsed := readAllSSE(t, resp.Body)
	if len(parsed.comments) == 0 || parsed.comments[0] != "queued" {
		t.Fatalf("expected initial queued comment, got %v", parsed.comments)
	}
	if len(parsed.events) != 4 {
		t.Fatalf("expected 4 events (meta, delta, delta, done), got %+v", parsed.events)
	}
	if parsed.events[0].event != "meta" || parsed.events[0].data["provider"] != "alpha" {
		t.Fatalf("unexpected meta: %+v", parsed.events[0])
	}
	if parsed.events[1].event != "delta" || parsed.events[1].data["content"] != "Hello " ||
		parsed.events[2].event != "delta" || parsed.events[2].data["content"] != "stream!" {
		t.Fatalf("unexpected deltas: %+v %+v", parsed.events[1], parsed.events[2])
	}
	if parsed.events[3].event != "done" || parsed.events[3].data["trials"] != float64(1) {
		t.Fatalf("unexpected done: %+v", parsed.events[3])
	}

	// Confirm stream-only: job is NOT buffered in JobDB.
	jobID := parsed.events[0].data["job_id"].(string)
	poll, err := authedGet(srv.URL + "/response/" + jobID)
	if err != nil {
		t.Fatalf("GET /response: %v", err)
	}
	defer poll.Body.Close()
	if poll.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 for stream-only job, got %d", poll.StatusCode)
	}
}

func TestPromptStream_PreOutputFailoverAndMidStreamNoRetry(t *testing.T) {
	pFail := newFakeProvider("first", 10, 1, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1"}},
	})
	pFail.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		return nil, errors.New("upstream 429")
	}

	pGood := newFakeProvider("second", 1, 1, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m2"}},
	})
	pGood.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		_ = onStart(providers.StreamMeta{Provider: "second", Model: "m2"})
		_ = onDelta("recovered")
		return map[string]interface{}{"provider": "second", "model": "m2"}, nil
	}

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"first": pFail, "second": pGood}, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	store := NewConfigStore(filepathJoinTemp(t, "providers.json"), filepathJoinTemp(t, "env.json"))
	srv := httptest.NewServer(buildMux(store, sched, db, NewAuthState(testStreamToken)))
	defer srv.Close()

	resp, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"hi","is_stream":true}`)
	if err != nil {
		t.Fatalf("POST /prompt: %v", err)
	}
	defer resp.Body.Close()

	parsed := readAllSSE(t, resp.Body)
	if parsed.events[0].event != "meta" || parsed.events[0].data["provider"] != "second" {
		t.Fatalf("expected silent failover meta for second, got %+v", parsed.events)
	}
	last := parsed.events[len(parsed.events)-1]
	if last.event != "done" || last.data["trials"] != float64(2) {
		t.Fatalf("expected done with trials=2, got %+v", last)
	}

	// Mid-stream interruption must NOT retry another provider.
	var backupCalls atomic.Int32
	pInterrupt := newFakeProvider("interrupt", 10, 1, map[string][]providers.ModelSpec{"text/chat": {{ID: "m1"}}})
	pInterrupt.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		_ = onStart(providers.StreamMeta{Provider: "interrupt", Model: "m1"})
		_ = onDelta("half")
		return nil, providers.ErrStreamInterrupted
	}
	pBackup := newFakeProvider("backup", 1, 1, map[string][]providers.ModelSpec{"text/chat": {{ID: "m2"}}})
	pBackup.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		backupCalls.Add(1)
		return map[string]interface{}{"provider": "backup"}, nil
	}
	sched.SwapProviders(map[string]providers.Provider{"interrupt": pInterrupt, "backup": pBackup}, 4)

	resp2, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"hi","is_stream":true}`)
	if err != nil {
		t.Fatalf("POST /prompt #2: %v", err)
	}
	defer resp2.Body.Close()

	parsed2 := readAllSSE(t, resp2.Body)
	last2 := parsed2.events[len(parsed2.events)-1]
	if last2.event != "error" || last2.data["partial"] != true {
		t.Fatalf("expected partial error event, got %+v", parsed2.events)
	}
	if backupCalls.Load() != 0 {
		t.Fatalf("must not retry after partial stream output, backupCalls=%d", backupCalls.Load())
	}
}

func TestPromptStream_DisconnectCancelsAndFreesSlot(t *testing.T) {
	started := make(chan struct{})
	canceled := make(chan struct{})
	fp := newFakeProvider("slow", 1, 1, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1"}},
	})
	fp.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		_ = onStart(providers.StreamMeta{Provider: "slow", Model: "m1"})
		_ = onDelta("tick")
		close(started)
		<-ctx.Done()
		close(canceled)
		return nil, ctx.Err()
	}

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"slow": fp}, 4)
	runCtx, runCancel := context.WithCancel(context.Background())
	defer runCancel()
	go sched.RunWithContext(runCtx, db)

	store := NewConfigStore(filepathJoinTemp(t, "providers.json"), filepathJoinTemp(t, "env.json"))
	srv := httptest.NewServer(buildMux(store, sched, db, NewAuthState(testStreamToken)))
	defer srv.Close()

	reqCtx, reqCancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(reqCtx, http.MethodPost, srv.URL+"/prompt", bytes.NewBufferString(`{"origin":1,"prompt":"hi","is_stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+testStreamToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("stream never started")
	}

	reqCancel()
	_ = resp.Body.Close()

	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("upstream stream context was not canceled on disconnect")
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if fp.inFlight.Load() == 0 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("expected slot released after disconnect, inFlight=%d", fp.inFlight.Load())
}

func TestPromptStream_QueuesWhenBusyAndValidatesUpfront(t *testing.T) {
	origKeepAlive := streamKeepAliveInterval
	streamKeepAliveInterval = 25 * time.Millisecond
	defer func() { streamKeepAliveInterval = origKeepAlive }()

	gate := make(chan struct{})
	fp := newFakeProvider("single", 1, 1, map[string][]providers.ModelSpec{
		"text/chat": {{ID: "m1"}},
	})
	fp.streamFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool, onStart func(providers.StreamMeta) error, onDelta func(string) error) (map[string]interface{}, error) {
		_ = onStart(providers.StreamMeta{Provider: "single", Model: "m1"})
		_ = onDelta("done")
		return map[string]interface{}{"provider": "single", "model": "m1"}, nil
	}
	fp.execFn = func(ctx context.Context, prompt interface{}, taskType, responseType string, reasoning *bool) (map[string]interface{}, error) {
		<-gate
		return map[string]interface{}{"provider": "single", "content": "blocker"}, nil
	}

	db := NewJobDB()
	sched := NewScheduler(map[string]providers.Provider{"single": fp}, 4)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go sched.RunWithContext(ctx, db)

	store := NewConfigStore(filepathJoinTemp(t, "providers.json"), filepathJoinTemp(t, "env.json"))
	srv := httptest.NewServer(buildMux(store, sched, db, NewAuthState(testStreamToken)))
	defer srv.Close()

	// Unsupported request still returns 400 JSON even with is_stream=true.
	badResp, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"hi","task_type":"audio/tts","is_stream":true}`)
	if err != nil {
		t.Fatalf("bad POST: %v", err)
	}
	_ = badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for unsupported stream task_type, got %d", badResp.StatusCode)
	}

	// Non-streaming job still returns pending JSON and occupies the single slot.
	blockResp, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"block"}`)
	if err != nil {
		t.Fatalf("block POST: %v", err)
	}
	var blockBody map[string]string
	_ = json.NewDecoder(blockResp.Body).Decode(&blockBody)
	_ = blockResp.Body.Close()
	if blockResp.StatusCode != http.StatusOK || blockBody["status"] != "pending" {
		t.Fatalf("expected pending non-streaming response, got %d %+v", blockResp.StatusCode, blockBody)
	}

	deadline := time.Now().Add(2 * time.Second)
	for fp.inFlight.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}

	// Release slot shortly after stream request queues.
	go func() {
		time.Sleep(80 * time.Millisecond)
		close(gate)
	}()

	sResp, err := authedPost(srv.URL+"/prompt", `{"origin":1,"prompt":"hi","is_stream":true}`)
	if err != nil {
		t.Fatalf("stream POST: %v", err)
	}
	defer sResp.Body.Close()

	parsed := readAllSSE(t, sResp.Body)
	if len(parsed.comments) < 2 {
		t.Fatalf("expected queued keepalive comments while waiting, got %v", parsed.comments)
	}
	if parsed.events[len(parsed.events)-1].event != "done" {
		t.Fatalf("expected done after queued slot freed, got %+v", parsed.events)
	}
}

func filepathJoinTemp(t *testing.T, name string) string {
	t.Helper()
	return t.TempDir() + "/" + name
}
