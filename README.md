# Multi-AI Coordinator

A lightweight Go server that routes AI prompt requests across multiple LLM providers with automatic failover, priority queuing, and per-key rate-limit handling.

Designed to run on constrained hardware (1 GB VM). Idle memory usage is ~14 MB.

---

## How it works

### Overview

```
Client
  │
  │  POST /prompt  (returns job_id instantly)
  ▼
┌─────────────────────────────────────────────┐
│              HTTP Server (:8000)            │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│           Priority Queue (Scheduler)        │
│  Jobs sorted by priority (1=high, 3=low)   │
│  FIFO within same priority                 │
└─────┬───────────────────────────────────────┘
      │  Dispatches to first available provider
      ▼
┌──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
│  Groq    │  Cohere  │ DeepSeek │ Mistral  │OpenRouter│  Gemini  │
│ 60% jobs │ 20% jobs │ 10% jobs │  5% jobs │  3% jobs │  1% jobs │
└──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
      │
      │  Result stored in memory
      ▼
Client polls GET /response/{job_id} until done
```

### Request lifecycle

1. Client sends `POST /prompt` with their prompt and settings
2. Server creates a job, assigns a UUID, stores it as `"pending"` in memory, and pushes it into the priority queue
3. Server immediately responds with `{ "job_id": "...", "status": "pending" }` — **non-blocking**
4. The scheduler goroutine picks the job from the queue and dispatches it to the best available provider
5. If a provider fails (rate limit, timeout, error), the job is requeued and tried on a different provider — up to **4 trials**
6. Client polls `GET /response/{job_id}` until it gets a `200 OK` (done) or `500` (failed)

### Provider selection

Providers are chosen using **weighted random selection** from available (non-full, non-rate-limited) candidates:

| Provider   | Weight | Notes |
|------------|--------|-------|
| Groq       | 60%    | Fastest, gets majority of jobs |
| Cohere     | 20%    | Solid fallback |
| DeepSeek   | 10%    | High accuracy |
| Mistral    | 5%     | Fallback |
| OpenRouter | 3%     | Free models, 24h credit backoff |
| Gemini     | 1%     | Slower under burst load |

### Rate limit handling

- **429 responses** → that API key is marked unavailable for 60 seconds, next key is tried
- **OpenRouter 402** → credit exhausted, that key is marked unavailable for 24 hours
- All key rotation uses atomic round-robin so concurrent requests each get a different key

### Memory cleanup

Completed and failed jobs are automatically removed from memory **15 minutes** after creation. A background goroutine sweeps for expired jobs every minute.

---

## Configuration

### `ai.json`

Holds your API keys and model lists per provider. Structure:

```json
{
  "GROQ": {
    "api_keys": ["gsk_key1", "gsk_key2"],
    "models": {
      "text":   [{ "name": "llama-3.3-70b-versatile" }],
      "coding": [{ "name": "openai/gpt-oss-120b" }]
    }
  },
  "GEMINI": { ... },
  "COHERE": { ... },
  "MISTRAL": { ... },
  "DEEPSEEK": { ... },
  "OPENROUTER": {
    "api_keys": ["sk-or-key1"],
    "models": {
      "text":   [{ "id": "nvidia/nemotron-3-ultra-550b-a55b:free" }],
      "coding": [{ "id": "poolside/laguna-xs-2.1:free" }]
    }
  }
}
```

> **Note:** OpenRouter uses the `"id"` field for model selection, all others use `"name"`.

---

## API Reference

### `POST /prompt`

Queue a new AI job. Returns immediately with a job ID.

**Request body:**

```json
{
  "origin": 1,
  "prompt": "Explain how TCP works",
  "task_type": "text",
  "response_type": "json",
  "maxtoken": 500,
  "mintoken": null
}
```

| Field          | Type              | Required | Description |
|----------------|-------------------|----------|-------------|
| `origin`       | `int` (1–3)       | Yes      | Priority: `1` = highest, `3` = lowest |
| `prompt`       | `string` or `array` | Yes    | Plain string or OpenAI-style message array |
| `task_type`    | `string`          | No       | `"text"` (default) or `"coding"` |
| `response_type`| `string`          | No       | `"json"` (default) or `"text"` |
| `maxtoken`     | `int`             | No       | Guardrail — tells the AI not to exceed this token count |
| `mintoken`     | `int`             | No       | Optional minimum token hint |

**Response `200`:**

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending"
}
```

---

### `GET /response/{job_id}`

Poll for job result.

**Response `202`** — still processing, keep polling:
```json
{ "status": "pending", "job_id": "550e8400-..." }
```

**Response `200`** — completed:
```json
{
  "id": "chatcmpl-abc123",
  "content": "TCP is a connection-oriented protocol...",
  "model": "llama-3.3-70b-versatile",
  "provider": "groq",
  "res_type": "json",
  "usage": { "prompt_tokens": 12, "completion_tokens": 150 },
  "job_id": "550e8400-...",
  "trials": 1,
  "priority": 1,
  "tried_providers": ["groq"]
}
```

**Response `500`** — failed after all trials:
```json
{
  "error": "failed after max trials: groq: rate limit; cohere: timeout",
  "job_id": "550e8400-..."
}
```

---

### `GET /status`

Live health snapshot of the server.

**Response `200`:**
```json
{
  "status": "online",
  "queue_size": 3,
  "providers": {
    "groq": {
      "active_requests": 2,
      "max_concurrency": 12,
      "has_space": true,
      "total_keys": 4,
      "rate_limited_keys": 0,
      "available_keys": 4
    }
  }
}
```

---

## Running the server

### Option 1 — Run directly with Go

```bash
# From the project root
go run .
```

### Option 2 — Build a binary and run it

```bash
go build -o ais_server .
./ais_server
```

The server starts on port **8000**. Both `ai.json` and `.env` must be in the same directory you run from.

---

## Running with Docker

### 1. Build the image

```bash
docker build -t ais-server .
```

The final image is ~15–20 MB (built on `FROM scratch` — no OS inside).

### 2. Run the container

```bash
docker run -d \
  --name ais \
  --restart unless-stopped \
  -p 8000:8000 \
  -v $(pwd)/ai.json:/ai.json:ro \
  -v $(pwd)/.env:/.env:ro \
  ais-server
```

| Flag | Purpose |
|------|---------|
| `-d` | Run in background (detached) |
| `--restart unless-stopped` | Auto-restart on crash or VM reboot |
| `-p 8000:8000` | Expose port 8000 to the host |
| `-v $(pwd)/ai.json:/ai.json:ro` | Mount your config into the container (read-only) |
| `-v $(pwd)/.env:/.env:ro` | Mount your env file (read-only) |

> `ai.json` and `.env` are **never baked into the image** — they are mounted at runtime so your API keys stay off Docker Hub.

### 3. Useful Docker commands

```bash
# View live logs
docker logs -f ais

# Check memory and CPU usage
docker stats ais

# Stop the container
docker stop ais

# Start it again
docker start ais

# Remove it completely
docker rm -f ais
```

---

## Example: full polling flow (curl)

```bash
# 1. Submit a job
JOB=$(curl -s -X POST http://localhost:8000/prompt \
  -H "Content-Type: application/json" \
  -d '{"origin": 1, "prompt": "What is 2+2?", "task_type": "text", "response_type": "text"}')

echo $JOB
# {"job_id":"550e8400-...","status":"pending"}

JOB_ID=$(echo $JOB | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

# 2. Poll until done
while true; do
  RESULT=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/response/$JOB_ID)
  if [ "$RESULT" = "200" ]; then
    curl -s http://localhost:8000/response/$JOB_ID | python3 -m json.tool
    break
  fi
  echo "Still pending..."
  sleep 0.5
done
```
