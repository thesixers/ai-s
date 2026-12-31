# Multi-AI Coordinator

A lightweight Go server that routes AI prompt requests across dynamically configured LLM providers with priority queuing, weighted selection, automatic failover, and hot reload.

Designed for constrained hardware (1 GB VM). Idle memory usage is ~14 MB.

---

## How it works

```
Client
  │
  │  POST /prompt  (returns job_id immediately)
  ▼
┌─────────────────────────────────────────────┐
│              HTTP Server (:8000)            │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│           Priority Queue (Scheduler)        │
│  Jobs sorted by origin (1=high, 3=low)      │
│  FIFO within the same priority              │
└─────────────────────┬───────────────────────┘
                      │  Weighted random selection across enabled
                      │  providers with available capacity & weight > 0
                      ▼
        Dynamic providers from config/providers.json
        (drivers: openai, cohere_v2, gemini_interactions)
                      │
                      │  Result stored in memory (15m TTL)
                      ▼
        Client polls GET /response/{job_id}
```

1. `POST /prompt` creates a job UUID, records it as `"pending"`, enqueues it, and returns immediately.
2. The scheduler dispatches jobs across enabled providers whose configured `weight` is greater than `0`, respecting each provider's total `max_concurrency` and key health.
3. On failure, the job is retried on another eligible provider according to configured `error_rules`.
4. Clients poll `GET /response/{job_id}` until `200` (completed) or `500` (failed).
5. Completed and failed jobs expire from memory after **15 minutes** (cleanup runs every minute).

---

## Configuration

Configuration is fully JSON-driven under `config/` — `.env` and `ai.json` are no longer used:

- **`config/providers.json`** — server settings, defaults, provider definitions, routing weights, drivers, error rules, and models (tracked in Git).
- **`config/env.json`** — secrets: `reload_token` and API keys per provider (ignored by Git and Docker).

### `config/providers.json`

```json
{
  "server": {
    "port": 8000,
    "job_ttl_minutes": 15,
    "cleanup_interval_seconds": 60,
    "max_trials": 4
  },
  "defaults": {
    "timeout_seconds": 30,
    "rate_limit_seconds": 60,
    "retry_delay_seconds": 2
  },
  "providers": {
    "example-cloud": {
      "enabled": true,
      "driver": "openai",
      "endpoint": "https://api.example.com/v1/chat/completions",
      "auth": {
        "type": "header",
        "header": "Authorization",
        "prefix": "Bearer "
      },
      "headers": {},
      "max_concurrency": 8,
      "weight": 0.50,
      "timeout_seconds": 30,
      "rate_limit_seconds": 60,
      "retry_delay_seconds": 2,
      "default_params": {},
      "error_rules": [
        {
          "status": 402,
          "keywords": ["insufficient credits", "billing"],
          "backoff_seconds": 86400
        }
      ],
      "models": {
        "text/chat": [
          { "id": "example-chat-model", "reasoning": false },
          { "id": "example-reasoner", "reasoning": true }
        ],
        "audio/tts": [
          { "id": "example-tts-model" }
        ],
        "audio/stt": [
          { "id": "example-stt-model" }
        ],
        "guard": [
          { "id": "example-guard-model" }
        ]
      }
    },
    "local-server": {
      "enabled": true,
      "driver": "openai",
      "endpoint": "http://127.0.0.1:11434/v1/chat/completions",
      "auth": {
        "type": "none"
      },
      "headers": {},
      "max_concurrency": 2,
      "weight": 0,
      "timeout_seconds": 120,
      "default_params": {},
      "error_rules": [],
      "models": {
        "text/chat": [
          { "id": "local-model", "reasoning": false }
        ]
      }
    }
  }
}
```

| Field | Description |
|-------|-------------|
| `server` | `port` (`8000`), `job_ttl_minutes` (`15`), `cleanup_interval_seconds` (`60`), `max_trials` (`4`). |
| `defaults` | Shared fallback timings applied when omitted: `timeout_seconds` (`30`), `rate_limit_seconds` (`60`), `retry_delay_seconds` (`2`). |
| `enabled` | Enables or disables the provider without deleting its definition. |
| `driver` | Request/response adapter: `openai`, `cohere_v2`, or `gemini_interactions`. |
| `endpoint` | Target API URL for the provider. |
| `auth` | Authentication config: `type` (`"header"` default, or `"none"` for keyless local servers), `header`, and `prefix` (defaults per driver when `header` is omitted). |
| `headers` | Optional extra HTTP headers sent with each request. |
| `max_concurrency` | Total concurrent in-flight requests allowed for the provider. |
| `weight` | Routing weight for weighted random selection (`0` ignores the provider). |
| `timeout_seconds` | Per-request timeout in seconds. |
| `rate_limit_seconds` | Default cooldown in seconds after HTTP `429`. |
| `retry_delay_seconds` | Delay between key-rotation attempts in seconds (context-cancellable). |
| `default_params` | Provider-specific default payload parameters. |
| `error_rules` | Rules `{ status, keywords, backoff_seconds }` mapping status codes or case-insensitive error substrings to key cooldown durations. |
| `models` | Models grouped by task type (e.g., `text/chat`, `audio/tts`, `audio/stt`, `guard`). Each entry is an object with `id`, optional `reasoning` boolean, and model metadata. |

### `config/env.json`

Keep this file private (listed in `.gitignore` and `.dockerignore`):

```json
{
  "reload_token": "replace-with-a-strong-random-token",
  "keys": {
    "example-cloud": ["sk-key-1", "sk-key-2"]
  }
}
```

| Field | Description |
|-------|-------------|
| `reload_token` | Bearer token required by **all** endpoints (`POST /prompt`, `GET /response/{job_id}`, `GET /status`, `POST /reload`, `POST /providers`, `PATCH /providers/{name}`, `DELETE /providers/{name}`, `DELETE /providers/{name}/models`). If unset/empty, every endpoint returns `503`. |
| `keys` | Map of provider name to an array of API keys rotated across requests. Not required for providers with `auth.type: "none"`. |

---

## API Reference

All endpoints require `Authorization: Bearer <reload_token>` (`503` if `reload_token` is unset in `config/env.json`, `401` if missing or invalid).

### `POST /prompt`

Enqueue a new AI job and return immediately.

**Request body:**

```json
{
  "origin": 1,
  "prompt": "Explain how TCP works",
  "task_type": "text/chat",
  "response_type": "json",
  "reasoning": false,
  "maxtoken": 500,
  "mintoken": null
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `origin` | `int` (`1`–`3`) | Yes | Priority: `1` = highest, `3` = lowest. |
| `prompt` | `string` or `array` | Yes | Plain string or OpenAI-style message array. |
| `task_type` | `string` | No | Model category to route to; defaults to `"text/chat"` (e.g., `"text/chat"`, `"audio/tts"`, `"audio/stt"`, `"guard"`). |
| `response_type` | `string` | No | Output format; defaults to `"json"`. |
| `reasoning` | `bool` | No | Optional filter to select reasoning-capable (`true`) or non-reasoning (`false`) models. |
| `is_stream` | `bool` | No | Optional; `true` streams SSE (`text/event-stream`) directly on this HTTP connection instead of returning a `job_id`. Streamed jobs are not buffered in memory (`GET /response/{job_id}` returns `404`). |
| `maxtoken` | `int` | No | Optional maximum token limit. |
| `mintoken` | `int` | No | Optional minimum token hint. |

**Response `200` (`is_stream: false` / omitted):**

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending"
}
```

**Response `200` (`is_stream: true`, `Content-Type: text/event-stream`):**

No WebSocket is needed — read SSE lines over plain HTTP (e.g. `curl -N` or JS `fetch()` + `res.body.getReader()`). While waiting in the priority queue for a free slot, the server sends `: queued` keepalive comments.

```text
: queued

event: meta
data: {"job_id":"550e8400-...","provider":"example-cloud","model":"example-chat-model","trial":1}

event: delta
data: {"content":"TCP is "}

event: done
data: {"id":"...","model":"...","provider":"example-cloud","usage":{"completion_tokens":42,"completion_time":0.61,"total_tokens":58},"job_id":"550e8400-...","trials":1,"priority":1,"tried_providers":["example-cloud"]}
```

- Errors **before** the first chunk trigger silent key rotation / provider failover.
- Errors **after** output starts emit `event: error` with `"partial": true` and close without retrying another provider.
- Disconnecting cancels the upstream request immediately and frees the concurrency slot.

---

### `GET /response/{job_id}`

Poll for the result of a queued job.

**Response `202`** — still processing:

```json
{ "status": "pending", "job_id": "550e8400-e29b-41d4-a716-446655440000" }
```

**Response `200`** — completed:

```json
{
  "id": "chatcmpl-abc123",
  "content": "TCP is a connection-oriented protocol...",
  "model": "example-chat-model",
  "provider": "example-cloud",
  "res_type": "json",
  "usage": {
    "completion_tokens": 150,
    "completion_time": 0.84,
    "total_tokens": 162
  },
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "trials": 1,
  "priority": 1,
  "tried_providers": ["example-cloud"]
}
```

**Response `500`** — failed after all trials:

```json
{
  "error": "failed after max trials: ...",
  "job_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

---

### `GET /status`

Returns live server status, current queue size, and per-provider capacity and key availability.

- Requires `Authorization: Bearer <reload_token>`.
- Returns **`503 Service Unavailable`** if `reload_token` is unset.
- Returns **`401 Unauthorized`** if the token is missing or invalid.

```bash
curl http://localhost:8000/status \
  -H "Authorization: Bearer $RELOAD_TOKEN"
```

---

### `POST /reload`

Reloads `config/providers.json` and `config/env.json` from disk without restarting the server.

- Requires `Authorization: Bearer <reload_token>`.
- Returns **`503 Service Unavailable`** if `reload_token` is unset ("no token, no reload").
- Returns **`401 Unauthorized`** if the token is missing or invalid.

```bash
curl -X POST http://localhost:8000/reload \
  -H "Authorization: Bearer $RELOAD_TOKEN"
```

---

### `POST /providers`

Upserts a provider configuration and optional API keys, then hot-reloads the running server.

- Requires `Authorization: Bearer <reload_token>` (same `503` / `401` behavior as `POST /reload`).
- Accepts `name`, `provider` object, and optional `api_keys` array.
- Merges models by `id` and deduplicates API keys.
- Validates the resulting config, writes atomically (temp file + rename) inside `config/`, and auto-reloads.

```bash
curl -X POST http://localhost:8000/providers \
  -H "Authorization: Bearer $RELOAD_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "example-cloud",
    "provider": {
      "enabled": true,
      "driver": "openai",
      "endpoint": "https://api.example.com/v1/chat/completions",
      "auth": { "type": "header", "header": "Authorization", "prefix": "Bearer " },
      "max_concurrency": 8,
      "weight": 0.50,
      "timeout_seconds": 30,
      "models": {
        "text/chat": [{ "id": "new-model-id", "reasoning": false }]
      }
    },
    "api_keys": ["sk-new-key"]
  }'
```

---

### `PATCH /providers/{name}`

Updates an existing provider (returns `404` if not found), merges any supplied models by `id`, deduplicates appended `api_keys`, persists atomically, and hot-reloads.

```bash
curl -X PATCH http://localhost:8000/providers/example-cloud \
  -H "Authorization: Bearer $RELOAD_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": { "weight": 0.25 },
    "api_keys": ["sk-extra-key"]
  }'
```

---

### `DELETE /providers/{name}`

Removes a provider from `config/providers.json` and deletes its keys from `config/env.json` (pass `?keep_keys=true` to retain keys), then hot-reloads.

```bash
curl -X DELETE http://localhost:8000/providers/example-cloud \
  -H "Authorization: Bearer $RELOAD_TOKEN"
```

---

### `DELETE /providers/{name}/models`

Removes a single model by `id` from a provider's `task_type` group (cleans up the group if empty) and hot-reloads.

```bash
curl -X DELETE "http://localhost:8000/providers/example-cloud/models?task_type=text/chat&id=old-model-id" \
  -H "Authorization: Bearer $RELOAD_TOKEN"
```

---

## Local development & testing

```bash
# Run directly
go run .

# Run tests with race detector
go test -race ./...

# Build binary
go build -o ais_server .
./ais_server
```

The server listens on port **8000** and expects `config/providers.json` and `config/env.json` relative to the working directory.

---

## Running with Docker

### 1. Build the image

```bash
docker build -t hkai-ai:latest .
```

The image uses a `FROM scratch` final stage (~15–20 MB) containing the static `ais_server` binary and `/etc/ssl/certs/ca-certificates.crt` from the `golang:1.26` builder stage so outbound HTTPS calls pass TLS verification. `config/env.json` is excluded via `.dockerignore` and never baked into the image.

### 2. Run the container

```bash
./docker.sh
```

Or run directly:

```bash
docker run \
  -p 8000:8000 \
  --name ais_server \
  -v "$(pwd)/config:/app/config" \
  hkai-ai:latest
```

> **Why mount `config/` writable instead of mounting a single file?**
> `POST /providers` updates configuration atomically by writing a temporary file and renaming it inside `/app/config`. Mounting a single file directly causes Docker to fail atomic renames with `EBUSY`.

### 3. Useful Docker commands

```bash
docker logs -f ais_server
docker stats ais_server
docker stop ais_server
docker start ais_server
docker rm -f ais_server
```

---

## Example: full polling flow (curl)

```bash
# 1. Submit a job
JOB=$(curl -s -X POST http://localhost:8000/prompt \
  -H "Content-Type: application/json" \
  -d '{"origin": 1, "prompt": "What is 2+2?", "task_type": "text/chat", "response_type": "json"}')

echo "$JOB"
# {"job_id":"550e8400-...","status":"pending"}

JOB_ID=$(echo "$JOB" | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

# 2. Poll until done
while true; do
  STATUS=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:8000/response/$JOB_ID")
  if [ "$STATUS" = "200" ]; then
    curl -s "http://localhost:8000/response/$JOB_ID" | python3 -m json.tool
    break
  fi
  echo "Still pending..."
  sleep 0.5
done
```
