from pathlib import Path
import sys
import json
import time
import threading
import httpx

sys.path.append(str(Path(__file__).resolve().parent.parent))

_RATE_LIMIT_KEYWORDS = ("429", "rate limit", "rate_limit", "too many requests", "ratelimit", "rate_limited")

def _is_rate_limit_error(e: Exception) -> bool:
    return any(kw in str(e).lower() for kw in _RATE_LIMIT_KEYWORDS)

class DeepSeekProvider:
    def __init__(self, api_key: str = None, max_concurrency: int = 2):
        keys = []
        if api_key:
            keys = [api_key]
        else:
            config_path = Path(__file__).resolve().parent.parent / "ai.json"
            if config_path.exists():
                try:
                    with open(config_path) as f:
                        config = json.load(f)
                    keys = [k for k in config.get("DEEPSEEK", {}).get("api_keys", []) if k]
                except Exception:
                    pass

        self.keys = keys
        # We don't initialize SDK client, we will use httpx directly
        self.clients = keys  # clients list is just the API keys
        self.active_requests = 0
        self.max_concurrency = max_concurrency
        self._key_index = 0
        self._key_lock = threading.Lock()
        # Maps key index -> epoch time when rate limit expires
        self._rate_limited_until: dict[int, float] = {}

    def _next_available(self) -> tuple[int, str] | tuple[None, None]:
        """Pick the next available key in round-robin order and advance the index
        atomically, so concurrent jobs each get a different key."""
        now = time.time()
        with self._key_lock:
            n = len(self.clients)
            for offset in range(n):
                idx = (self._key_index + offset) % n
                if self._rate_limited_until.get(idx, 0) <= now:
                    # Advance NOW — next caller gets the following key
                    self._key_index = (idx + 1) % n
                    return idx, self.clients[idx]
        return None, None

    def _mark_rate_limited(self, key_idx: int, backoff: float = 60.0):
        with self._key_lock:
            self._rate_limited_until[key_idx] = time.time() + backoff
            self._key_index = (key_idx + 1) % max(len(self.clients), 1)

    def has_space(self) -> bool:
        if self.active_requests >= self.max_concurrency:
            return False
        if not self.clients:
            return False
        now = time.time()
        return any(self._rate_limited_until.get(i, 0) <= now for i in range(len(self.clients)))

    def execute(self, input_text: str, maxtoken: int = None, mintoken: int = None) -> dict:
        if not self.clients:
            raise Exception("DeepSeek: no API keys configured in ai.json")

        self.active_requests += 1
        last_error: Exception | None = None
        tried: set[int] = set()

        try:
            while len(tried) < len(self.clients):
                key_idx, api_key = self._next_available()

                if api_key is None or key_idx in tried:
                    time.sleep(2)
                    key_idx, api_key = self._next_available()
                    if api_key is None or key_idx in tried:
                        break

                tried.add(key_idx)
                try:
                    # Construct request
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json"
                    }
                    payload = {
                        "model": "deepseek-chat",
                        "messages": [{"role": "user", "content": input_text.replace("__ainame__", "deepseek")}],
                    }
                    if maxtoken is not None:
                        payload["max_tokens"] = maxtoken

                    response = httpx.post(
                        "https://api.deepseek.com/chat/completions",
                        json=payload,
                        headers=headers,
                        timeout=30.0
                    )

                    if response.status_code == 429:
                        raise Exception(f"429 Rate Limit Exceeded: {response.text}")
                    elif response.status_code != 200:
                        raise Exception(f"DeepSeek API Error (Status {response.status_code}): {response.text}")

                    data = response.json()

                    return {
                        "id": data.get("id", ""),
                        "content": data["choices"][0]["message"]["content"].replace("```json", "").replace("```", ""),
                        "model": data.get("model", "deepseek-chat"),
                        "created": data.get("created", int(time.time())),
                        "usage": data.get("usage", {}),
                        "res_type": "text",
                        "provider": "deepseek"
                    }
                except Exception as e:
                    if _is_rate_limit_error(e):
                        last_error = e
                        self._mark_rate_limited(key_idx, backoff=60.0)
                        time.sleep(2)
                        continue
                    raise

            raise Exception(f"DeepSeek: all {len(self.clients)} key(s) rate-limited. Last: {last_error}")
        finally:
            self.active_requests -= 1

def deepseek_ai(input: str):
    """Calls the DeepSeek AI using a default provider instance."""
    return DeepSeekProvider().execute(input)

if __name__ == "__main__":
    from shared.utils import to_json, input
    print(to_json(deepseek_ai(input)))
