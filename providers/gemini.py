from pathlib import Path
import sys
import json
import time
import threading

sys.path.append(str(Path(__file__).resolve().parent.parent))

from google import genai
from pydantic import BaseModel

_RATE_LIMIT_KEYWORDS = ("429", "rate limit", "rate_limit", "too many requests", "ratelimit", "quota", "resource_exhausted")

def _is_rate_limit_error(e: Exception) -> bool:
    return any(kw in str(e).lower() for kw in _RATE_LIMIT_KEYWORDS)

class Response(BaseModel):
    response: str
    provider: str

class GeminiProvider:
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
                    keys = [k for k in config.get("GEMINI", {}).get("api_keys", []) if k]
                except Exception:
                    pass

        self.keys = keys
        self.clients = [genai.Client(api_key=k) for k in keys]
        self.active_requests = 0
        self.max_concurrency = max_concurrency
        self._key_index = 0
        self._key_lock = threading.Lock()
        self._rate_limited_until: dict[int, float] = {}

    def _next_available(self) -> tuple[int, object] | tuple[None, None]:
        now = time.time()
        with self._key_lock:
            n = len(self.clients)
            for offset in range(n):
                idx = (self._key_index + offset) % n
                if self._rate_limited_until.get(idx, 0) <= now:
                    self._key_index = (idx + 1) % n  # Advance NOW — next job gets a different key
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
            raise Exception("Gemini: no API keys configured in ai.json")

        self.active_requests += 1
        last_error: Exception | None = None
        tried: set[int] = set()

        try:
            while len(tried) < len(self.clients):
                key_idx, client = self._next_available()

                if client is None or key_idx in tried:
                    time.sleep(2)
                    key_idx, client = self._next_available()
                    if client is None or key_idx in tried:
                        break

                tried.add(key_idx)
                try:
                    kwargs = {
                        "model": "gemini-2.5-flash",
                        "input": input_text.replace("__ainame__", "gemini"),
                        "response_format": {
                            "mime_type": "application/json",
                            "schema_": Response.model_json_schema(),
                        },
                    }
                    # Note: client.interactions.create() does not accept a 'config'
                    # kwarg in this SDK version — maxtoken is handled at the prompt level

                    response = client.interactions.create(**kwargs)
                    data = response.model_dump()

                    with self._key_lock:
                        self._key_index = (key_idx + 1) % len(self.clients)

                    return {
                        "id": data["id"],
                        "content": data["output_text"].replace("```json", "").replace("```", ""),
                        "model": data["model"],
                        "created": data["created"],
                        "usage": data["usage"],
                        "res_type": "text",
                        "provider": "gemini"
                    }
                except Exception as e:
                    if _is_rate_limit_error(e):
                        last_error = e
                        self._mark_rate_limited(key_idx, backoff=60.0)
                        time.sleep(2)
                        continue
                    raise

            raise Exception(f"Gemini: all {len(self.clients)} key(s) rate-limited. Last: {last_error}")
        finally:
            self.active_requests -= 1


def gemini_ai(input: str):
    """Calls the Gemini AI using a default provider instance."""
    return GeminiProvider().execute(input)

if __name__ == "__main__":
    from shared.utils import to_json, input
    print(to_json(gemini_ai(input)))
