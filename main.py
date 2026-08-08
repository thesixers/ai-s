import asyncio
import logging
import time
import uuid
from typing import Set, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from providers.gemini import GeminiProvider
from providers.groqai import GroqProvider
from providers.cohereai import CohereProvider
from providers.mistral import MistralProvider
from providers.openrouterai import OpenRouterProvider
from providers.deepseek import DeepSeekProvider

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("coordinator")

app = FastAPI(title="Multi-AI Coordinator Server")

import random

# Constants
CONCURRENCY_LIMIT = 2
MAX_TRIALS = 4
TIMEOUT_SECONDS = 8.0

# How often each provider is chosen as the FIRST trial for a new job.
# Groq is fastest (sub-2s) so it gets the lion's share.
# DeepSeek has second priority (0.25).
# Weights are relative — they are normalised automatically by random.choices().
PROVIDER_WEIGHTS: Dict[str, float] = {
    "groq":       0.56,  # 1st — fastest, gets majority of jobs
    "cohere":     0.20,  # 2nd — solid fallback
    "deepseek":   0.15,  # 3rd — fast, high accuracy, low cost
    "mistral":    0.04,  # 4th — fallback
    "openrouter": 0.03,  # 6th — daily cap, last resort
    "gemini":     0.01,  # 5th — slow under burst
}

# Concurrent slots per API key for each provider.
# Default is CONCURRENCY_LIMIT (2). Override per provider as needed.
CONCURRENCY_PER_KEY: Dict[str, int] = {
    "groq": 3,  # Groq is fast enough to handle 3 concurrent calls per key
}

# Initialize providers
providers: Dict[str, Any] = {}
active_counts: Dict[str, int] = {}

for name, provider_class in [
    ("gemini", GeminiProvider),
    ("groq", GroqProvider),
    ("cohere", CohereProvider),
    ("mistral", MistralProvider),
    ("openrouter", OpenRouterProvider),
    ("deepseek", DeepSeekProvider),
]:
    try:
        p = provider_class(max_concurrency=CONCURRENCY_LIMIT)
        # Scale concurrency: slots_per_key * num_keys (provider-specific override supported)
        slots_per_key = CONCURRENCY_PER_KEY.get(name, CONCURRENCY_LIMIT)
        p.max_concurrency = slots_per_key * len(p.keys)
        providers[name] = p
        active_counts[name] = 0
        logger.info(f"Initialized provider: {name} ({len(p.keys)} key(s), {slots_per_key} slots/key, max_concurrency={p.max_concurrency})")
    except Exception as e:
        logger.warning(f"Failed to initialize provider {name}: {e}")

# Global state
queue = asyncio.PriorityQueue()
provider_free_event = asyncio.Event()

class Job:
    def __init__(self, prompt: str, maxtoken: int, mintoken: int, priority: int):
        self.id = str(uuid.uuid4())
        self.prompt = prompt
        self.maxtoken = maxtoken
        self.mintoken = mintoken
        self.priority = priority
        self.future = asyncio.get_running_loop().create_future()
        self.trials = 0
        self.tried_providers: Set[str] = set()
        self.errors = []

class PromptRequest(BaseModel):
    origin: int = Field(..., ge=1, le=3, description="Priority: 1 (fast/highest) to 3 (least)")
    prompt: str
    maxtoken: int = Field(None, description="Maximum tokens to be used")
    mintoken: int = Field(None, description="Minimum tokens to be used")

@app.on_event("startup")
async def startup_event():
    # Set default executor to a larger pool size to avoid thread starvation under load
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=64))
    # Start the scheduler background task
    asyncio.create_task(scheduler_loop())
    logger.info("Background scheduler started with 64 thread workers.")

async def execute_job_on_provider(job: Job, provider_name: str, arrival_time: float):
    provider = providers[provider_name]
    
    logger.info(f"Dispatching Job {job.id} (Trial {job.trials}) to provider '{provider_name}'. Queue size: {queue.qsize()}")
    
    start_time = time.time()
    try:
        # Call provider in a thread pool with 8s timeout
        result = await asyncio.wait_for(
            asyncio.to_thread(provider.execute, job.prompt, job.maxtoken, job.mintoken),
            timeout=TIMEOUT_SECONDS
        )
        duration = time.time() - start_time
        logger.info(f"Job {job.id} completed successfully by '{provider_name}' in {duration:.2f}s.")
        if not job.future.done():
            job.future.set_result(result)
    except asyncio.TimeoutError:
        duration = time.time() - start_time
        logger.warning(f"Job {job.id} on '{provider_name}' timed out after {duration:.2f}s (Limit: {TIMEOUT_SECONDS}s).")
        await handle_job_failure(job, provider_name, "Timeout", arrival_time)
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"Job {job.id} on '{provider_name}' failed after {duration:.2f}s: {e}")
        await handle_job_failure(job, provider_name, str(e), arrival_time)
    finally:
        active_counts[provider_name] -= 1
        provider_free_event.set()

async def handle_job_failure(job: Job, provider_name: str, error_msg: str, arrival_time: float):
    job.errors.append(f"{provider_name}: {error_msg}")
    
    if job.trials < MAX_TRIALS:
        logger.info(f"Re-queueing Job {job.id} (Trial count: {job.trials}/{MAX_TRIALS})")
        # Put back in the priority queue, preserving original arrival time
        await queue.put((job.priority, arrival_time, job))
    else:
        logger.error(f"Job {job.id} failed after {MAX_TRIALS} trials. Errors: {job.errors}")
        if not job.future.done():
            job.future.set_exception(Exception(f"Failed after {MAX_TRIALS} trials. Detail: {'; '.join(job.errors)}"))

async def scheduler_loop():
    while True:
        try:
            # Wait for next item in priority queue
            priority, arrival_time, job = await queue.get()
            
            if job.future.done():
                queue.task_done()
                continue
            
            # Find an available provider that has space
            provider_name = None
            while True:
                # Find providers that have space and haven't been tried yet for this job
                # Uses provider.has_space() which now also checks key rate-limit state.
                # Selection is weighted so Groq (fastest) is preferred as first choice.
                available_untried = [
                    name for name, p in providers.items()
                    if p.has_space() and name not in job.tried_providers
                ]

                if available_untried:
                    weights = [PROVIDER_WEIGHTS.get(n, 1.0) for n in available_untried]
                    provider_name = random.choices(available_untried, weights=weights, k=1)[0]
                    break

                # All untried providers are at capacity — allow retrying any that has space
                available_any = [
                    name for name, p in providers.items()
                    if p.has_space()
                ]
                if available_any:
                    weights = [PROVIDER_WEIGHTS.get(n, 1.0) for n in available_any]
                    provider_name = random.choices(available_any, weights=weights, k=1)[0]
                    break
                
                # Wait until a provider slot is freed
                provider_free_event.clear()
                await provider_free_event.wait()
            # Start job execution
            active_counts[provider_name] += 1
            job.tried_providers.add(provider_name)
            job.trials += 1
            asyncio.create_task(execute_job_on_provider(job, provider_name, arrival_time))
            queue.task_done()
            
        except Exception as e:
            logger.error(f"Error in scheduler loop: {e}")
            await asyncio.sleep(1)

@app.post("/prompt")
async def prompt_endpoint(req: PromptRequest):
    # Check if we have at least one active provider
    if not providers:
        raise HTTPException(status_code=503, detail="No AI providers are initialized or available.")
        
    job = Job(
        prompt=req.prompt,
        maxtoken=req.maxtoken,
        mintoken=req.mintoken,
        priority=req.origin
    )
    
    arrival_time = time.time()
    await queue.put((req.origin, arrival_time, job))
    
    logger.info(f"Queued Job {job.id} (Priority: {req.origin}). Queue size: {queue.qsize()}")
    
    try:
        result = await job.future
        if isinstance(result, dict):
            result["trials"] = job.trials
            result["tried_providers"] = list(job.tried_providers)
            result["job_id"] = job.id
            result["priority"] = job.priority
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def status_endpoint():
    import time as _time
    provider_status = {}
    for name, provider in providers.items():
        now = _time.time()
        num_keys = len(provider.clients)
        rate_limited_keys = sum(
            1 for i in range(num_keys)
            if provider._rate_limited_until.get(i, 0) > now
        )
        provider_status[name] = {
            "active_requests": provider.active_requests,
            "max_concurrency": provider.max_concurrency,
            "has_space": provider.has_space(),
            "total_keys": num_keys,
            "rate_limited_keys": rate_limited_keys,
            "available_keys": num_keys - rate_limited_keys,
        }

    return {
        "status": "online",
        "queue_size": queue.qsize(),
        "concurrency_limit_per_provider": CONCURRENCY_LIMIT,
        "providers": provider_status
    }