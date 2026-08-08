"""
Aggressive load test — 100 concurrent requests to the /prompt endpoint.
Measures: success rate, latency (p50/p95/p99), throughput, and per-provider stats.
"""

import asyncio
import aiohttp
import time
import statistics
import json

SERVER_URL = "http://127.0.0.1:8000"
TOTAL_REQUESTS = 100
CONCURRENCY = 100  # all at once — maximum burst

PROMPT_PAYLOAD = {
    "origin": 1,
    "prompt": "Say hello and tell me which AI you are in one sentence.",
    "maxtoken": 50,
    "mintoken": 10,
}

async def send_request(session: aiohttp.ClientSession, req_id: int) -> dict:
    start = time.perf_counter()
    try:
        async with session.post(
            f"{SERVER_URL}/prompt",
            json=PROMPT_PAYLOAD,
            timeout=aiohttp.ClientTimeout(total=40),
        ) as resp:
            latency = time.perf_counter() - start
            body = await resp.json()
            return {
                "id": req_id,
                "status": resp.status,
                "latency": latency,
                "provider": body.get("provider", body.get("detail", "unknown")),
                "ok": resp.status == 200,
            }
    except Exception as e:
        latency = time.perf_counter() - start
        return {
            "id": req_id,
            "status": 0,
            "latency": latency,
            "provider": f"ERROR: {type(e).__name__}",
            "ok": False,
        }

async def run_test():
    print(f"\n{'='*60}")
    print(f"  LOAD TEST  —  {TOTAL_REQUESTS} requests  |  burst={CONCURRENCY}")
    print(f"{'='*60}\n")

    # Check server is up
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{SERVER_URL}/status", timeout=aiohttp.ClientTimeout(total=5)) as r:
                status_data = await r.json()
                print(f"Server status: {status_data}\n")
    except Exception as e:
        print(f"❌  Server not reachable: {e}")
        print("   Start it with:  venv/bin/uvicorn main:app --port 8000")
        return

    # Fire all requests
    connector = aiohttp.TCPConnector(limit=CONCURRENCY)
    async with aiohttp.ClientSession(connector=connector) as session:
        wall_start = time.perf_counter()
        tasks = [send_request(session, i) for i in range(TOTAL_REQUESTS)]
        results = await asyncio.gather(*tasks)
        wall_time = time.perf_counter() - wall_start

    # Analyse
    ok      = [r for r in results if r["ok"]]
    failed  = [r for r in results if not r["ok"]]
    latencies = [r["latency"] for r in ok]

    provider_counts: dict[str, int] = {}
    for r in ok:
        prov = r["provider"]
        provider_counts[prov] = provider_counts.get(prov, 0) + 1

    fail_reasons: dict[str, int] = {}
    for r in failed:
        reason = r["provider"]
        fail_reasons[reason] = fail_reasons.get(reason, 0) + 1

    print(f"{'─'*60}")
    print(f"  RESULTS")
    print(f"{'─'*60}")
    print(f"  Total requests   : {TOTAL_REQUESTS}")
    print(f"  ✅ Successes      : {len(ok)}  ({len(ok)/TOTAL_REQUESTS*100:.1f}%)")
    print(f"  ❌ Failures       : {len(failed)}  ({len(failed)/TOTAL_REQUESTS*100:.1f}%)")
    print(f"  Wall-clock time  : {wall_time:.2f}s")
    print(f"  Throughput       : {TOTAL_REQUESTS/wall_time:.1f} req/s")

    if latencies:
        latencies_sorted = sorted(latencies)
        print(f"\n  LATENCY (successful requests)")
        print(f"    Min   : {min(latencies):.2f}s")
        print(f"    p50   : {statistics.median(latencies):.2f}s")
        print(f"    p95   : {latencies_sorted[int(len(latencies_sorted)*0.95)]:.2f}s")
        print(f"    p99   : {latencies_sorted[int(len(latencies_sorted)*0.99)]:.2f}s")
        print(f"    Max   : {max(latencies):.2f}s")

    if provider_counts:
        print(f"\n  PROVIDER DISTRIBUTION (successes)")
        for prov, cnt in sorted(provider_counts.items(), key=lambda x: -x[1]):
            bar = "█" * cnt
            print(f"    {prov:<16} {cnt:>3}  {bar}")

    if fail_reasons:
        print(f"\n  FAILURE REASONS")
        for reason, cnt in fail_reasons.items():
            print(f"    [{cnt}x] {reason}")

    print(f"\n{'='*60}\n")

if __name__ == "__main__":
    asyncio.run(run_test())
