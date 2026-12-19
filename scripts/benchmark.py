from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any

import httpx


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


async def _ensure_table_and_seed(
    client: httpx.AsyncClient,
    table: str,
    seed_keys: int,
    write_w: int | None,
) -> None:
    resp = await client.post(
        "/tables",
        json={"name": table, "partition_key_name": "key", "description": "Benchmark table"},
    )
    if resp.status_code not in (201, 409):
        resp.raise_for_status()

    params = {"w": write_w} if write_w is not None else {}
    for i in range(seed_keys):
        await client.post(
            f"/tables/{table}/items",
            params=params,
            json={"partition_key": f"bench-{i}", "value": {"seed": i}},
        )


async def run_benchmark(
    base_url: str,
    label: str,
    total_requests: int,
    concurrency: int,
    write_ratio: float,
    seed_keys: int,
    w: int | None,
    r: int | None,
    table: str,
) -> dict[str, Any]:
    rng = random.Random(42)
    latencies_ms: list[float] = []
    read_latencies_ms: list[float] = []
    write_latencies_ms: list[float] = []
    errors = 0

    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency * 2)

    async with httpx.AsyncClient(base_url=base_url, timeout=15.0, limits=limits) as client:
        await _ensure_table_and_seed(client, table, seed_keys, w)

        async def _one_op(op_idx: int) -> None:
            nonlocal errors
            is_write = rng.random() < write_ratio
            key = f"bench-{rng.randrange(seed_keys)}"
            async with semaphore:
                t0 = time.perf_counter()
                try:
                    if is_write:
                        params = {"w": w} if w is not None else {}
                        resp = await client.put(
                            f"/tables/{table}/items",
                            params=params,
                            json={"partition_key": key, "value": {"op": op_idx, "payload": "x" * 64}},
                        )
                    else:
                        params = {"partition_key": key}
                        if r is not None:
                            params["r"] = r
                        resp = await client.get(f"/tables/{table}/items", params=params)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code >= 400:
                        errors += 1
                        return
                    latencies_ms.append(elapsed_ms)
                    if is_write:
                        write_latencies_ms.append(elapsed_ms)
                    else:
                        read_latencies_ms.append(elapsed_ms)
                except httpx.HTTPError:
                    errors += 1

        started = time.perf_counter()
        await asyncio.gather(*(_one_op(i) for i in range(total_requests)))
        duration_s = time.perf_counter() - started

    completed = len(latencies_ms)
    summary: dict[str, Any] = {
        "label": label,
        "requests": total_requests,
        "completed": completed,
        "errors": errors,
        "error_rate_pct": round((errors / max(1, total_requests)) * 100.0, 2),
        "duration_s": round(duration_s, 3),
        "throughput_ops_s": round(completed / max(duration_s, 1e-6), 2),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "latency_p99_ms": round(_percentile(latencies_ms, 99), 2),
        "latency_avg_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "read_p95_ms": round(_percentile(read_latencies_ms, 95), 2),
        "write_p95_ms": round(_percentile(write_latencies_ms, 95), 2),
        "w": w,
        "r": r,
        "concurrency": concurrency,
        "write_ratio": write_ratio,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark coordinator read/write latency and throughput.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--label", required=True)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--write-ratio", type=float, default=0.3)
    parser.add_argument("--seed-keys", type=int, default=100)
    parser.add_argument("--w", type=int, default=None)
    parser.add_argument("--r", type=int, default=None)
    parser.add_argument("--table", default="bench_kv")
    parser.add_argument("--out", default=None, help="Optional JSONL file to append result")
    args = parser.parse_args()

    result = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            label=args.label,
            total_requests=args.requests,
            concurrency=args.concurrency,
            write_ratio=args.write_ratio,
            seed_keys=args.seed_keys,
            w=args.w,
            r=args.r,
            table=args.table,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        path = Path(args.out)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()