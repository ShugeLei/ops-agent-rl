"""Serving benchmark: end-to-end ticket latency and throughput at a given concurrency,
plus cost per ticket for a GPU-hour price or an API token price.

    python scripts/bench_serving.py --model ops-agent-8b --concurrency 32 --n 256 --gpu-usd-per-hour 1.10
    OPENAI_BASE_URL=... python scripts/bench_serving.py --model gpt-4.1 --concurrency 16 --n 128 \
        --usd-per-1m-input 2.0 --usd-per-1m-output 8.0
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.agent_loop import PROTOCOLS, run_episode  # noqa: E402
from scripts.common import SPLITS, make_client, run_parallel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--gpu-usd-per-hour", type=float, default=None)
    ap.add_argument("--usd-per-1m-input", type=float, default=None)
    ap.add_argument("--usd-per-1m-output", type=float, default=None)
    ap.add_argument("--protocol", default="json", choices=list(PROTOCOLS))
    args = ap.parse_args()

    client = make_client()
    seeds = list(SPLITS["heldout"])[: args.n]
    t0 = time.perf_counter()
    results = list(run_parallel(lambda s: run_episode(client, args.model, s, temperature=0.0, keep_messages=False,
                                                      protocol=args.protocol),
                                seeds, args.concurrency))
    wall = time.perf_counter() - t0
    lat = sorted(r.latency_s for r in results)
    ptok = sum(r.prompt_tokens for r in results)
    ctok = sum(r.completion_tokens for r in results)
    print(f"tickets={len(results)} wall={wall:.1f}s throughput={len(results) / wall * 60:.1f} tickets/min")
    print(f"latency p50={st.median(lat):.2f}s p90={lat[int(0.9 * (len(lat) - 1))]:.2f}s p99={lat[int(0.99 * (len(lat) - 1))]:.2f}s")
    print(f"tokens/ticket prompt={ptok / len(results):.0f} completion={ctok / len(results):.0f}")
    print(f"full_success={sum(r.full_success for r in results) / len(results):.3f} "
          f"parse_errors/ticket={sum(r.n_parse_errors for r in results) / len(results):.3f}")
    if args.gpu_usd_per_hour:
        print(f"cost/ticket (GPU) = ${args.gpu_usd_per_hour * wall / 3600 / len(results):.4f}")
    if args.usd_per_1m_input and args.usd_per_1m_output:
        cost = (ptok * args.usd_per_1m_input + ctok * args.usd_per_1m_output) / 1e6
        print(f"cost/ticket (API) = ${cost / len(results):.4f}")


if __name__ == "__main__":
    main()
