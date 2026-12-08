"""Generate SFT data from a teacher model with rejection sampling.

Runs the teacher through the native tool-calling loop on training seeds, keeps only
episodes with reward == 1.0 (right end state, zero violations), and writes them in
chat format with the tool schema attached, ready for an SFT trainer.

    export OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=...
    python scripts/gen_teacher_traces.py --model gpt-4.1 --n 6000 --out data/sft.jsonl

Output: one JSON object per line {"messages": [...], "tools": [...], "meta": {...}}.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.agent_loop import run_episode  # noqa: E402
from ops_agent.tools import openai_tools  # noqa: E402
from scripts.common import SPLITS, make_client, run_parallel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--start", type=int, default=SPLITS["train"].start)
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--rejects", default="data/sft_rejects.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--keep-partial", type=float, default=None,
                    help="also keep episodes with reward >= this (default: only 1.0)")
    args = ap.parse_args()

    client = make_client()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start, args.start + args.n)
    kept = Counter()
    seen = Counter()
    threshold = 1.0 if args.keep_partial is None else args.keep_partial
    with open(args.out, "w") as fo, open(args.rejects, "w") as fr:
        for res in run_parallel(lambda s: run_episode(client, args.model, s, temperature=args.temperature), seeds, args.workers):
            seen[res.family] += 1
            rec = {"messages": res.messages, "tools": openai_tools(),
                   "meta": {"seed": res.seed, "family": res.family, "reward": res.reward,
                            "violations": res.violations, "n_tool_calls": res.n_tool_calls}}
            if res.error is None and res.reward >= threshold:
                kept[res.family] += 1
                fo.write(json.dumps(rec) + "\n")
            else:
                fr.write(json.dumps(rec) + "\n")
            total = sum(seen.values())
            if total % 100 == 0:
                print(f"{total}/{args.n} kept={sum(kept.values())}", flush=True)
    print("kept per family:", {f: f"{kept[f]}/{seen[f]}" for f in sorted(seen)})


if __name__ == "__main__":
    main()
