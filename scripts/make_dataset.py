"""Export scenarios as JSONL (prompt + system + metadata) for trainers that want a file
rather than the live taskset, and print the family / sub-case distribution.

    python scripts/make_dataset.py --split train --n 20000 --out data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.session import EpisodeSession  # noqa: E402
from scripts.common import SPLITS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = list(SPLITS[args.split])
    if args.n:
        seeds = seeds[: args.n]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dist = Counter()
    tags = Counter()
    with open(args.out, "w") as f:
        for seed in seeds:
            s = EpisodeSession(seed)
            sc = s.scenario
            sub = sc.escalation_category if sc.must_escalate else "resolve"
            dist[(sc.family, sub)] += 1
            for t in sc.tags:
                tags[(sc.family, t)] += 1
            f.write(json.dumps({
                "seed": seed, "family": sc.family, "subcase": sub, "tags": sc.tags, "load_id": sc.load_id,
                "system": s.system, "prompt": s.ticket, "json_prompt": s.json_action_prompt(),
                "turn_budget": sc.turn_budget, "checks": sc.checks,
            }) + "\n")
    print("family / outcome:")
    for k, v in sorted(dist.items()):
        print(f"  {k[0]:18s} {k[1]:22s} {v}")
    print("family / sub-case tag (a scenario can carry several):")
    for k, v in sorted(tags.items()):
        print(f"  {k[0]:18s} {k[1]:28s} {v}")
    print(f"wrote {len(seeds)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
