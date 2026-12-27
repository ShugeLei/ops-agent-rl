#!/usr/bin/env python3
"""Re-filter an existing teacher-trace file with the clean-SFT rule (reward 1.0, ended_by
final, zero parse errors, every assistant turn exactly one JSON action). Prints the yield per
family so a top-up run can target the families below the gate.

    python scripts/filter_sft.py data/sft.jsonl --out data/sft_clean.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gen_teacher_traces import all_turns_pure_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen, kept = Counter(), Counter()
    reasons = Counter()
    with open(a.path) as fi, open(a.out, "w") as fo:
        for line in fi:
            rec = json.loads(line)
            m = rec["meta"]
            seen[m["family"]] += 1
            if m.get("reward", 0) < 1.0 or m.get("ended_by", "final") != "final":
                reasons["reward/ended_by"] += 1
                continue
            if m.get("n_parse_errors", 0):
                reasons["parse_error_turn"] += 1
                continue
            if not all_turns_pure_json(rec["messages"]):
                reasons["non_pure_json_turn"] += 1
                continue
            kept[m["family"]] += 1
            fo.write(line)
    print("kept per family:", {f: f"{kept[f]}/{seen[f]}" for f in sorted(seen)})
    print("total kept:", sum(kept.values()), "of", sum(seen.values()), "| dropped:", dict(reasons))


if __name__ == "__main__":
    main()
