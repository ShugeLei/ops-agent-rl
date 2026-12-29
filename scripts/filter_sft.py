#!/usr/bin/env python3
"""Re-filter teacher-trace files with the clean-SFT rule and report the yield per family.
Rule: reward 1.0, ended by {"final": ...}, zero parse errors, and every assistant turn clean
in the chosen mode (see gen_teacher_traces.turn_is_clean). Seeds are de-duplicated.

    python scripts/filter_sft.py data/sft.jsonl data/sft_rejects.jsonl --mode reasoning --out data/sft_reasoning.jsonl
    python scripts/filter_sft.py data/sft.jsonl data/sft_rejects.jsonl --mode json_only --strip --out data/sft_json_only.jsonl

--strip rewrites each assistant turn to its JSON action alone (use with --mode json_only to
build the no-reasoning dataset from reasoning traces). --strict exits 1 when anything was
dropped, for use as a gate on a file that is supposed to be clean already.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gen_teacher_traces import CLEAN_MODES, all_turns_clean, strip_reasoning  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="reasoning", choices=CLEAN_MODES)
    ap.add_argument("--strip", action="store_true", help="write JSON-only assistant turns")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any record was dropped")
    a = ap.parse_args()
    seen, kept, reasons = Counter(), Counter(), Counter()
    seeds = set()
    check_mode = "reasoning" if a.strip else a.mode   # stripping needs a trailing action, which "reasoning" guarantees
    with open(a.out, "w") as fo:
        for path in a.paths:
            for line in open(path):
                rec = json.loads(line)
                m = rec["meta"]
                seen[m["family"]] += 1
                if m["seed"] in seeds:
                    reasons["duplicate_seed"] += 1
                    continue
                if m.get("reward", 0) < 1.0 or m.get("ended_by", "final") != "final":
                    reasons["reward/ended_by"] += 1
                    continue
                if m.get("n_parse_errors", 0):
                    reasons["parse_error_turn"] += 1
                    continue
                if not all_turns_clean(rec["messages"], check_mode):
                    reasons[f"not_clean_{check_mode}"] += 1
                    continue
                if a.strip:
                    rec["messages"] = strip_reasoning(rec["messages"])
                    rec["meta"]["stripped"] = True
                rec["meta"]["clean"] = True
                rec["meta"]["clean_mode"] = a.mode
                seeds.add(m["seed"])
                kept[m["family"]] += 1
                fo.write(json.dumps(rec) + "\n")
    print("kept per family:", {f: f"{kept[f]}/{seen[f]}" for f in sorted(seen)})
    dropped = sum(reasons.values())
    print("total kept:", sum(kept.values()), "of", sum(seen.values()), "| dropped:", dict(reasons))
    if a.strict and dropped:
        sys.exit(f"FILTER FAILED: {dropped} records dropped from a file that should be clean")


if __name__ == "__main__":
    main()
