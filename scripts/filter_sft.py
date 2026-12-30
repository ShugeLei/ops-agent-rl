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
from scripts.gen_teacher_traces import CLEAN_MODES, strip_reasoning, tidy_messages, trace_is_clean  # noqa: E402


def replay(rec: dict):
    """Re-run the recorded assistant turns through a fresh EpisodeSession; None if the
    observations no longer match (environment changed under the trace)."""
    from ops_agent.session import EpisodeSession

    m = rec["meta"]
    sess = EpisodeSession(m["seed"], m.get("family"))
    msgs = rec["messages"]
    for i, msg in enumerate(msgs):
        if msg["role"] != "assistant":
            continue
        obs, done = sess.step_json(msg["content"])
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        if nxt is not None and nxt["role"] == "user" and obs is not None and nxt["content"] != obs:
            return None
        if done:
            break
    if not sess.finished:
        sess.finish("", ended_by="model_cap")
    return sess.score()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="reasoning", choices=CLEAN_MODES)
    ap.add_argument("--strip", action="store_true", help="write JSON-only assistant turns")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any record was dropped")
    ap.add_argument("--rescore", action="store_true",
                    help="replay each trace through EpisodeSession and use the fresh reward (robust to reward changes)")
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
                if a.rescore:
                    rb = replay(rec)
                    if rb is None:
                        reasons["replay_mismatch"] += 1
                        continue
                    m["reward"], m["violations"] = rb.reward, rb.violations
                    m["full_success"] = rb.full_success
                if m.get("reward", 0) < 1.0 or m.get("ended_by", "final") != "final":
                    reasons["reward/ended_by"] += 1
                    continue
                if m.get("n_parse_errors", 0):
                    reasons["parse_error_turn"] += 1
                    continue
                ok, why = trace_is_clean(rec["messages"], check_mode)
                if not ok:
                    reasons[f"not_clean_{check_mode}:{why}"] += 1
                    continue
                rec["messages"] = strip_reasoning(rec["messages"]) if a.strip else tidy_messages(rec["messages"])
                rec["meta"]["stripped"] = bool(a.strip)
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
