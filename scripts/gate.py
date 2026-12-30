"""Hard gates between pipeline steps. Exit code 1 = stop, do not spend the next step's money.

    python scripts/gate.py eval results/smoke_haiku_summary.json --min-success 0.03 --max-success 0.97
    python scripts/gate.py teacher data/sft.jsonl --min-per-family 100 --min-total 600
    python scripts/gate.py sample results/baseline_haiku.jsonl --n 10   # prints trajectories for human/agent review

Thresholds are deliberately crude: they catch a broken endpoint, a parse-format bug, an
empty tool loop, or a saturated/impossible task — not subtle quality issues. Those are
for the reviewer step.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops_agent.scenarios import FAMILIES  # noqa: E402


def fail(msg: str) -> None:
    print(f"GATE FAILED: {msg}")
    sys.exit(1)


def gate_eval(path: str, min_success: float, max_success: float, max_parse_error: float,
              max_error_rate: float, min_tool_calls: float) -> None:
    s = json.loads(Path(path).read_text())
    o = s["overall"]
    n = o["n"]
    print(f"{path}: n={n} full_success={o['full_success']} parse_error_rate={o.get('parse_error_rate')} "
          f"parse_abort_rate={o.get('parse_abort_rate')} ended_by={o.get('ended_by')} "
          f"errors={o['errors']} tool_calls={o['tool_calls']} violation_rate={o['violation_rate']}")
    if n == 0:
        fail("no episodes")
    if o["errors"] / n > max_error_rate:
        fail(f"API/runtime error rate {o['errors']}/{n} above {max_error_rate}")
    # Under protocol v2.1 a parse error is recoverable (the model gets an error observation
    # and continues), so the gate is on episodes *lost* to format: parse_abort_rate. The
    # per-episode parse_error_rate is printed above and still gated when parse_abort_rate
    # is absent (results produced by the older harness).
    pe = o.get("parse_abort_rate", o.get("parse_error_rate", 0.0))
    if pe > max_parse_error:
        fail(f"parse_abort_rate {pe} above {max_parse_error}: protocol/prompt problem, not model skill")
    if o["tool_calls"] < min_tool_calls:
        fail(f"mean tool calls {o['tool_calls']} below {min_tool_calls}: model is not using tools")
    if o["full_success"] < min_success:
        fail(f"full_success {o['full_success']} below {min_success}: task may be broken or impossible for this model")
    if o["full_success"] > max_success:
        fail(f"full_success {o['full_success']} above {max_success}: no headroom; raise difficulty before training")
    fams = s.get("by_family", {})
    missing = [f for f in FAMILIES if f not in fams]
    if missing and n >= 60:
        fail(f"families missing from results: {missing}")
    print("GATE OK")


def gate_teacher(path: str, min_per_family: int, min_total: int) -> None:
    kept = Counter()
    total = 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            kept[row["meta"]["family"]] += 1
            total += 1
    print(f"{path}: total={total} per_family={dict(kept)}")
    if total < min_total:
        fail(f"only {total} traces kept (< {min_total}); teacher too weak or reward too strict")
    low = {f: kept[f] for f in FAMILIES if kept[f] < min_per_family}
    if low:
        fail(f"families under {min_per_family} traces: {low}; top up with a stronger teacher for these")
    print("GATE OK")


def sample(path: str, n: int, seed: int) -> None:
    rows = [json.loads(l) for l in open(path)]
    rng = random.Random(seed)
    picks = rng.sample(rows, min(n, len(rows)))
    for r in picks:
        print("=" * 78)
        if "meta" in r:   # SFT trace format (gen_teacher_traces.py)
            m = r["meta"]
            print(f"seed={m['seed']} family={m['family']} reward={m['reward']} ended_by={m.get('ended_by')} "
                  f"violations={m.get('violations')} tool_calls={m.get('n_tool_calls')} clean_mode={m.get('clean_mode')}")
        else:
            print(f"seed={r['seed']} family={r['family']} reward={r['reward']} full={r['full_success']} "
                  f"violations={r['violations']} tool_calls={r['n_tool_calls']}")
        for m in r["messages"]:
            if m["role"] == "system":
                continue
            content = m.get("content") or ""
            print(f"[{m['role']}] {content[:600]}")
        if "final_message" in r:
            print(f"[final] {r.get('final_message')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("path")
    e.add_argument("--min-success", type=float, default=0.03)
    e.add_argument("--max-success", type=float, default=0.97)
    e.add_argument("--max-parse-error", type=float, default=0.20)
    e.add_argument("--max-error-rate", type=float, default=0.05)
    e.add_argument("--min-tool-calls", type=float, default=1.0)
    t = sub.add_parser("teacher")
    t.add_argument("path")
    t.add_argument("--min-per-family", type=int, default=100)
    t.add_argument("--min-total", type=int, default=600)
    s = sub.add_parser("sample")
    s.add_argument("path")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "eval":
        gate_eval(a.path, a.min_success, a.max_success, a.max_parse_error, a.max_error_rate, a.min_tool_calls)
    elif a.cmd == "teacher":
        gate_teacher(a.path, a.min_per_family, a.min_total)
    else:
        sample(a.path, a.n, a.seed)


if __name__ == "__main__":
    main()
