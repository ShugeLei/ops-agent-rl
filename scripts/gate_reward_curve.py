#!/usr/bin/env python3
"""Gate on a prime-rl RL run's metrics (monitors/file/metrics.jsonl[.gz] under the run's
output dir): at least --min-steps logged steps, no NaN/inf in any reward/loss metric, and the
mean reward over the last quarter of steps is not more than --max-drop below the first
quarter. Prints the first/last reward so the report can quote them."""
import argparse, glob, gzip, json, math, os, sys

ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--min-steps", type=int, default=20)
ap.add_argument("--no-nan", action="store_true"); ap.add_argument("--max-drop", type=float, default=0.15)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.run_dir, "**", "monitors", "file", "metrics.jsonl*"), recursive=True))
if not files:
    sys.exit(f"GATE FAILED: no monitors/file/metrics.jsonl* under {a.run_dir} (set [monitors.file] or point at the run output dir)")
rows = []
for f in files:
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
def flat(d, prefix=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from flat(v, prefix + k + "/")
        else:
            yield prefix + k, v
metrics = [dict(flat(r)) for r in rows]
reward_keys = sorted({k for m in metrics for k in m if "reward" in k.lower() and isinstance(m[k], (int, float))})
if not reward_keys:
    sys.exit(f"GATE FAILED: no reward metric in {len(rows)} rows; keys seen: {sorted({k for m in metrics for k in m})[:40]}")
key = next((k for k in reward_keys if k.endswith("reward/mean") or k.endswith("reward")), reward_keys[0])
series = [m[key] for m in metrics if key in m]
print(f"metric {key}: {len(series)} points; first {series[0]:.3f} last {series[-1]:.3f}")
if len(series) < a.min_steps:
    sys.exit(f"GATE FAILED: only {len(series)} logged steps (< {a.min_steps})")
if a.no_nan and any(isinstance(v, float) and not math.isfinite(v) for m in metrics for k, v in m.items() if "reward" in k.lower() or "loss" in k.lower()):
    sys.exit("GATE FAILED: NaN/inf in a reward or loss metric")
q = max(1, len(series) // 4)
first, last = sum(series[:q]) / q, sum(series[-q:]) / q
print(f"first-quarter mean {first:.3f}, last-quarter mean {last:.3f}")
if last < first - a.max_drop:
    sys.exit("GATE FAILED: reward collapsed")
print("GATE OK")
