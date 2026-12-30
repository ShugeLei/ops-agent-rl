#!/usr/bin/env python3
"""Gate: a prime-rl run directory holds a complete checkpoint step (step_<N>/ with a trainer
.metadata marker). Prints the step path for the next stage."""
import argparse, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--require-step", type=int, required=True)
a = ap.parse_args()
cands = [p for p in Path(a.run_dir).rglob(f"step_{a.require_step}") if p.is_dir()]
if not cands:
    sys.exit(f"GATE FAILED: no step_{a.require_step} under {a.run_dir}")
step = cands[0]
if not any(step.rglob(".metadata")):
    sys.exit(f"GATE FAILED: {step} has no .metadata (incomplete write)")
print(f"GATE OK: {step}")
