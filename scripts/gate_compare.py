#!/usr/bin/env python3
"""Gate: the second eval summary beats the first by at least --min-gain full_success."""
import argparse, json, sys

ap = argparse.ArgumentParser(); ap.add_argument("before"); ap.add_argument("after"); ap.add_argument("--min-gain", type=float, default=0.05)
a = ap.parse_args()
b = json.load(open(a.before))["overall"]["full_success"]; af = json.load(open(a.after))["overall"]["full_success"]
print(f"{a.before}: {b}  ->  {a.after}: {af}  (gain {af - b:+.3f}, need >= {a.min_gain:+.3f})")
if af - b < a.min_gain:
    sys.exit("GATE FAILED: gain below threshold")
print("GATE OK")
