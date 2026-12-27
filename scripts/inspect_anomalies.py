#!/usr/bin/env python3
"""Where did the tokens go? Summarise the raw API responses that eval.py stored for empty,
short or unparseable replies, so a model-side cause (thinking blocks, non-text content,
whitespace, repetition) can be told from a transport-side one.

    python scripts/inspect_anomalies.py results/ab_native.jsonl results/ab_compat.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter


def summarise(path: str) -> None:
    finish = Counter()
    block_types = Counter()           # native: content block types and their text sizes
    compat_fields = Counter()         # compat: non-null fields on choice.message
    examples = []
    n = 0
    for line in open(path):
        r = json.loads(line)
        for a in r.get("anomalies", []):
            n += 1
            raw = a.get("raw") or {}
            finish[str(a.get("finish_reason"))] += 1
            if "content" in raw and isinstance(raw["content"], list):        # native Messages API
                for b in raw["content"]:
                    t = b.get("type")
                    size = len(b.get("text") or b.get("thinking") or json.dumps(b.get("input", "")) or "")
                    block_types[(t, "<20 chars" if size < 20 else ">=20 chars")] += 1
                usage = raw.get("usage", {})
                if len(examples) < 3:
                    examples.append({"seed": r["seed"], "turn": a["turn"], "stop": raw.get("stop_reason"),
                                     "blocks": [(b.get("type"), (b.get("text") or b.get("thinking") or "")[:80]) for b in raw["content"]],
                                     "output_tokens": usage.get("output_tokens")})
            elif "choices" in raw:                                             # OpenAI-compatible
                msg = raw["choices"][0].get("message", {})
                for k, v in msg.items():
                    if v not in (None, "", [], {}):
                        compat_fields[k] += 1
                if len(examples) < 3:
                    examples.append({"seed": r["seed"], "turn": a["turn"], "finish": raw["choices"][0].get("finish_reason"),
                                     "message_keys": {k: (str(v)[:80]) for k, v in msg.items() if v not in (None, "", [], {})},
                                     "usage": raw.get("usage")})
    print(f"== {path}: {n} anomalous replies")
    print("finish_reason:", dict(finish))
    if block_types:
        print("native content blocks (type, size):", {f"{t}/{s}": c for (t, s), c in block_types.items()})
    if compat_fields:
        print("compat non-empty message fields:", dict(compat_fields))
    for e in examples:
        print("  example:", json.dumps(e, ensure_ascii=False)[:600])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarise(p)
