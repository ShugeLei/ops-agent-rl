#!/usr/bin/env python3
"""Turn a clean teacher-trace file into a local Hugging Face dataset directory that
prime-rl's SFT trainer reads as `dataset = "data/hf/<name>"` (one `messages` column; the
`meta` block is dropped so the Arrow schema stays flat).

    python scripts/make_sft_dataset.py data/sft_reasoning.jsonl data/hf/sft_reasoning
    python scripts/make_sft_dataset.py data/sft_json_only.jsonl data/hf/sft_json_only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "train.jsonl", "w") as fo:
        for line in open(src):
            rec = json.loads(line)
            row = {"messages": rec["messages"]}
            if rec.get("tools"):
                row["tools"] = rec["tools"]
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} rows to {out}/train.jsonl")
    try:
        from datasets import load_dataset
        ds = load_dataset(str(out), split="train")
        assert len(ds) == n and "messages" in ds.column_names, ds
        print("load_dataset OK:", ds)
    except ImportError:
        print("datasets not installed; skipped load check")


if __name__ == "__main__":
    main()
