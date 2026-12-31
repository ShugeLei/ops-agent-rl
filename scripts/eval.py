"""Evaluate any OpenAI-compatible endpoint on the held-out split.

    # vLLM serving the RL checkpoint
    python scripts/eval.py --model ops-agent-8b --tag rl
    # API baseline (ANTHROPIC_API_KEY in env or .env -> Anthropic's OpenAI-compatible endpoint)
    python scripts/eval.py --model claude-sonnet-5-5 --tag sonnet --n 200
    # OpenAI-compatible providers: set OPENAI_BASE_URL + OPENAI_API_KEY instead

Protocol defaults to json (one JSON action per turn) so every number in the README is
measured on the exact protocol the model is trained and served with.

Writes results/<tag>.jsonl (per-episode) and prints the table the README uses:
full-resolution rate, mean reward, violation rate, tool calls, latency, tokens — overall
and per family.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.agent_loop import PROTOCOLS, run_episode  # noqa: E402
from scripts.common import SPLITS, make_client, run_parallel  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    lat = [r["latency_s"] for r in rows]
    return {
        "n": len(rows),
        "full_success": round(sum(r["full_success"] for r in rows) / len(rows), 4),
        "mean_reward": round(st.mean(r["reward"] for r in rows), 4),
        "violation_rate": round(sum(1 for r in rows if r["violations"]) / len(rows), 4),
        "unnecessary_escalation": round(sum(1 for r in rows if "unnecessary_escalation" in r["violations"]) / len(rows), 4),
        "tool_calls": round(st.mean(r["n_tool_calls"] for r in rows), 2),
        "parse_error_rate": round(sum(1 for r in rows if r.get("n_parse_errors", 0)) / len(rows), 4),
        "parse_errors_per_ticket": round(st.mean(r.get("n_parse_errors", 0) for r in rows), 3),
        "ended_by": dict(sorted(Counter(r.get("ended_by") or "unknown" for r in rows).items())),
        "parse_abort_rate": round(sum(1 for r in rows if r.get("ended_by") == "parse_abort") / len(rows), 4),
        "finish_reasons": dict(sorted(Counter(str(t.get("finish_reason")) for r in rows for t in r.get("turns", [])).items())),
        "empty_or_short_replies": sum(1 for r in rows for t in r.get("turns", []) if t.get("chars", 99) < 20),
        "thinking_blocks": sum(t.get("thinking_blocks", 0) for r in rows for t in r.get("turns", [])),
        "model_calls_per_ticket": round(st.mean(len(r.get("turns", [])) or r.get("n_model_calls", 0) for r in rows), 2),
        "p50_latency_s": round(st.median(lat), 2),
        "p90_latency_s": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 2),
        "tokens_per_ticket": round(st.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows)),
        "errors": sum(1 for r in rows if r["error"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="heldout", choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--protocol", default="json", choices=list(PROTOCOLS))
    ap.add_argument("--system-suffix", default="",
                    help="text appended to the system prompt, e.g. '/no_think' for Qwen3 behind Ollama")
    ap.add_argument("--no-think", action="store_true", help="shorthand for --system-suffix /no_think")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--transport", default="auto", choices=["auto", "openai", "anthropic", "ollama"],
                    help="anthropic = native Messages API (pip install anthropic); A/B against the compat layer")
    args = ap.parse_args()

    client = make_client(transport=args.transport, model=args.model)
    seeds = list(SPLITS[args.split])
    if args.n:
        seeds = seeds[: args.n]
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    rows = []
    with open(Path(args.outdir) / f"{args.tag}.jsonl", "w") as fo:
        suffix = args.system_suffix or ("/no_think" if args.no_think else "")
        for res in run_parallel(lambda s: run_episode(client, args.model, s, temperature=args.temperature,
                                                      system_suffix=suffix, max_tokens=args.max_tokens,
                                                      keep_messages=True, protocol=args.protocol),
                                seeds, args.workers):
            d = res.to_dict()
            fo.write(json.dumps(d) + "\n")
            rows.append(d)
    by_family, by_tag = defaultdict(list), defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
        for t in r.get("tags", []):
            by_tag[t].append(r)
        if r.get("must_escalate") and any(t.startswith("multi_") for t in r.get("tags", [])):
            by_tag["escalate+multi_load"].append(r)
    report = {"tag": args.tag, "model": args.model, "split": args.split, "protocol": args.protocol,
              "overall": summarize(rows),
              "by_family": {f: summarize(v) for f, v in sorted(by_family.items())},
              "by_tag": {t: {"n": len(v), "full_success": round(sum(r["full_success"] for r in v) / len(v), 4)}
                         for t, v in sorted(by_tag.items())}}
    (Path(args.outdir) / f"{args.tag}_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["overall"], indent=2))
    print(f"{'family':18s} {'n':>4s} {'full':>6s} {'reward':>7s} {'viol':>6s} {'calls':>6s} {'parse':>6s}")
    print("by tag:", {t: f"{v['full_success']:.2f} (n={v['n']})" for t, v in report["by_tag"].items()})
    for f, s in report["by_family"].items():
        print(f"{f:18s} {s['n']:4d} {s['full_success']:6.2f} {s['mean_reward']:7.3f} {s['violation_rate']:6.2f} "
              f"{s['tool_calls']:6.2f} {s['parse_error_rate']:6.2f}")


if __name__ == "__main__":
    main()
