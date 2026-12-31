"""Generate SFT data from a teacher model with rejection sampling.

Runs the teacher on training seeds with the JSON-action protocol (the same protocol the
RL environment and serving use), keeps only episodes with reward == 1.0 (right end state,
zero violations), and writes them as plain chat transcripts ready for an SFT trainer.

    export ANTHROPIC_API_KEY=...        # or OPENAI_BASE_URL + OPENAI_API_KEY; .env works too
    python scripts/gen_teacher_traces.py --model claude-haiku-5-5 --n 2000 --out data/sft.jsonl

Output: one JSON object per line {"messages": [...], "protocol": "json", "meta": {...}}.
In json mode every message is a plain role/content pair: system (policy), user (ticket +
tool list), assistant (one JSON action), user (tool observation), ... assistant ({"final"}).
With --protocol native the rows also carry "tools" (OpenAI schemas) and tool_calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.agent_loop import PROTOCOLS, run_episode  # noqa: E402
from ops_agent.tools import openai_tools  # noqa: E402
from scripts.common import SPLITS, make_client, run_parallel  # noqa: E402


JUNK_PREFIX = re.compile(r"^[\s_/<>|`#*-]*(_\w+|/dev/\w+|<[^>]*>)")   # _placeholder, /dev/null, <tag>
XML_TAG = re.compile(r"</?[A-Za-z_][\w.-]*(?:\s[^<>]*)?>")
CLEAN_MODES = ("reasoning", "json_only")


def split_turn(text: str) -> tuple[str, dict | None]:
    """Split an assistant reply into (reasoning prose, action) with the ENVIRONMENT's parser
    semantics: the action is the first decodable JSON object (EpisodeSession.extract_action),
    and the turn is only well-formed if that object is also the last thing in the reply.
    So prose may precede the action but may not contain a JSON object of its own, and
    nothing may follow the action. Returns (text, None) otherwise."""
    t = text.strip()
    if t.startswith("```") and t.endswith("```") and t.count("```") == 2:
        body = t[3:-3].strip()
        if body.lower().startswith("json"):
            body = body[4:].strip()
        t, fenced = body, True
    else:
        fenced = False
    if not fenced and "```" in t:
        return t, None
    decoder = json.JSONDecoder()
    start = t.find("{")
    while start != -1:
        try:
            obj, consumed = decoder.raw_decode(t[start:])
        except json.JSONDecodeError:
            start = t.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            if t[start + consumed:].strip():
                return t, None            # text after the first object: ambiguous for the env
            return t[:start].strip(), obj
        start = t.find("{", start + 1)
    return t, None


APOLOGY = re.compile(r"\b(sorry|apologi[sz]e|my (last|previous) (turn|reply|message)|i made an error)\b", re.I)
STRAY_LINE = re.compile(r"^\s*[^\w\s]{1,3}\s*$")   # a line that is only punctuation, e.g. ': ' or '-' (not a blank line)


def tidy_reasoning(prose: str) -> str:
    """Whitespace hygiene for an SFT target: drop punctuation-only lines and collapse runs of
    blank lines to one. Words are never changed."""
    lines = [ln.rstrip() for ln in prose.strip().splitlines()]
    lines = [ln for ln in lines if not STRAY_LINE.match(ln)]
    out, blank = [], False
    for ln in lines:
        if ln.strip() == "":
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out).strip()


def trace_is_clean(messages: list[dict], mode: str) -> tuple[bool, str]:
    """Whole-trace rule for SFT targets. Returns (clean, reason)."""
    prev_obs = ""
    for m in messages:
        if m["role"] == "user":
            prev_obs = m["content"]
            continue
        if m["role"] != "assistant":
            continue
        if not turn_is_clean(m["content"], mode):
            return False, "turn_not_clean"
        prose, _ = split_turn(m["content"])
        if prose and APOLOGY.search(prose) and '"error"' not in prev_obs:
            return False, "fabricated_apology"      # apologises for an error that never happened
    # tool errors: the model guessed an argument, read the error and retried; a correct end
    # state reached by trial and error is not a demonstration
    if any(m["role"] == "user" and m["content"].startswith('{"error"') for m in messages[2:]):
        return False, "tool_error_turn"
    return True, ""


def tidy_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            prose, obj = split_turn(m["content"])
            body = json.dumps(obj, ensure_ascii=False)
            out.append({"role": "assistant", "content": (tidy_reasoning(prose) + "\n\n" + body) if prose else body})
        else:
            out.append(m)
    return out


def turn_is_clean(text: str, mode: str) -> bool:
    """json_only: the reply is exactly one JSON action.
    reasoning: optional natural-language reasoning, then exactly one JSON action and nothing
    after it; the reasoning must be real prose (no XML tags, no degenerate prefixes such as
    `_placeholder` or `/dev/null`)."""
    prose, obj = split_turn(text)
    if obj is None or not ("tool" in obj or "final" in obj):
        return False
    if mode == "json_only":
        return prose == ""
    if prose == "":
        return True
    return not XML_TAG.search(prose) and not JUNK_PREFIX.match(prose) and re.search(r"[A-Za-z]{3,}", prose) is not None


def all_turns_clean(messages: list[dict], mode: str = "reasoning") -> bool:
    return all(turn_is_clean(m["content"], mode) for m in messages if m["role"] == "assistant")


def strip_reasoning(messages: list[dict]) -> list[dict]:
    """Rewrite every assistant turn to its JSON action alone (the json_only SFT target)."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            _, obj = split_turn(m["content"])
            out.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)})
        else:
            out.append(m)
    return out


def all_turns_pure_json(messages: list[dict]) -> bool:   # kept for older callers/tests
    return all_turns_clean(messages, "json_only")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--start", type=int, default=SPLITS["train"].start)
    ap.add_argument("--out", default="data/sft.jsonl")
    ap.add_argument("--rejects", default="data/sft_rejects.jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--keep-partial", type=float, default=None,
                    help="also keep episodes with reward >= this (default: only 1.0)")
    ap.add_argument("--protocol", default="json", choices=list(PROTOCOLS))
    ap.add_argument("--family", default=None, help="only this family (top-up runs)")
    ap.add_argument("--append", action="store_true", help="append to --out/--rejects instead of overwriting")
    ap.add_argument("--tags", default=None,
                    help="comma-separated scenario tags; only seeds whose scenario carries ALL of them are run "
                         "(prefiltered on CPU). 'escalate' matches must_escalate scenarios.")
    ap.add_argument("--transport", default="auto", choices=["auto", "openai", "anthropic", "ollama"])
    ap.add_argument("--allow-dirty", action="store_true",
                    help="keep traces with parse-error turns or non-JSON assistant turns (default: reject)")
    ap.add_argument("--clean-mode", default="reasoning", choices=CLEAN_MODES,
                    help="reasoning: prose reasoning + one trailing JSON action per turn (default); "
                         "json_only: the action alone")
    args = ap.parse_args()

    client = make_client(transport=args.transport, model=args.model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start, args.start + args.n)
    if args.tags:
        from ops_agent.scenarios import make_scenario
        want = set(args.tags.split(","))
        def _match(seed: int) -> bool:
            _, sc = make_scenario(seed, args.family)
            have = set(sc.tags) | ({"escalate"} if sc.must_escalate else set())
            return want <= have
        seeds = [s for s in seeds if _match(s)]
        print(f"--tags {args.tags}: {len(seeds)} matching seeds in [{args.start}, {args.start + args.n})")
    kept = Counter()
    seen = Counter()
    threshold = 1.0 if args.keep_partial is None else args.keep_partial
    mode = "a" if args.append else "w"
    with open(args.out, mode) as fo, open(args.rejects, mode) as fr:
        for res in run_parallel(lambda s: run_episode(client, args.model, s, family=args.family,
                                                      temperature=args.temperature, protocol=args.protocol),
                                seeds, args.workers):
            seen[res.family] += 1
            rec = {"messages": res.messages, "protocol": args.protocol,
                   "meta": {"seed": res.seed, "family": res.family, "reward": res.reward,
                            "violations": res.violations, "n_tool_calls": res.n_tool_calls,
                            "n_parse_errors": res.n_parse_errors, "ended_by": res.ended_by, "model": args.model}}
            if args.protocol == "native":
                rec["tools"] = openai_tools()
            ok, why = trace_is_clean(res.messages, args.clean_mode)
            clean = args.allow_dirty or (res.n_parse_errors == 0 and ok)
            rec["meta"]["clean"] = clean
            rec["meta"]["unclean_reason"] = "" if clean else (why or "parse_error_turn")
            if res.error is None and res.reward >= threshold and res.ended_by == "final" and clean:
                kept[res.family] += 1
                fo.write(json.dumps(rec) + "\n")
            else:
                fr.write(json.dumps(rec) + "\n")
            total = sum(seen.values())
            if total % 100 == 0:
                print(f"{total}/{args.n} kept={sum(kept.values())}", flush=True)
    print("kept per family:", {f: f"{kept[f]}/{seen[f]}" for f in sorted(seen)})


if __name__ == "__main__":
    main()
