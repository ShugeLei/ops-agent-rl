"""Export a handful of scenarios as a readable markdown file: the ticket exactly as the
agent sees it, then the hidden truth (decisive quantities), the oracle plan and the
end-state checks the reward enforces.

    python scripts/export_samples.py --out docs/sample_tickets_v2.md --per-family 2

Seeds come from the held-out split so nothing here is a training example. Within a family
the picker prefers scenarios whose sub-case tags differ, so two detention samples show
two different mechanics rather than the same one twice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.scenarios import FAMILIES, make_scenario  # noqa: E402
from ops_agent.session import EpisodeSession  # noqa: E402
from scripts.common import SPLITS  # noqa: E402

# per family: the notes keys that explain the answer (everything else is noise for a reader)
KEYS = {
    "detention": ["payable", "requested", "evidence", "precedence", "allow_fallback", "source_used", "eld", "signed",
                  "billable_hours", "free_time", "increment_minutes", "rate", "tier2_after_hours", "rate_tier2",
                  "weekend_multiplier", "cap", "filed_at", "delivery_completed", "deadline_days", "late_filing",
                  "billable", "distractor", "second_load", "why"],
    "lumper": ["payable", "receipt", "receipt_facility", "stop_facility", "cap", "preapproval_threshold", "above_threshold",
               "preapproved", "reimbursable", "filed_at", "deadline_days", "late_filing", "distractor", "second_load", "why"],
    "invoice_mismatch": ["correct_total", "invoiced", "linehaul", "approved_accessorials_before", "deductions",
                         "pending_claim_payable", "pending_claim", "second_load", "why"],
    "duplicate_payment": ["kind", "first_payment", "second_payment", "second_amount", "invoice_amount"],
    "reschedule": ["eta", "carrier_caused", "notice_hours", "notice_threshold", "fee", "target_slot", "pickup_detention"],
    "escalation": ["why"],
}


def pick(per_family: int, split: str) -> list[int]:
    chosen: dict[str, list[tuple[int, set[str]]]] = {f: [] for f in FAMILIES}
    for seed in SPLITS[split]:
        _, sc = make_scenario(seed)
        bucket = chosen[sc.family]
        if len(bucket) >= per_family:
            continue
        tags = set(sc.tags)
        if bucket and all(tags & t for _, t in bucket) and len(bucket) < per_family:
            # prefer a scenario whose tags do not all overlap the ones already chosen
            if any(tags <= t or t <= tags for _, t in bucket):
                continue
        bucket.append((seed, tags))
        if all(len(b) >= per_family for b in chosen.values()):
            break
    return [s for f in FAMILIES for s, _ in chosen[f]]


def render(seed: int) -> str:
    sess = EpisodeSession(seed)
    sc = sess.scenario
    truth = {k: sc.notes[k] for k in KEYS[sc.family] if k in sc.notes and sc.notes[k] not in (None, {}, [])}
    lines = [f"## {sc.family} — seed {seed}  `tags: {', '.join(sc.tags) or '-'}`", "",
             f"**Ticket (what the agent sees, after the system prompt):**", "", "```", sess.ticket, "```", "",
             f"**Hidden truth (never shown to the agent):**", "", "```json", json.dumps(truth, indent=1, default=str), "```", "",
             f"**Oracle plan** (turn budget {sc.turn_budget}):", ""]
    lines += [f"{i + 1}. `{tool}` {json.dumps(args)}" for i, (tool, args) in enumerate(sc.plan)]
    lines += ["", "**Reward checks (all must pass, plus zero violations):**", ""]
    lines += [f"- `{json.dumps(c)}`" for c in sc.checks]
    lines += ["", "---", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--split", default="heldout", choices=list(SPLITS))
    args = ap.parse_args()
    seeds = pick(args.per_family, args.split)
    sess = EpisodeSession(seeds[0])
    head = ["# Sample tickets — environment v2", "",
            f"{len(seeds)} scenarios from the `{args.split}` split ({args.per_family} per family). "
            "Each shows the ticket as the agent receives it, the hidden truth the reward is computed from, "
            "the oracle's plan, and the end-state checks. The rules the agent must apply are not in the system "
            "prompt; it reads them with `get_policy`. The system prompt for the first sample:", "",
            "```", sess.system, "```", "", "---", ""]
    body = [render(s) for s in seeds]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(head + body))
    print(f"wrote {len(seeds)} samples to {args.out}: seeds {seeds}")


if __name__ == "__main__":
    main()
