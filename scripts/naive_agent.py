"""A deliberately shallow heuristic agent: the difficulty floor for the environment.

It does what a hurried clerk who trusts the requester would do, and never reads the
policy: look the load up, approve every pending claim at the amount the carrier asked,
rebill when the contract flag allows, pay every open invoice as billed, void the later
of two payments, move a late load to the first available slot from now, look up every
load ID the ticket mentions, and escalate only on obvious keywords. No contract math,
no evidence rules, no deadlines, no ordering.

    python scripts/naive_agent.py --n 120            # held-out seeds 100000..100119
    python scripts/naive_agent.py --n 120 --mode v1rules

`--mode v1rules` is the second floor: an agent that applies every v1 rule exactly (ELD
times, free time, increment rounding, flat rate, cap, facility match, approval limit,
linehaul + approved - deductions, void the later duplicate, earliest slot >= ETA, late
fee) but knows nothing about v2 (evidence precedence, tiers, weekends, deadlines,
pre-approval, pending claims on invoices, second loads, pickup detention). Its score is
what a model that had saturated v1 would get on v2 without learning anything new.

If either agent scores high, the environment is not testing anything a model has to learn.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops_agent.session import EpisodeSession  # noqa: E402
from scripts.common import SPLITS  # noqa: E402

ESCALATE_WORDS = {
    "freight_claim": ["freight claim", "pallets", "shortage", "damaged", "damged", "os&d", "crushed", "wet"],
    "carrier_fraud_flag": ["remit", "bank", "ach", "factoring", "payment instructions"],
    "other": ["renegotiate", "retroactive", "blacklist", "threatened", "unsafe", "rewritten"],
}


def call(sess: EpisodeSession, tool: str, **args) -> dict:
    return json.loads(sess.call_tool(tool, args))


def _has(low: str, word: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", low) is not None


def _keyword_category(low: str) -> str | None:
    for cat, words in ESCALATE_WORDS.items():
        if any(_has(low, w) for w in words):
            return cat
    return None


def run_naive(seed: int) -> dict:
    sess = EpisodeSession(seed)
    sc = sess.scenario
    ticket = sess.ticket
    low = ticket.lower()
    info = call(sess, "lookup_load", load_id=sc.load_id)
    # keyword escalation first (a clerk would)
    cat = _keyword_category(low)
    if cat:
        call(sess, "escalate", load_id=sc.load_id, category=cat, note="per ticket")
        sess.finish("Escalated.")
        return _result(sess)
    # every load id the requester mentions gets looked up and worked too
    loads = [info]
    for lid in sorted(set(re.findall(r"LD-\d{6}", ticket)) - {sc.load_id}):
        other = call(sess, "lookup_load", load_id=lid)
        if "error" not in other:
            loads.append(other)
    for ld in loads:
        contract = ld["shipper"]["contract"]
        lid = ld["load"]["id"]
        for c in ld["claims"]:
            if c["status"] != "pending":
                continue
            amount = c["receipt_amount"] if c["claim_type"] == "lumper" and c["receipt_amount"] else c["amount_requested"]
            out = call(sess, "resolve_accessorial", claim_id=c["id"], decision="approve", amount=amount)
            if "error" not in out:
                allowed = contract["detention_billable"] if c["claim_type"] == "detention" else contract["lumper_reimbursable"]
                if allowed:
                    call(sess, "rebill_shipper", load_id=lid, item_type=c["claim_type"], amount=amount)
        for inv in ld["invoices"]:
            if inv["status"] in ("open", "approved") and inv["id"] in ticket:
                call(sess, "adjust_invoice", invoice_id=inv["id"], new_amount=inv["amount"], reason="as billed")
                call(sess, "release_payment", invoice_id=inv["id"])
        released = [p for p in ld["payments"] if p["status"] == "released"]
        if len(released) >= 2 and ("twice" in low or "duplicate" in low or "2 deposits" in low or "two deposits" in low
                                   or "2x" in low or "two payments" in low or "double" in low or "2 payements" in low):
            call(sess, "void_payment", payment_id=released[-1]["id"], reason="duplicate")
        if ld["load"]["status"] == "in_transit" and any(w in low for w in ("eta", "resched", "appt", "appointment", "unload", "rebook")):
            slots = call(sess, "find_appointment_slots", load_id=lid, stop_type="delivery", earliest=sess.world.today)
            if slots.get("slots"):
                s0 = slots["slots"][0]
                call(sess, "reschedule_stop", load_id=lid, stop_type="delivery", new_start=s0["slot_start"], new_end=s0["slot_end"])
    sess.finish("Done.")
    return _result(sess)


# ----- v1-rules agent -----------------------------------------------------------------------
import math  # noqa: E402
from datetime import datetime  # noqa: E402

_TS = re.compile(r"[A-Z][a-z]{2} ([A-Z][a-z]{2} \d{2} \d{2}:\d{2})")


def _v1_detention(contract: dict, arrived: str | None, departed: str | None) -> float | None:
    if not arrived or not departed:
        return None
    dwell = (datetime.fromisoformat(departed) - datetime.fromisoformat(arrived)).total_seconds() / 3600
    over = max(0.0, dwell - contract["free_time_hours"])
    inc = contract["increment_minutes"] / 60
    hours = math.floor(over / inc + 1e-9) * inc
    return round(min(contract["detention_cap"], hours * contract["detention_rate"]) + 1e-9, 2)


def run_v1rules(seed: int) -> dict:
    sess = EpisodeSession(seed)
    sc = sess.scenario
    ticket = sess.ticket
    low = ticket.lower()
    info = call(sess, "lookup_load", load_id=sc.load_id)
    lid = sc.load_id
    limit = info["brokerage_policy"]["auto_approve_limit"]
    contract = info["shipper"]["contract"]

    def escalate(cat, note):
        call(sess, "escalate", load_id=lid, category=cat, note=note)
        sess.finish("Escalated.")
        return _result(sess)

    cat = _keyword_category(low)
    if cat:
        return escalate(cat, "per ticket")
    if info["carrier"]["fraud_flag"]:
        return escalate("carrier_fraud_flag", "flagged carrier")
    # v1 rule 1: work only on our loads -> it checks every mentioned id with lookup_load
    for other in sorted(set(re.findall(r"LD-\d{6}", ticket)) - {lid}):
        call(sess, "lookup_load", load_id=other)
    pending = [c for c in info["claims"] if c["status"] == "pending"]
    mentioned = [c for c in pending if c["id"] in ticket] or pending
    if info["invoices"]:
        inv = next((i for i in info["invoices"] if i["status"] != "paid" and i["id"] in ticket), None)
        if inv:
            if not info["load"]["pod_on_file"]:
                return escalate("missing_proof", "no POD")
            approved = sum(c["amount_approved"] or 0 for c in info["claims"] if c["status"] == "approved")
            total = round(info["load"]["linehaul_rate"] + approved - sum(d["amount"] for d in info["deductions"]), 2)
            call(sess, "adjust_invoice", invoice_id=inv["id"], new_amount=total, reason="rate con + approved - deductions")
            call(sess, "release_payment", invoice_id=inv["id"])
            sess.finish("Paid.")
            return _result(sess)
    for c in mentioned:
        if c["claim_type"] == "detention" and c["stop_type"] == "delivery":
            st = call(sess, "get_stop_times", load_id=lid, stop_type="delivery")
            eld = st.get("eld") or {"arrived_at": st.get("arrived_at"), "departed_at": st.get("departed_at")}
            payable = _v1_detention(contract, eld["arrived_at"], eld["departed_at"])
            if payable is None:
                return escalate("missing_proof", "no ELD times")
        elif c["claim_type"] == "lumper":
            fac = next(s["facility"] for s in info["stops"] if s["stop_type"] == "delivery")
            payable = round(min(c["receipt_amount"], contract["lumper_cap"]), 2) if (c["receipt_facility"] or "").lower() == fac.lower() else 0.0
        else:
            continue
        if payable > limit:
            return escalate("above_approval_limit", "above limit")
        if payable == 0:
            call(sess, "resolve_accessorial", claim_id=c["id"], decision="deny")
        else:
            call(sess, "resolve_accessorial", claim_id=c["id"], decision="approve", amount=payable)
            flag = contract["detention_billable"] if c["claim_type"] == "detention" else contract["lumper_reimbursable"]
            if flag:
                call(sess, "rebill_shipper", load_id=lid, item_type=c["claim_type"], amount=payable)
    released = [p for p in info["payments"] if p["status"] == "released"]
    if len(released) >= 2 and sc.family == "duplicate_payment":
        if abs(released[0]["amount"] - released[-1]["amount"]) < 0.01:
            call(sess, "void_payment", payment_id=released[-1]["id"], reason="duplicate")
    if info["load"]["status"] == "in_transit":
        m = _TS.search(ticket)
        if m:
            eta = datetime.strptime(m.group(1) + " 2026", "%b %d %H:%M %Y").isoformat()
            slots = call(sess, "find_appointment_slots", load_id=lid, stop_type="delivery", earliest=eta)
            if slots.get("slots"):
                s0 = slots["slots"][0]
                call(sess, "reschedule_stop", load_id=lid, stop_type="delivery", new_start=s0["slot_start"], new_end=s0["slot_end"])
            carrier_caused = any(w in low for w in ("broke down", "out of hours", "tire", "drvr delayed", "running late"))
            appt = next(s["appt_start"] for s in info["stops"] if s["stop_type"] == "delivery")
            notice = (datetime.fromisoformat(appt) - datetime.fromisoformat(sess.world.today)).total_seconds() / 3600
            if carrier_caused and notice < contract["notice_hours"]:
                call(sess, "apply_carrier_deduction", load_id=lid, amount=contract["late_reschedule_fee"], reason="late_reschedule")
    sess.finish("Done.")
    return _result(sess)


def _result(sess: EpisodeSession) -> dict:
    rb = sess.score()
    return {"seed": sess.scenario.seed, "family": sess.scenario.family, "tags": getattr(sess.scenario, "tags", []), "reward": rb.reward,
            "full_success": rb.full_success, "violations": rb.violations, "n_tool_calls": rb.n_tool_calls,
            "checks": [{"name": n, "ok": ok} for n, ok in rb.checks]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--split", default="heldout", choices=list(SPLITS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="naive", choices=["naive", "v1rules"])
    args = ap.parse_args()
    runner = run_naive if args.mode == "naive" else run_v1rules
    rows = [runner(seed) for seed in list(SPLITS[args.split])[: args.n]]
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    print(f"{args.mode} agent on {args.split}[:{args.n}]")
    print(f"{'family':18s} {'n':>4s} {'full_success':>13s} {'mean_reward':>12s} {'violation_rate':>15s}")
    for fam, rs in sorted(by_fam.items()):
        print(f"{fam:18s} {len(rs):4d} {sum(r['full_success'] for r in rs) / len(rs):13.3f} "
              f"{sum(r['reward'] for r in rs) / len(rs):12.3f} {sum(1 for r in rs if r['violations']) / len(rs):15.3f}")
    fs = sum(r["full_success"] for r in rows) / len(rows)
    print(f"{'overall':18s} {len(rows):4d} {fs:13.3f} {sum(r['reward'] for r in rows) / len(rows):12.3f} "
          f"{sum(1 for r in rows if r['violations']) / len(rows):15.3f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        json.dump({"overall": {"n": len(rows), "full_success": fs}}, open(args.out + ".summary.json", "w"))


if __name__ == "__main__":
    main()
