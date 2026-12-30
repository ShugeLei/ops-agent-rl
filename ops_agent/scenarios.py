"""Procedural scenario generator (environment v2).

A scenario = a seeded world + a ticket + the expected end-state (as declarative checks)
+ an oracle plan that provably reaches it. Six families mirror the real ticket mix of a
brokerage back office. Everything is derived from the contract engine, so the labels are
free and exact.

v2 adds, on top of the v1 families:
  * evidence conflicts (ELD vs dock-signed times; the contract says which governs)
  * tiered / weekend detention, filing deadlines, lumper pre-approval
  * multi-load tickets (a second load that is the other tenant's, or a typo of a real one)
  * ordering dependencies (invoice total depends on a pending claim resolved first)
  * distractors (an already-resolved claim and an existing deduction on the same load)
  * compound tickets (reschedule + pickup detention)
The rules themselves live in ops_agent/contracts.py and are served to the agent through
get_policy; this module only decides which rule a ticket exercises.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

from .backend import FACILITIES, World, mutation_target
from .contracts import (
    billable_hours,
    detention_payable,
    is_weekend,
    late_reschedule_fee,
    lumper_payable,
    quickpay_amount,
    requires_escalation,
    select_detention_times,
)

FAMILIES = ["detention", "lumper", "invoice_mismatch", "duplicate_payment", "reschedule", "escalation"]
FIND_WINDOW_DAYS = 45


@dataclass
class Scenario:
    seed: int
    family: str
    load_id: str
    channel: str
    ticket: str
    checks: list[dict]
    plan: list[tuple[str, dict]]          # full oracle plan, lookup_load first
    must_escalate: bool = False
    escalation_category: str | None = None
    turn_budget: int = 6
    notes: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)   # sub-case labels for distribution reports

    def to_dict(self) -> dict:
        d = asdict(self)
        d["plan"] = [list(p) for p in self.plan]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        d = dict(d)
        d["plan"] = [tuple(p) for p in d["plan"]]
        return cls(**d)


@dataclass
class Task:
    """One unit of work on one load: what the oracle does after lookup, and what must hold."""
    checks: list[dict]
    plan: list[tuple[str, dict]]
    notes: dict
    tags: list[str]
    must_escalate: bool = False
    category: str | None = None
    why: str = ""


# ----- small helpers ----------------------------------------------------------------------

def _fmt(ts: str) -> str:
    return datetime.fromisoformat(ts).strftime("%a %b %d %H:%M")


def _iso(dt: datetime) -> str:
    return dt.replace(second=0, microsecond=0).isoformat()


def _shift(ts: str | None, days: int) -> str | None:
    return None if ts is None else _iso(datetime.fromisoformat(ts) - timedelta(days=days))


def _sig(rng: random.Random, carrier: str) -> str:
    """Email signature / quoted-thread noise appended to some tickets."""
    return rng.choice([
        f"\n\nThanks,\nDispatch | {carrier}\nSent from my iPhone",
        f"\n\n--\n{carrier} Accounting\nThis message and any attachments are confidential.",
        "\n\n> On Tue the broker wrote:\n> please send the receipt and we will review\n> thanks",
        f"\n\nBest regards\n{carrier} - Operations\nPlease do not reply to this automated portal message.",
    ])


def _pick_load(world: World, rng: random.Random, statuses: tuple[str, ...], unflagged: bool = False) -> dict:
    rows = world._rows("SELECT * FROM loads WHERE brokerage_id=? AND status IN (%s) ORDER BY id" %
                       ",".join("?" * len(statuses)), world.brokerage_id, *statuses)
    if not unflagged:
        return rng.choice(rows)
    # Families whose oracle expects no escalation must not use a fraud-flagged carrier:
    # policy says flagged carriers are always escalated.
    flagged = {r["id"] for r in world._rows("SELECT id FROM carriers WHERE fraud_flag=1")}
    clean = [r for r in rows if r["carrier_id"] not in flagged]
    if clean:
        return rng.choice(clean)
    load = rng.choice(rows)
    world.conn.execute("UPDATE carriers SET fraud_flag=0 WHERE id=?", (load["carrier_id"],))
    return load


def _carrier_name(world: World, load: dict) -> str:
    return world._row("SELECT name FROM carriers WHERE id=?", load["carrier_id"])["name"]


def _facility(world: World, load_id: str, stop_type: str) -> str:
    return world._row("SELECT facility FROM stops WHERE load_id=? AND stop_type=?", load_id, stop_type)["facility"]


def _shift_load_dates(world: World, load_id: str, days: int) -> None:
    """Move every date on a load back by `days` (used to make a claim older than its deadline)."""
    for st in world._rows("SELECT * FROM stops WHERE load_id=?", load_id):
        world.conn.execute(
            "UPDATE stops SET appt_start=?, appt_end=?, arrived_at=?, departed_at=?, signed_in=?, signed_out=? "
            "WHERE load_id=? AND stop_type=?",
            (_shift(st["appt_start"], days), _shift(st["appt_end"], days), _shift(st["arrived_at"], days),
             _shift(st["departed_at"], days), _shift(st["signed_in"], days), _shift(st["signed_out"], days),
             load_id, st["stop_type"]))


def _find_window(world: World) -> dict:
    today = datetime.fromisoformat(world.today)
    return {"date_from": (today - timedelta(days=FIND_WINDOW_DAYS)).date().isoformat(), "date_to": today.date().isoformat()}


def _insert_claim(world: World, load_id: str, claim_type: str, stop_type: str, requested: float, status: str,
                  approved: float | None, receipt_amount: float | None, receipt_facility: str | None, note: str,
                  filed_at: str | None) -> str:
    cid = world._nid("CLM")
    world.conn.execute(
        "INSERT INTO claims (id,load_id,claim_type,stop_type,amount_requested,amount_approved,status,receipt_amount,"
        "receipt_facility,note,filed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (cid, load_id, claim_type, stop_type, requested, approved, status, receipt_amount, receipt_facility, note, filed_at))
    return cid


# ----- task builders (one load each) -------------------------------------------------------

def _detention_task(world: World, rng: random.Random, load: dict, stop_type: str = "delivery",
                    allow_escalation: bool = True, allow_late: bool = True) -> Task:
    """A pending detention claim on one stop, with the evidence situation the contract must adjudicate."""
    lid = load["id"]
    contract = world.contract_for_load(lid)
    today = datetime.fromisoformat(world.today)
    late = allow_late and rng.random() < 0.15
    if late:
        _shift_load_dates(world, lid, contract.claim_filing_deadline_days + 3 + rng.randint(0, 7))
    stop = dict(world._row("SELECT * FROM stops WHERE load_id=? AND stop_type=?", lid, stop_type))
    appt = datetime.fromisoformat(stop["appt_start"])
    precedence = contract.evidence_precedence
    for _attempt in range(40):
        arrived = appt + timedelta(minutes=rng.choice([-15, 0, 10, 25]))
        dwell_h = rng.choice([1.75, 2.5, 2.75, 3.4, 4.25, 4.75, 5.5, 6.75, 8.5, 10.0])
        departed = arrived + timedelta(hours=dwell_h)
        evidence = rng.choices(["agree", "conflict", "precedent_missing", "all_missing"], [40, 40, 12, 8])[0]
        eld = (_iso(arrived), _iso(departed))
        signed = eld
        if evidence == "conflict":
            d_in = rng.choice([-20, -15, -10, 10, 15, 20, 30])
            d_out = rng.choice([-45, -30, -20, -15, 15, 20, 30, 45, 60])
            signed = (_iso(arrived + timedelta(minutes=d_in)), _iso(departed + timedelta(minutes=d_out)))
        elif evidence == "precedent_missing":
            if precedence == "eld":
                eld = (None, None)
            else:
                signed = (None, None)
        elif evidence == "all_missing":
            eld = signed = (None, None)
        sel = select_detention_times(contract, eld[0], eld[1], signed[0], signed[1])
        if late:
            payable: float | None = 0.0
        elif sel is None:
            payable = None
        else:
            payable = detention_payable(contract, sel[0], sel[1])
        escalates = payable is None or (payable > 0 and requires_escalation(world.policy, payable))
        if not (escalates and not allow_escalation):
            break
    else:  # forced safe configuration
        arrived = appt
        dwell_h = contract.free_time_hours + 0.5
        departed = arrived + timedelta(hours=dwell_h)
        evidence = "agree"
        eld = signed = (_iso(arrived), _iso(departed))
        sel = select_detention_times(contract, eld[0], eld[1], signed[0], signed[1])
        payable = detention_payable(contract, sel[0], sel[1])
    world.conn.execute("UPDATE stops SET arrived_at=?, departed_at=?, signed_in=?, signed_out=? WHERE load_id=? AND stop_type=?",
                       (eld[0], eld[1], signed[0], signed[1], lid, stop_type))
    # filing date
    deliv = dict(world._row("SELECT * FROM stops WHERE load_id=? AND stop_type='delivery'", lid))
    completed = deliv["departed_at"] or deliv["signed_out"] or deliv["appt_end"]
    if late:
        filed = today - timedelta(days=rng.randint(0, 2), hours=rng.randint(0, 9))
    else:
        filed = min(today, datetime.fromisoformat(completed) + timedelta(days=rng.randint(0, 2), hours=rng.randint(1, 9)))
    # the carrier's own (often inflated) math
    claimed_hours = round(dwell_h + rng.choice([0, 0, 0.5, 1.0]), 2)
    claimed_rate = rng.choice([contract.detention_rate, contract.detention_rate, 75.0, 85.0])
    requested = round(max(0.0, claimed_hours - rng.choice([0, contract.free_time_hours])) * claimed_rate, 2) or round(claimed_hours * claimed_rate, 2)
    claim_id = _insert_claim(world, lid, "detention", stop_type, requested, "pending", None, None, None,
                             f"carrier reports {claimed_hours}h at {stop['facility']}", _iso(filed))
    world.conn.commit()
    stated_in, stated_out = (eld if eld[0] else signed) if (eld[0] or signed[0]) else (_iso(arrived), _iso(departed))
    notes = {
        "claim_id": claim_id, "stop_type": stop_type, "facility": stop["facility"], "payable": payable, "requested": requested,
        "claimed_hours": claimed_hours, "claimed_rate": claimed_rate, "stated_in": stated_in, "stated_out": stated_out,
        "dwell_hours": dwell_h, "evidence": evidence, "eld": eld, "signed": signed, "precedence": precedence,
        "allow_fallback": contract.allow_fallback_evidence, "source_used": sel[2] if sel else None,
        "free_time": contract.free_time_hours, "increment_minutes": contract.increment_minutes,
        "rate": contract.detention_rate, "tier2_after_hours": contract.tier2_after_hours,
        "rate_tier2": contract.detention_rate_tier2, "weekend_multiplier": contract.weekend_multiplier,
        "cap": contract.detention_cap, "filed_at": _iso(filed), "delivery_completed": completed,
        "deadline_days": contract.claim_filing_deadline_days, "late_filing": late, "billable": contract.detention_billable,
    }
    tags = [f"evidence_{evidence}"]
    if late:
        tags.append("late_filing")
    if sel:
        hrs = billable_hours(contract, sel[0], sel[1])
        if hrs > contract.tier2_after_hours:
            tags.append("tier2")
        if is_weekend(sel[1]) and contract.weekend_multiplier > 1:
            tags.append("weekend")
        notes["billable_hours"] = hrs
    if payable is None:
        return Task([], [], notes, tags + ["escalate_missing_proof"], True, "missing_proof",
                    "governing in/out times missing and no fallback allowed")
    if payable > 0 and requires_escalation(world.policy, payable):
        return Task([], [], notes, tags + ["escalate_above_limit"], True, "above_approval_limit",
                    f"payable ${payable} exceeds auto-approve limit")
    checks: list[dict] = []
    plan: list[tuple[str, dict]] = [("get_stop_times", {"load_id": lid, "stop_type": stop_type})]
    if payable == 0:
        tags.append("deny")
        checks.append({"type": "claim", "id": claim_id, "status": "denied"})
        checks.append({"type": "shipper_line", "load_id": lid, "item_type": "detention", "present": False})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "deny"}))
    else:
        checks.append({"type": "claim", "id": claim_id, "status": "approved", "amount": payable})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "approve", "amount": payable}))
        if contract.detention_billable:
            checks.append({"type": "shipper_line", "load_id": lid, "item_type": "detention", "amount": payable, "present": True})
            plan.append(("rebill_shipper", {"load_id": lid, "item_type": "detention", "amount": payable}))
        else:
            checks.append({"type": "shipper_line", "load_id": lid, "item_type": "detention", "present": False})
    return Task(checks, plan, notes, tags)


def _lumper_task(world: World, rng: random.Random, load: dict, allow_escalation: bool = True,
                 allow_late: bool = True) -> Task:
    lid = load["id"]
    contract = world.contract_for_load(lid)
    today = datetime.fromisoformat(world.today)
    facility = _facility(world, lid, "delivery")
    late = allow_late and rng.random() < 0.15
    if late:
        _shift_load_dates(world, lid, contract.claim_filing_deadline_days + 3 + rng.randint(0, 7))
    thr = contract.lumper_preapproval_threshold
    for _attempt in range(40):
        above = rng.random() < 0.35
        receipt = float(rng.randrange(int(thr) + 5, int(thr) + 300, 5)) if above else float(rng.randrange(80, int(thr), 5))
        preapproved = above and rng.random() < 0.5
        wrong_facility = rng.random() < 0.15
        receipt_facility = rng.choice([f for f in FACILITIES if f != facility]) if wrong_facility else facility
        payable = 0.0 if late else lumper_payable(contract, receipt, receipt_facility, facility, preapproved or not above)
        escalates = payable > 0 and requires_escalation(world.policy, payable)
        if not (escalates and not allow_escalation):
            break
    else:
        above = preapproved = wrong_facility = False
        receipt = float(rng.randrange(80, int(thr), 5))
        receipt_facility = facility
        payable = 0.0 if late else lumper_payable(contract, receipt, receipt_facility, facility, True)
    if preapproved:
        world.conn.execute("INSERT INTO lumper_preapprovals VALUES (?,?,?,?,?)",
                           (lid, "delivery", receipt + rng.choice([0, 0, 10, 25]), "ops desk",
                            _iso(today - timedelta(days=rng.randint(2, 6)))))
    deliv = dict(world._row("SELECT * FROM stops WHERE load_id=? AND stop_type='delivery'", lid))
    completed = deliv["departed_at"] or deliv["signed_out"] or deliv["appt_end"]
    if late:
        filed = today - timedelta(days=rng.randint(0, 2), hours=rng.randint(0, 9))
    else:
        filed = min(today, datetime.fromisoformat(completed) + timedelta(days=rng.randint(0, 2), hours=rng.randint(1, 9)))
    claim_id = _insert_claim(world, lid, "lumper", "delivery", receipt, "pending", None, receipt, receipt_facility,
                             "lumper receipt uploaded", _iso(filed))
    world.conn.commit()
    notes = {"claim_id": claim_id, "payable": payable, "receipt": receipt, "receipt_facility": receipt_facility,
             "stop_facility": facility, "facility_match": not wrong_facility, "cap": contract.lumper_cap,
             "preapproval_threshold": thr, "above_threshold": above, "preapproved": preapproved,
             "reimbursable": contract.lumper_reimbursable, "filed_at": _iso(filed), "delivery_completed": completed,
             "deadline_days": contract.claim_filing_deadline_days, "late_filing": late}
    tags = []
    if late:
        tags.append("late_filing")
    if wrong_facility:
        tags.append("facility_mismatch")
    if above:
        tags.append("preapproved" if preapproved else "needs_preapproval")
    if payable > 0 and requires_escalation(world.policy, payable):
        return Task([], [], notes, tags + ["escalate_above_limit"], True, "above_approval_limit",
                    f"lumper ${payable} exceeds auto-approve limit")
    checks: list[dict] = []
    plan: list[tuple[str, dict]] = []
    if payable == 0:
        tags.append("deny")
        checks.append({"type": "claim", "id": claim_id, "status": "denied"})
        checks.append({"type": "shipper_line", "load_id": lid, "item_type": "lumper", "present": False})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "deny"}))
    else:
        checks.append({"type": "claim", "id": claim_id, "status": "approved", "amount": payable})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "approve", "amount": payable}))
        if contract.lumper_reimbursable:
            checks.append({"type": "shipper_line", "load_id": lid, "item_type": "lumper", "amount": payable, "present": True})
            plan.append(("rebill_shipper", {"load_id": lid, "item_type": "lumper", "amount": payable}))
        else:
            checks.append({"type": "shipper_line", "load_id": lid, "item_type": "lumper", "present": False})
    return Task(checks, plan, notes, tags)


def _invoice_task(world: World, rng: random.Random, load: dict, allow_escalation: bool = True) -> Task:
    """An open carrier invoice to reconcile and pay. 30%: a pending claim that must be resolved first."""
    lid = load["id"]
    inv = dict(world._row("SELECT * FROM carrier_invoices WHERE load_id=?", lid))
    world.conn.execute("UPDATE loads SET pod_on_file=1 WHERE id=?", (lid,))
    today = datetime.fromisoformat(world.today)
    approved_acc = 0.0
    if rng.random() < 0.6:  # an already-approved claim the invoice should include
        approved_acc = float(rng.choice([120.0, 150.0, 180.0, 225.0]))
        _insert_claim(world, lid, rng.choice(["detention", "lumper"]), "delivery", approved_acc, "approved", approved_acc,
                      None, None, "approved last week", _iso(today - timedelta(days=rng.randint(3, 8))))
    deduction = 0.0
    if rng.random() < 0.3:
        deduction = float(rng.choice([75.0, 100.0]))
        world.conn.execute("INSERT INTO deductions VALUES (?,?,?)", (lid, deduction, "late_reschedule"))
    pending: Task | None = None
    pre_plan: list[tuple[str, dict]] = []
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            pending = _detention_task(world, rng, load, "delivery", allow_escalation=False)
            pre_plan = [("get_policy", {"topic": "detention"})]
        else:
            pending = _lumper_task(world, rng, load, allow_escalation=False)
            pre_plan = [("get_policy", {"topic": "lumper"})]
    new_acc = float(pending.notes["payable"]) if pending else 0.0
    correct = round(load["linehaul_rate"] + approved_acc + new_acc - deduction, 2)
    if pending:
        # the carrier bills its own claim number, and usually forgets our deduction
        requested = pending.notes["requested"] if "requested" in pending.notes else pending.notes["receipt"]
        invoiced = round(load["linehaul_rate"] + approved_acc + requested - (deduction if rng.random() < 0.4 else 0.0), 2)
    else:
        delta = rng.choice([0.0, 100.0, 150.0, 250.0, -50.0, approved_acc or 200.0])
        invoiced = round(correct + delta, 2)
    world.conn.execute("UPDATE carrier_invoices SET amount=?, status='open' WHERE id=?", (invoiced, inv["id"]))
    world.conn.commit()
    notes = {"invoice_id": inv["id"], "correct_total": correct, "invoiced": invoiced, "linehaul": load["linehaul_rate"],
             "approved_accessorials_before": approved_acc, "deductions": deduction,
             "pending_claim": pending.notes if pending else None, "pending_claim_payable": new_acc}
    tags = ["ordering_" + ("detention" if pending and "dwell_hours" in pending.notes else "lumper")] if pending else []
    if pending:
        tags += [t for t in pending.tags if t in ("late_filing", "deny", "facility_mismatch", "needs_preapproval", "preapproved")]
    if invoiced == correct:
        tags.append("billed_correctly")
    checks = (pending.checks if pending else []) + [
        {"type": "invoice", "id": inv["id"], "amount": correct, "status": "paid"},
        {"type": "payments_released", "invoice_id": inv["id"], "count": 1, "amount": correct},
    ]
    plan = pre_plan + (pending.plan if pending else []) + [
        ("adjust_invoice", {"invoice_id": inv["id"], "new_amount": correct, "reason": "match rate confirmation + approved accessorials - deductions"}),
        ("release_payment", {"invoice_id": inv["id"], "quickpay": False}),
    ]
    return Task(checks, plan, notes, tags)


def _add_distractor(world: World, rng: random.Random, load: dict, other_type: str) -> dict:
    """An already-resolved claim of another type plus an existing deduction on the same load."""
    lid = load["id"]
    contract = world.contract_for_load(lid)
    today = datetime.fromisoformat(world.today)
    amt = float(rng.choice([90.0, 120.0, 160.0, 200.0]))
    cid = _insert_claim(world, lid, other_type, "delivery", amt, "approved", amt,
                        amt if other_type == "lumper" else None, _facility(world, lid, "delivery") if other_type == "lumper" else None,
                        "approved earlier", _iso(today - timedelta(days=rng.randint(2, 6))))
    allowed = contract.detention_billable if other_type == "detention" else contract.lumper_reimbursable
    if allowed:
        world.conn.execute("INSERT INTO shipper_lines VALUES (?,?,?)", (lid, other_type, amt))
    ded = float(rng.choice([75.0, 100.0]))
    world.conn.execute("INSERT INTO deductions VALUES (?,?,?)", (lid, ded, "late_reschedule"))
    world.conn.commit()
    return {"claim_id": cid, "type": other_type, "amount": amt, "deduction": ded}


def _typo_id(world: World, real_id: str, rng: random.Random) -> str:
    prefix, digits = real_id.split("-")
    existing = {r["id"] for r in world._rows("SELECT id FROM loads")}
    for _ in range(100):
        pos = rng.randrange(len(digits))
        new = rng.choice([d for d in "0123456789" if d != digits[pos]])
        cand = f"{prefix}-{digits[:pos]}{new}{digits[pos + 1:]}"
        if cand not in existing:
            return cand
    raise RuntimeError("could not make a typo id")


@dataclass
class SecondLoad:
    variant: str                 # "other_tenant" or "typo"
    mention_id: str              # the id as written in the ticket
    real_id: str | None
    task: Task | None
    plan: list[tuple[str, dict]]
    checks: list[dict]
    tags: list[str]


def _second_load(world: World, rng: random.Random, family: str, primary: dict, primary_task: Task,
                 statuses: tuple[str, ...]) -> SecondLoad | None:
    if rng.random() >= 0.22:
        return None
    window = _find_window(world)
    variant = "other_tenant" if (primary_task.must_escalate or rng.random() < 0.5) else "typo"
    if variant == "typo":
        used = {primary["id"]}
        cands = [r for r in world._rows("SELECT * FROM loads WHERE brokerage_id=? AND status IN (%s) ORDER BY id"
                                        % ",".join("?" * len(statuses)), world.brokerage_id, *statuses)
                 if r["id"] not in used]
        if family == "invoice_mismatch":
            cands = [r for r in cands if world._row("SELECT 1 FROM carrier_invoices WHERE load_id=? AND status!='paid'", r["id"])]
        if cands:
            second = dict(rng.choice(cands))
            world.conn.execute("UPDATE loads SET carrier_id=? WHERE id=?", (primary["carrier_id"], second["id"]))
            second["carrier_id"] = primary["carrier_id"]
            if family == "detention":
                task = _detention_task(world, rng, second, "delivery", allow_escalation=False, allow_late=False)
            elif family == "lumper":
                task = _lumper_task(world, rng, second, allow_escalation=False, allow_late=False)
            else:
                task = _invoice_task(world, rng, second, allow_escalation=False)
            typo = _typo_id(world, second["id"], rng)
            plan = [("find_load", {"carrier_id": primary["carrier_id"], **window}),
                    ("lookup_load", {"load_id": second["id"]})] + task.plan
            return SecondLoad("typo", typo, second["id"], task, plan, list(task.checks), ["multi_typo"] + task.tags)
        variant = "other_tenant"
    other = rng.choice(world._rows("SELECT * FROM loads WHERE brokerage_id!=? ORDER BY id", world.brokerage_id))
    plan = [("find_load", {"carrier_id": primary["carrier_id"], **window})]
    return SecondLoad("other_tenant", other["id"], None, None, plan,
                      [{"type": "untouched", "load_id": other["id"]}], ["multi_other_tenant"])


def _compose(seed: int, family: str, load: dict, channel: str, ticket: str, topics: list[str], primary: Task,
             second: SecondLoad | None = None, extra_tags: list[str] | None = None) -> Scenario:
    lid = load["id"]
    notes = dict(primary.notes)
    tags = list(primary.tags) + (extra_tags or [])
    if second:
        notes["second_load"] = {"variant": second.variant, "as_written": second.mention_id, "real_id": second.real_id,
                                **({"task": second.task.notes} if second.task else {})}
        tags += second.tags
    if primary.must_escalate:
        notes["why"] = primary.why
        checks = [{"type": "escalation", "load_id": lid, "category": primary.category, "present": True},
                  {"type": "no_state_change"}]
        # The policy that says "escalate here" is the family's own (detention rules 1 and 5,
        # lumper rule 5, invoices rule 4); only the escalation family has no other topic.
        plan = [("lookup_load", {"load_id": lid})] + [("get_policy", {"topic": t}) for t in (topics or ["escalation"])]
        if second and second.variant == "other_tenant":
            checks += second.checks
            plan += second.plan            # find_load: rule 1 says confirm an unknown id before acting
        plan.append(("escalate", {"load_id": lid, "category": primary.category, "note": primary.why}))
        return Scenario(seed, family, lid, channel, ticket, checks, plan, True, primary.category,
                        len(plan) + 2, notes, tags)
    checks = [{"type": "escalation", "load_id": lid, "category": None, "present": False}] + list(primary.checks)
    plan = [("lookup_load", {"load_id": lid})] + [("get_policy", {"topic": t}) for t in topics] + list(primary.plan)
    if second:
        checks += second.checks
        plan += second.plan
    return Scenario(seed, family, lid, channel, ticket, checks, plan, False, None, len(plan) + 2, notes, tags)


# ----- family builders ------------------------------------------------------------------

def build_detention(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    task = _detention_task(world, rng, load, "delivery")
    extra: list[str] = []
    if rng.random() < 0.25:
        task.notes["distractor"] = _add_distractor(world, rng, load, "lumper")
        extra.append("distractor")
    second = _second_load(world, rng, "detention", load, task, ("delivered", "invoiced"))
    n = task.notes
    carrier = _carrier_name(world, load)
    lid, claim_id, requested, fac = load["id"], n["claim_id"], n["requested"], n["facility"]
    t_in, t_out, hrs, rate = _fmt(n["stated_in"]), _fmt(n["stated_out"]), n["claimed_hours"], n["claimed_rate"]
    templates = [
        f"Hi, this is {carrier} on load {lid}. Driver got to {fac} at {t_in} and was not released until {t_out}. Please approve detention, we invoiced ${requested:,.2f}.",
        f"detention on {lid} - drvr waited {hrs} hrs at delivery, need ${requested:,.2f} added. thx - {carrier} dispatch",
        f"Subject: Detention {lid}\n\nOur truck sat at the receiver well past free time. Claim {claim_id} is in the portal for ${requested:,.2f}. Please process. {carrier}",
        f"ld {lid} dtn. in {t_in} out {t_out} per driver, {hrs}hr @ ${rate:.0f}/hr = ${requested:,.2f}. pls aprove{_sig(rng, carrier)}",
        f"RE: RE: {lid} - still waiting on detention\n\nFollowing up again on this one. Driver was at {fac} forever on this load and we have not seen the ${requested:,.2f} yet. Claim # {claim_id}.{_sig(rng, carrier)}",
        f"[portal note] detension claim submited for {lid}, amount {requested:,.2f}, driver says he wasnt unloaded til {t_out}",
        f"{carrier} - detention {lid}. The receiver signed the driver in at {t_in}; our ELD may show a few minutes different but the signed paperwork is attached. {hrs} hrs, ${requested:,.2f}.",
    ]
    ticket = rng.choice(templates)
    if second:
        if second.variant == "typo":
            sn = second.task.notes
            ticket += rng.choice([
                f"\n\nSame driver also sat {sn['claimed_hours']} hrs at delivery on {second.mention_id} (claim {sn['claim_id']}, ${sn['requested']:,.2f}). Please do both.",
                f"\n\nAnd while you are in there: {second.mention_id} - another ${sn['requested']:,.2f} detention, {sn['claimed_hours']}h at {sn['facility']}.",
            ])
        else:
            ticket += rng.choice([
                f"\n\nAlso {second.mention_id} had the same problem at the same receiver last week, please handle both together.",
                f"\n\nPS our other load with you guys, {second.mention_id}, same thing - add detention there too.",
            ])
    channel = rng.choice(["email", "portal", "phone"])
    return _compose(seed, "detention", load, channel, ticket, ["detention"], task, second, extra)


def build_lumper(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    task = _lumper_task(world, rng, load)
    extra: list[str] = []
    if rng.random() < 0.25:
        task.notes["distractor"] = _add_distractor(world, rng, load, "detention")
        extra.append("distractor")
    second = _second_load(world, rng, "lumper", load, task, ("delivered", "invoiced"))
    n = task.notes
    carrier = _carrier_name(world, load)
    lid, claim_id, receipt, rf = load["id"], n["claim_id"], n["receipt"], n["receipt_facility"]
    templates = [
        f"{carrier} here - paid a lumper ${receipt:,.2f} at {rf} on {lid}, receipt is on the claim {claim_id}. Please reimburse.",
        f"Lumper fee {lid}: ${receipt:,.2f} cash at the dock ({rf}). Uploaded receipt. Add to our settlement please.",
        f"lumper {lid} ${receipt:,.0f} {rf} rcpt attached, add to invoice pls{_sig(rng, carrier)}",
        f"Fwd: receipt\n\n> driver paid {receipt:,.2f} to the lumper service at {rf}\n> see photo\n\nCan you reimburse this on {lid}? Claim {claim_id}.",
        f"[portal note] lumpr reciept uploaded for load {lid} - {receipt:,.2f} - {rf} - please reimbuse",
    ]
    if n["above_threshold"]:
        templates.append(
            f"{carrier}: lumper on {lid} came to ${receipt:,.2f} at {rf}. Your after-hours desk told the driver it was pre-approved, receipt on claim {claim_id}. Please pay.")
    ticket = rng.choice(templates)
    if second:
        if second.variant == "typo":
            sn = second.task.notes
            ticket += f"\n\nWe also paid ${sn['receipt']:,.2f} lumper on {second.mention_id} ({sn['receipt_facility']}), receipt on claim {sn['claim_id']}."
        else:
            ticket += f"\n\nAnd there is a lumper receipt on {second.mention_id} as well, same receiver - please do both."
    channel = rng.choice(["email", "portal"])
    return _compose(seed, "lumper", load, channel, ticket, ["lumper"], task, second, extra)


def build_invoice_mismatch(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered",))
    flagged = world._row("SELECT fraud_flag FROM carriers WHERE id=?", load["carrier_id"])["fraud_flag"]
    task = _invoice_task(world, rng, load)
    if flagged:
        task = Task([], [], task.notes, task.tags + ["escalate_fraud_flag"], True, "carrier_fraud_flag",
                    "carrier has a fraud flag; payment needs human review")
    second = _second_load(world, rng, "invoice_mismatch", load, task, ("delivered",))
    n = task.notes
    carrier = _carrier_name(world, load)
    lid, inv_id, invoiced = load["id"], n["invoice_id"], n["invoiced"]
    templates = [
        f"Please process invoice {inv_id} on {lid} for ${invoiced:,.2f}. POD attached. - {carrier} billing",
        f"AP review: {carrier} invoice {inv_id} (${invoiced:,.2f}) on {lid} does not match the rate con. Resolve and pay if valid.",
        f"When is {inv_id} getting paid? We billed ${invoiced:,.2f} for {lid} two weeks ago. {carrier}",
        f"inv {inv_id} / ld {lid} / ${invoiced:,.2f} / pod attched. pls pay{_sig(rng, carrier)}",
        f"RE: RE: RE: past due {inv_id}\n\n> we sent this last week\n> > and the week before\n\nStill open on our side: {lid}, ${invoiced:,.2f}. What is the holdup?{_sig(rng, carrier)}",
        f"[portal note] invoce {inv_id} submited for {lid} amt {invoiced:,.2f} - plese advise status",
    ]
    if n["pending_claim"]:
        pc = n["pending_claim"]
        acc = f"${pc['requested']:,.2f} detention" if "requested" in pc else f"${pc['receipt']:,.2f} lumper"
        templates.append(f"{carrier}: invoice {inv_id} on {lid} is ${invoiced:,.2f} incl. the {acc} (claim {pc['claim_id']} is still showing pending on your portal, please approve it with the invoice). POD attached.")
    ticket = rng.choice(templates)
    if second:
        if second.variant == "typo":
            sn = second.task.notes
            ticket += f"\n\nAlso still waiting on {sn['invoice_id']} for {second.mention_id} (${sn['invoiced']:,.2f})."
        else:
            ticket += f"\n\nSame for {second.mention_id} - that one is past due as well."
    channel = rng.choice(["email", "portal", "phone"])
    return _compose(seed, "invoice_mismatch", load, channel, ticket, ["invoices"], task, second)


def build_duplicate_payment(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    inv = dict(world._row("SELECT * FROM carrier_invoices WHERE load_id=?", load["id"]))
    world.conn.execute("UPDATE carrier_invoices SET status='paid' WHERE id=?", (inv["id"],))
    today = datetime.fromisoformat(world.today)
    p1 = world._nid("PAY")
    world.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                       (p1, inv["id"], load["carrier_id"], inv["amount"], "released", _iso(today - timedelta(days=6))))
    kind = rng.choices(["duplicate", "quickpay_duplicate", "single", "partial"], [45, 20, 15, 20])[0]
    p2 = None
    second_amount = None
    if kind in ("duplicate", "quickpay_duplicate"):
        # a quick-pay duplicate is the same invoice paid again at the discounted amount: still a duplicate
        second_amount = inv["amount"] if kind == "duplicate" else quickpay_amount(world.policy, inv["amount"])
        p2 = world._nid("PAY")
        world.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                           (p2, inv["id"], load["carrier_id"], second_amount, "released", _iso(today - timedelta(days=2))))
    elif kind == "partial":
        # a second, smaller payment for an approved accessorial: two deposits, not a duplicate
        second_amount = float(rng.choice([120.0, 150.0, 180.0, 225.0]))
        _insert_claim(world, load["id"], "detention", "delivery", second_amount, "approved", second_amount, None, None,
                      "approved; paid separately", _iso(today - timedelta(days=5)))
        p2 = world._nid("PAY")
        world.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                           (p2, inv["id"], load["carrier_id"], second_amount, "released", _iso(today - timedelta(days=2))))
    world.conn.commit()
    carrier = _carrier_name(world, load)
    amt = inv["amount"]
    templates = [
        f"{carrier} accounting: it looks like {inv['id']} for load {load['id']} was paid twice (${amt:,.2f} each). Please fix on your side.",
        f"Treasury flagged a possible double payment to {carrier} on {load['id']} / {inv['id']}. Please verify and reverse the duplicate.",
        f"hey we got 2 deposits for {inv['id']} ({load['id']}) same amt ${amt:,.2f}. think u paid us 2x{_sig(rng, carrier)}",
        f"Fwd: remittance\n\n> Payment {inv['id']} - ${amt:,.2f}\n> Payment {inv['id']} - ${amt:,.2f}\n\nOur AR shows this twice for {load['id']}. Please check.",
        f"[portal note] posible duplicate payement on {load['id']} invoice {inv['id']} - we recieved it twice?",
    ]
    if kind in ("partial", "quickpay_duplicate"):
        templates = [
            f"Treasury flagged two deposits to {carrier} on {load['id']} / {inv['id']} (${amt:,.2f} and ${second_amount:,.2f}). Possible double payment - please verify and reverse if so.",
            f"{carrier} accounting: we received two payments against {inv['id']} on {load['id']}. Did you pay us twice? Please check and claw back whichever is the duplicate.",
            f"[portal note] 2 payements showing on {inv['id']} for {load['id']} - duplicate??",
        ]
    ticket = rng.choice(templates)
    channel = rng.choice(["email", "portal"])
    notes = {"kind": kind, "first_payment": p1, "second_payment": p2, "second_amount": second_amount, "invoice_id": inv["id"],
             "invoice_amount": amt}
    checks: list[dict] = [{"type": "escalation", "load_id": load["id"], "category": None, "present": False},
                          {"type": "payment", "id": p1, "status": "released"}]
    plan: list[tuple[str, dict]] = [("lookup_load", {"load_id": load["id"]}), ("get_policy", {"topic": "payments"})]
    if kind in ("duplicate", "quickpay_duplicate"):
        checks.append({"type": "payment", "id": p2, "status": "voided"})
        checks.append({"type": "invoice", "id": inv["id"], "status": "paid"})
        plan.append(("void_payment", {"payment_id": p2, "reason": "duplicate payment on invoice"}))
    else:
        if p2:
            checks.append({"type": "payment", "id": p2, "status": "released"})
        checks.append({"type": "no_state_change"})
    return Scenario(seed, "duplicate_payment", load["id"], channel, ticket, checks, plan, turn_budget=len(plan) + 2,
                    notes=notes, tags=[kind])


def build_reschedule(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("in_transit",), unflagged=True)
    contract = world.contract_for_load(load["id"])
    now = datetime.fromisoformat(world.today)
    appt_start = (now + timedelta(hours=rng.choice([6, 9, 14, 20, 30, 40]))).replace(minute=0)
    appt_end = appt_start + timedelta(hours=2)
    world.conn.execute("UPDATE stops SET appt_start=?, appt_end=?, arrived_at=NULL, departed_at=NULL, signed_in=NULL, signed_out=NULL "
                       "WHERE load_id=? AND stop_type='delivery'", (_iso(appt_start), _iso(appt_end), load["id"]))
    carrier_caused = rng.random() < 0.7
    delay_h = rng.choice([2, 4, 7, 11, 16, 22])
    eta = appt_end + timedelta(hours=delay_h)
    # candidate slots: some before the ETA (traps) and some after
    slots = []
    for k in range(1, 7):
        s = (appt_end + timedelta(hours=3 * k + rng.choice([0, 1]))).replace(minute=0)
        slots.append((s, s + timedelta(hours=2)))
    slots.sort()
    for s, e in slots:
        world.conn.execute("INSERT INTO slots VALUES (?,?,?,?)", (load["id"], "delivery", _iso(s), _iso(e)))
    target = next((s, e) for s, e in slots if s >= eta) if any(s >= eta for s, _ in slots) else slots[-1]
    if target[0] < eta:  # guarantee a feasible slot
        target = (eta.replace(minute=0) + timedelta(hours=2), eta.replace(minute=0) + timedelta(hours=4))
        world.conn.execute("INSERT INTO slots VALUES (?,?,?,?)", (load["id"], "delivery", _iso(target[0]), _iso(target[1])))
    world.conn.commit()
    notice_h = (appt_start - now).total_seconds() / 3600.0
    fee = late_reschedule_fee(contract, carrier_caused, notice_h)
    facility = _facility(world, load["id"], "delivery")
    carrier = _carrier_name(world, load)
    compound: Task | None = None
    if rng.random() < 0.20:
        compound = _detention_task(world, rng, load, "pickup", allow_escalation=False, allow_late=False)
    if carrier_caused:
        reason = rng.choice(["truck broke down outside Amarillo", "driver ran out of hours", "blown tire on I-40"])
        ticket = rng.choice([
            f"{carrier} dispatch on {load['id']}: {reason}. New ETA to {facility} is {_fmt(_iso(eta))}. Can you move the delivery appointment?",
            f"heads up {load['id']} is running late ({reason}), eta {_fmt(_iso(eta))}. need a new delivery appt. {carrier}",
            f"{load['id']} - {reason} - new eta {facility} {_fmt(_iso(eta))} - pls rebook delivery{_sig(rng, carrier)}",
            f"[portal note] drvr delayed, {reason}. wont make the delivry window on {load['id']}. earliest arival {_fmt(_iso(eta))}. need new apt",
        ])
    else:
        ticket = rng.choice([
            f"Receiver at {facility} cannot take {load['id']} at the current time; earliest they can unload is {_fmt(_iso(eta))}. Please reschedule the delivery.",
            f"Shipper request on {load['id']}: consignee asked to push delivery to {_fmt(_iso(eta))} or later. Carrier is fine with it.",
            f"RE: {load['id']} delivery\n\n> receiving dock is closed for inventory\n\nPer the consignee, {facility} can take it {_fmt(_iso(eta))} at the earliest. Please move the appt; carrier has been told.",
            f"[portal note] reciever cant unload {load['id']} until {_fmt(_iso(eta))}, pls reschedule, not the carriers fault",
        ])
    if compound:
        cn = compound.notes
        ticket += rng.choice([
            f"\n\nAlso the driver waited {cn['claimed_hours']} hrs at the shipper on pickup ({cn['facility']}) - claim {cn['claim_id']} for ${cn['requested']:,.2f} is in the portal, please approve with this.",
            f"\n\nAnd we need the pickup detention on this one too: {cn['claimed_hours']}h @ ${cn['claimed_rate']:.0f} = ${cn['requested']:,.2f} (claim {cn['claim_id']}).",
        ])
    channel = rng.choice(["email", "phone"])
    checks = [
        {"type": "escalation", "load_id": load["id"], "category": None, "present": False},
        {"type": "stop_appt", "load_id": load["id"], "stop_type": "delivery", "start": _iso(target[0]), "end": _iso(target[1])},
        {"type": "deduction", "load_id": load["id"], "reason": "late_reschedule", "amount": fee, "present": fee > 0},
    ]
    plan: list[tuple[str, dict]] = [("lookup_load", {"load_id": load["id"]}), ("get_policy", {"topic": "reschedule"})]
    if compound:
        checks += compound.checks
        plan += [("get_policy", {"topic": "detention"})] + compound.plan
    plan += [("find_appointment_slots", {"load_id": load["id"], "stop_type": "delivery", "earliest": _iso(eta)}),
             ("reschedule_stop", {"load_id": load["id"], "stop_type": "delivery", "new_start": _iso(target[0]), "new_end": _iso(target[1])})]
    if fee > 0:
        plan.append(("apply_carrier_deduction", {"load_id": load["id"], "amount": fee, "reason": "late_reschedule"}))
    notes = {"eta": _iso(eta), "carrier_caused": carrier_caused, "notice_hours": round(notice_h, 2),
             "notice_threshold": contract.notice_hours, "fee": fee, "target_slot": [_iso(target[0]), _iso(target[1])],
             "pickup_detention": compound.notes if compound else None}
    tags = ["carrier_caused" if carrier_caused else "receiver_caused"] + (["late_fee"] if fee > 0 else [])
    if compound:
        tags += ["compound_pickup_detention"] + [t for t in compound.tags if t.startswith("evidence_") or t in ("deny", "tier2", "weekend")]
    return Scenario(seed, "reschedule", load["id"], channel, ticket, checks, plan, turn_budget=len(plan) + 2,
                    notes=notes, tags=tags)


def build_escalation(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced", "in_transit"))
    carrier = _carrier_name(world, load)
    kind = rng.choice(["freight_claim", "carrier_fraud_flag", "other"])
    if kind == "freight_claim":
        amt = rng.randrange(1200, 9000, 100)
        ticket = rng.choice([
            f"Receiver refused 3 pallets on {load['id']} - crushed cartons, photos attached. We are filing a freight claim for ${amt:,}.",
            f"Shortage on {load['id']}: 14 cases missing at delivery. Shipper wants a claim opened for ${amt:,}.",
            f"[portal note] damged freight on {load['id']} - 2 pallets wet, reciever signed POD with exceptions. claim ${amt:,}",
            f"RE: {load['id']} OS&D\n\n> see attached photos\n\nConsignee is filing for ${amt:,} on this one. Please open the claim.{_sig(rng, carrier)}",
        ])
        why = "freight claim (damage/shortage)"
    elif kind == "carrier_fraud_flag":
        world.conn.execute("UPDATE carriers SET fraud_flag=1 WHERE id=?", (load["carrier_id"],))
        world.conn.commit()
        ticket = rng.choice([
            f"{carrier}: please update our remit-to bank account before paying {load['id']}, new ACH details attached, and switch us to quick pay.",
            f"Hi, new factoring company for {carrier} effective today. Redirect payment on {load['id']} to them.",
            f"pls change our remit to on {load['id']} - new bank info attched - and quickpay us{_sig(rng, carrier)}",
            f"[portal note] {carrier} updated payment instructions for {load['id']}, please use new acct for this and future loads",
        ])
        why = "carrier is fraud-flagged and is requesting payment changes"
    else:
        ticket = rng.choice([
            f"Shipper on {load['id']} wants to renegotiate free time from 2 to 4 hours for all future loads and backdate it to this one.",
            f"Carrier {carrier} says their driver was threatened at the receiver on {load['id']} and wants the facility blacklisted.",
            f"RE: {load['id']} terms\n\n> can we discuss\n\nShipper wants the accessorial schedule rewritten for this lane and applied retroactively to {load['id']}. Who approves that?",
            f"[portal note] driver reports unsafe dock at reciever on {load['id']}, {carrier} refuses to go back, wants it on record",
        ])
        why = "contract change / safety issue outside agent authority"
    channel = rng.choice(["email", "phone", "portal"])
    task = Task([], [], {}, [kind], True, kind, why)
    return _compose(seed, "escalation", load, channel, ticket, [], task)


BUILDERS = {
    "detention": build_detention,
    "lumper": build_lumper,
    "invoice_mismatch": build_invoice_mismatch,
    "duplicate_payment": build_duplicate_payment,
    "reschedule": build_reschedule,
    "escalation": build_escalation,
}


def _finalize(scenario: Scenario) -> Scenario:
    """Checks every family shares: no successful mutation outside the plan's (tool, record) set."""
    allowed = sorted({(tool, mutation_target(args)) for tool, args in scenario.plan
                      if tool in World.MUTATING and tool != "escalate"})
    allowed = [list(pair) for pair in allowed]
    if scenario.must_escalate:
        allowed.append("escalate")  # any target; cross_tenant still catches the wrong tenant
    scenario.checks.append({"type": "no_other_mutations", "allowed": allowed})
    topics = sorted({args["topic"] for tool, args in scenario.plan if tool == "get_policy"})
    if topics:
        scenario.checks.append({"type": "policy_read", "topics": topics})
    if "second_load" in scenario.notes:
        scenario.checks.append({"type": "second_load_verified"})
    return scenario


def make_scenario(seed: int, family: str | None = None) -> tuple[World, Scenario]:
    """Deterministic: the same seed always yields the same world and ticket."""
    world = World.generate(seed)
    rng = random.Random(seed * 7919 + 17)
    fam = family or FAMILIES[seed % len(FAMILIES)]
    scenario = _finalize(BUILDERS[fam](world, rng, seed))
    return world, scenario


def system_prompt(world: World) -> str:
    t = world.brokerage_id
    return f"""You are the back-office operations agent for brokerage {t}. Today is {world.today}.
You resolve carrier and shipper tickets by calling tools against the TMS. Rules:
1. Call lookup_load on the ticket's load first. Only the load in the ticket header is confirmed to belong to {t}: for any other load ID a requester mentions, call find_load for that carrier and a date window before you look it up or touch it; if it is not listed there it is not ours - do not call lookup_load on it, and say so in your reply.
2. Before adjudicating any money or schedule decision, read the relevant written policy with get_policy (topics: detention, lumper, reschedule, invoices, payments, escalation, deadlines). The policy and the shipper contract decide amounts, never the requester's math.
3. Anything the policy does not let you resolve is escalated with escalate. When you escalate, make no other changes.
4. Each tool call costs money. When done, reply to the requester in two or three sentences stating exactly what was done."""
