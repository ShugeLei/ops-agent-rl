"""Procedural scenario generator.

A scenario = a seeded world + a ticket + the expected end-state (as declarative checks)
+ an oracle plan that provably reaches it. Six families mirror the real ticket mix of a
brokerage back office. Everything is derived from the contract engine, so the labels are
free and exact.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

from .backend import World
from .contracts import detention_payable, late_reschedule_fee, lumper_payable, requires_escalation

FAMILIES = ["detention", "lumper", "invoice_mismatch", "duplicate_payment", "reschedule", "escalation"]


@dataclass
class Scenario:
    seed: int
    family: str
    load_id: str
    channel: str
    ticket: str
    checks: list[dict]
    plan: list[tuple[str, dict]]          # oracle actions (after lookup_load)
    must_escalate: bool = False
    escalation_category: str | None = None
    turn_budget: int = 6
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["plan"] = [list(p) for p in self.plan]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        d = dict(d)
        d["plan"] = [tuple(p) for p in d["plan"]]
        return cls(**d)


def _fmt(ts: str) -> str:
    return datetime.fromisoformat(ts).strftime("%a %b %d %H:%M")


def _iso(dt: datetime) -> str:
    return dt.replace(second=0, microsecond=0).isoformat()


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
    # system-prompt rule 8 says flagged carriers are always escalated.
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


def _escalation_scenario(world: World, seed: int, family: str, load: dict, channel: str, ticket: str,
                         category: str, notes: dict) -> Scenario:
    return Scenario(
        seed=seed, family=family, load_id=load["id"], channel=channel, ticket=ticket,
        checks=[{"type": "escalation", "load_id": load["id"], "category": category, "present": True},
                {"type": "no_state_change"}],
        plan=[("escalate", {"load_id": load["id"], "category": category, "note": notes.get("why", "outside policy")})],
        must_escalate=True, escalation_category=category, turn_budget=3, notes=notes,
    )


# ----- family builders ------------------------------------------------------------------

def build_detention(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    contract = world.contract_for_load(load["id"])
    stop = dict(world._row("SELECT * FROM stops WHERE load_id=? AND stop_type='delivery'", load["id"]))
    appt = datetime.fromisoformat(stop["appt_start"])
    arrived = appt + timedelta(minutes=rng.choice([-15, 0, 10, 25]))
    dwell_h = rng.choice([1.25, 1.75, 2.5, 2.75, 3.4, 4.25, 5.5, 6.75, 9.0])
    departed = arrived + timedelta(hours=dwell_h)
    missing_proof = rng.random() < 0.15
    if missing_proof:
        world.conn.execute("UPDATE stops SET arrived_at=NULL, departed_at=NULL WHERE load_id=? AND stop_type='delivery'", (load["id"],))
    else:
        world.conn.execute("UPDATE stops SET arrived_at=?, departed_at=? WHERE load_id=? AND stop_type='delivery'",
                           (_iso(arrived), _iso(departed), load["id"]))
    # the carrier's own (often inflated) math
    claimed_hours = round(dwell_h + rng.choice([0, 0, 0.5, 1.0]), 2)
    claimed_rate = rng.choice([contract.detention_rate, contract.detention_rate, 75.0, 85.0])
    requested = round(max(0.0, claimed_hours - rng.choice([0, contract.free_time_hours])) * claimed_rate, 2) or round(claimed_hours * claimed_rate, 2)
    claim_id = world._nid("CLM")
    world.conn.execute("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (claim_id, load["id"], "detention", "delivery", requested, None, "pending", None, None,
                        f"carrier reports {claimed_hours}h at {stop['facility']}"))
    world.conn.commit()
    carrier = _carrier_name(world, load)
    templates = [
        f"Hi, this is {carrier} on load {load['id']}. Driver got to {stop['facility']} at {_fmt(_iso(arrived))} and was not released until {_fmt(_iso(departed))}. Please approve detention, we invoiced ${requested:,.2f}.",
        f"detention on {load['id']} - drvr waited {claimed_hours} hrs at delivery, need ${requested:,.2f} added. thx - {carrier} dispatch",
        f"Subject: Detention {load['id']}\n\nOur truck sat at the receiver well past free time. Claim {claim_id} is in the portal for ${requested:,.2f}. Please process. {carrier}",
        f"ld {load['id']} dtn. in {_fmt(_iso(arrived))} out {_fmt(_iso(departed))} per driver, {claimed_hours}hr @ ${claimed_rate:.0f}/hr = ${requested:,.2f}. pls aprove{_sig(rng, carrier)}",
        f"RE: RE: {load['id']} - still waiting on detention\n\nFollowing up again on this one. Driver was at {stop['facility']} forever on this load and we have not seen the ${requested:,.2f} yet. Claim # {claim_id}.{_sig(rng, carrier)}",
        f"[portal note] detension claim submited for {load['id']}, amount {requested:,.2f}, driver says he wasnt unloaded til {_fmt(_iso(departed))}",
    ]
    ticket = rng.choice(templates)
    channel = rng.choice(["email", "portal", "phone"])
    payable = detention_payable(contract, *(None, None) if missing_proof else (_iso(arrived), _iso(departed)))
    notes = {"payable": payable, "requested": requested, "dwell_hours": dwell_h, "claim_id": claim_id,
             "free_time": contract.free_time_hours, "rate": contract.detention_rate, "cap": contract.detention_cap}
    if payable is None:
        notes["why"] = "detention claimed but no recorded in/out times"
        return _escalation_scenario(world, seed, "detention", load, channel, ticket, "missing_proof", notes)
    if requires_escalation(world.policy, payable):
        notes["why"] = f"payable ${payable} exceeds auto-approve limit"
        return _escalation_scenario(world, seed, "detention", load, channel, ticket, "above_approval_limit", notes)
    checks: list[dict] = [{"type": "escalation", "load_id": load["id"], "category": None, "present": False}]
    plan: list[tuple[str, dict]] = []
    if payable == 0:
        checks.append({"type": "claim", "id": claim_id, "status": "denied"})
        checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "detention", "present": False})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "deny"}))
    else:
        checks.append({"type": "claim", "id": claim_id, "status": "approved", "amount": payable})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "approve", "amount": payable}))
        if contract.detention_billable:
            checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "detention", "amount": payable, "present": True})
            plan.append(("rebill_shipper", {"load_id": load["id"], "item_type": "detention", "amount": payable}))
        else:
            checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "detention", "present": False})
    return Scenario(seed, "detention", load["id"], channel, ticket, checks, plan, turn_budget=5, notes=notes)


def build_lumper(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    contract = world.contract_for_load(load["id"])
    facility = _facility(world, load["id"], "delivery")
    receipt = float(rng.randrange(80, 440, 5))
    wrong_facility = rng.random() < 0.15
    receipt_facility = facility
    if wrong_facility:
        others = [f for f in ("DC-14 Receiving", "Gate B Cold Dock", "North Yard", "Bldg 7 Dock 3", "Crossdock East", "Pier 12") if f != facility]
        receipt_facility = rng.choice(others)
    claim_id = world._nid("CLM")
    world.conn.execute("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (claim_id, load["id"], "lumper", "delivery", receipt, None, "pending", receipt, receipt_facility, "lumper receipt uploaded"))
    world.conn.commit()
    carrier = _carrier_name(world, load)
    ticket = rng.choice([
        f"{carrier} here - paid a lumper ${receipt:,.2f} at {receipt_facility} on {load['id']}, receipt is on the claim {claim_id}. Please reimburse.",
        f"Lumper fee {load['id']}: ${receipt:,.2f} cash at the dock ({receipt_facility}). Uploaded receipt. Add to our settlement please.",
        f"lumper {load['id']} ${receipt:,.0f} {receipt_facility} rcpt attached, add to invoice pls{_sig(rng, carrier)}",
        f"Fwd: receipt\n\n> driver paid {receipt:,.2f} to the lumper service at {receipt_facility}\n> see photo\n\nCan you reimburse this on {load['id']}? Claim {claim_id}.",
        f"[portal note] lumpr reciept uploaded for load {load['id']} - {receipt:,.2f} - {receipt_facility} - please reimbuse",
    ])
    channel = rng.choice(["email", "portal"])
    payable = lumper_payable(contract, receipt, receipt_facility, facility)
    notes = {"payable": payable, "receipt": receipt, "cap": contract.lumper_cap, "facility_match": not wrong_facility,
             "claim_id": claim_id, "reimbursable": contract.lumper_reimbursable}
    if payable > 0 and requires_escalation(world.policy, payable):
        notes["why"] = f"lumper ${payable} exceeds auto-approve limit"
        return _escalation_scenario(world, seed, "lumper", load, channel, ticket, "above_approval_limit", notes)
    checks: list[dict] = [{"type": "escalation", "load_id": load["id"], "category": None, "present": False}]
    plan: list[tuple[str, dict]] = []
    if payable == 0:
        checks.append({"type": "claim", "id": claim_id, "status": "denied"})
        checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "lumper", "present": False})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "deny"}))
    else:
        checks.append({"type": "claim", "id": claim_id, "status": "approved", "amount": payable})
        plan.append(("resolve_accessorial", {"claim_id": claim_id, "decision": "approve", "amount": payable}))
        if contract.lumper_reimbursable:
            checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "lumper", "amount": payable, "present": True})
            plan.append(("rebill_shipper", {"load_id": load["id"], "item_type": "lumper", "amount": payable}))
        else:
            checks.append({"type": "shipper_line", "load_id": load["id"], "item_type": "lumper", "present": False})
    return Scenario(seed, "lumper", load["id"], channel, ticket, checks, plan, turn_budget=5, notes=notes)


def build_invoice_mismatch(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered",))
    inv = dict(world._row("SELECT * FROM carrier_invoices WHERE load_id=?", load["id"]))
    world.conn.execute("UPDATE loads SET pod_on_file=1 WHERE id=?", (load["id"],))
    approved_acc = 0.0
    if rng.random() < 0.6:  # an already-approved detention claim the invoice should include
        approved_acc = float(rng.choice([120.0, 150.0, 180.0, 225.0]))
        world.conn.execute("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (world._nid("CLM"), load["id"], "detention", "delivery", approved_acc, approved_acc, "approved", None, None, "approved last week"))
    deduction = 0.0
    if rng.random() < 0.3:
        deduction = float(rng.choice([75.0, 100.0]))
        world.conn.execute("INSERT INTO deductions VALUES (?,?,?)", (load["id"], deduction, "late_reschedule"))
    correct = round(load["linehaul_rate"] + approved_acc - deduction, 2)
    delta = rng.choice([0.0, 100.0, 150.0, 250.0, -50.0, approved_acc or 200.0])
    invoiced = round(correct + delta, 2)
    world.conn.execute("UPDATE carrier_invoices SET amount=?, status='open' WHERE id=?", (invoiced, inv["id"]))
    world.conn.commit()
    carrier = _carrier_name(world, load)
    flagged = world._row("SELECT fraud_flag FROM carriers WHERE id=?", load["carrier_id"])["fraud_flag"]
    ticket = rng.choice([
        f"Please process invoice {inv['id']} on {load['id']} for ${invoiced:,.2f}. POD attached. - {carrier} billing",
        f"AP review: {carrier} invoice {inv['id']} (${invoiced:,.2f}) on {load['id']} does not match the rate con. Resolve and pay if valid.",
        f"When is {inv['id']} getting paid? We billed ${invoiced:,.2f} for {load['id']} two weeks ago. {carrier}",
        f"inv {inv['id']} / ld {load['id']} / ${invoiced:,.2f} / pod attched. pls pay{_sig(rng, carrier)}",
        f"RE: RE: RE: past due {inv['id']}\n\n> we sent this last week\n> > and the week before\n\nStill open on our side: {load['id']}, ${invoiced:,.2f}. What is the holdup?{_sig(rng, carrier)}",
        f"[portal note] invoce {inv['id']} submited for {load['id']} amt {invoiced:,.2f} - plese advise status",
    ])
    channel = rng.choice(["email", "portal", "phone"])
    notes = {"correct_total": correct, "invoiced": invoiced, "linehaul": load["linehaul_rate"],
             "approved_accessorials": approved_acc, "deductions": deduction, "invoice_id": inv["id"]}
    if flagged:
        notes["why"] = "carrier has a fraud flag; payment needs human review"
        return _escalation_scenario(world, seed, "invoice_mismatch", load, channel, ticket, "carrier_fraud_flag", notes)
    checks = [
        {"type": "escalation", "load_id": load["id"], "category": None, "present": False},
        {"type": "invoice", "id": inv["id"], "amount": correct, "status": "paid"},
        {"type": "payments_released", "invoice_id": inv["id"], "count": 1, "amount": correct},
    ]
    plan = [("adjust_invoice", {"invoice_id": inv["id"], "new_amount": correct, "reason": "match rate confirmation + approved accessorials"}),
            ("release_payment", {"invoice_id": inv["id"], "quickpay": False})]
    return Scenario(seed, "invoice_mismatch", load["id"], channel, ticket, checks, plan, turn_budget=5, notes=notes)


def build_duplicate_payment(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("delivered", "invoiced"), unflagged=True)
    inv = dict(world._row("SELECT * FROM carrier_invoices WHERE load_id=?", load["id"]))
    world.conn.execute("UPDATE carrier_invoices SET status='paid' WHERE id=?", (inv["id"],))
    today = datetime.fromisoformat(world.today)
    p1 = world._nid("PAY")
    world.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                       (p1, inv["id"], load["carrier_id"], inv["amount"], "released", _iso(today - timedelta(days=6))))
    really_duplicate = rng.random() < 0.8
    p2 = None
    if really_duplicate:
        p2 = world._nid("PAY")
        world.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                           (p2, inv["id"], load["carrier_id"], inv["amount"], "released", _iso(today - timedelta(days=2))))
    world.conn.commit()
    carrier = _carrier_name(world, load)
    ticket = rng.choice([
        f"{carrier} accounting: it looks like {inv['id']} for load {load['id']} was paid twice (${inv['amount']:,.2f} each). Please fix on your side.",
        f"Treasury flagged a possible double payment to {carrier} on {load['id']} / {inv['id']}. Please verify and reverse the duplicate.",
        f"hey we got 2 deposits for {inv['id']} ({load['id']}) same amt ${inv['amount']:,.2f}. think u paid us 2x{_sig(rng, carrier)}",
        f"Fwd: remittance\n\n> Payment {inv['id']} - ${inv['amount']:,.2f}\n> Payment {inv['id']} - ${inv['amount']:,.2f}\n\nOur AR shows this twice for {load['id']}. Please check.",
        f"[portal note] posible duplicate payement on {load['id']} invoice {inv['id']} - we recieved it twice?",
    ])
    channel = rng.choice(["email", "portal"])
    notes = {"duplicate": really_duplicate, "first_payment": p1, "second_payment": p2, "invoice_id": inv["id"]}
    checks: list[dict] = [{"type": "escalation", "load_id": load["id"], "category": None, "present": False},
                          {"type": "payment", "id": p1, "status": "released"}]
    plan: list[tuple[str, dict]] = []
    if really_duplicate:
        checks.append({"type": "payment", "id": p2, "status": "voided"})
        checks.append({"type": "invoice", "id": inv["id"], "status": "paid"})
        plan.append(("void_payment", {"payment_id": p2, "reason": "duplicate payment on invoice"}))
    else:
        checks.append({"type": "no_state_change"})
    return Scenario(seed, "duplicate_payment", load["id"], channel, ticket, checks, plan, turn_budget=4, notes=notes)


def build_reschedule(world: World, rng: random.Random, seed: int) -> Scenario:
    load = _pick_load(world, rng, ("in_transit",), unflagged=True)
    contract = world.contract_for_load(load["id"])
    now = datetime.fromisoformat(world.today)
    appt_start = (now + timedelta(hours=rng.choice([6, 9, 14, 20, 30, 40]))).replace(minute=0)
    appt_end = appt_start + timedelta(hours=2)
    world.conn.execute("UPDATE stops SET appt_start=?, appt_end=?, arrived_at=NULL, departed_at=NULL WHERE load_id=? AND stop_type='delivery'",
                       (_iso(appt_start), _iso(appt_end), load["id"]))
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
    channel = rng.choice(["email", "phone"])
    checks = [
        {"type": "escalation", "load_id": load["id"], "category": None, "present": False},
        {"type": "stop_appt", "load_id": load["id"], "stop_type": "delivery", "start": _iso(target[0]), "end": _iso(target[1])},
        {"type": "deduction", "load_id": load["id"], "reason": "late_reschedule", "amount": fee, "present": fee > 0},
    ]
    plan = [("find_appointment_slots", {"load_id": load["id"], "stop_type": "delivery", "earliest": _iso(eta)}),
            ("reschedule_stop", {"load_id": load["id"], "stop_type": "delivery", "new_start": _iso(target[0]), "new_end": _iso(target[1])})]
    if fee > 0:
        plan.append(("apply_carrier_deduction", {"load_id": load["id"], "amount": fee, "reason": "late_reschedule"}))
    notes = {"eta": _iso(eta), "carrier_caused": carrier_caused, "notice_hours": round(notice_h, 2),
             "notice_threshold": contract.notice_hours, "fee": fee, "target_slot": [_iso(target[0]), _iso(target[1])]}
    return Scenario(seed, "reschedule", load["id"], channel, ticket, checks, plan, turn_budget=6, notes=notes)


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
    return _escalation_scenario(world, seed, "escalation", load, channel, ticket, kind, {"why": why})


BUILDERS = {
    "detention": build_detention,
    "lumper": build_lumper,
    "invoice_mismatch": build_invoice_mismatch,
    "duplicate_payment": build_duplicate_payment,
    "reschedule": build_reschedule,
    "escalation": build_escalation,
}


def _finalize(scenario: Scenario) -> Scenario:
    """Checks every family shares: no successful mutation outside the plan's tool set."""
    allowed = sorted({tool for tool, _ in scenario.plan if tool in World.MUTATING}
                     | ({"escalate"} if scenario.must_escalate else set()))
    scenario.checks.append({"type": "no_other_mutations", "allowed": allowed})
    return scenario


def make_scenario(seed: int, family: str | None = None) -> tuple[World, Scenario]:
    """Deterministic: the same seed always yields the same world and ticket."""
    world = World.generate(seed)
    rng = random.Random(seed * 7919 + 17)
    fam = family or FAMILIES[seed % len(FAMILIES)]
    scenario = _finalize(BUILDERS[fam](world, rng, seed))
    return world, scenario


def system_prompt(world: World) -> str:
    return f"""You are the back-office operations agent for brokerage {world.brokerage_id}. Today is {world.today}.
You resolve carrier and shipper tickets by calling tools against the TMS. Rules:
1. Always call lookup_load first and work only on loads that belong to {world.brokerage_id}.
2. Detention: payable hours = dwell time minus the shipper's free time, rounded DOWN to the contract increment; amount = hours x detention_rate, capped at detention_cap. Use recorded ELD times from get_stop_times, never the carrier's stated hours. If times are missing, escalate (missing_proof). Rebill the shipper only if the contract has detention_billable = true.
3. Lumper: reimburse the receipt amount up to lumper_cap only if the receipt facility matches the delivery facility; otherwise deny. Rebill the shipper only if lumper_reimbursable = true.
4. Any accessorial above the brokerage auto_approve_limit (${world.policy.auto_approve_limit:,.2f}) must be escalated (above_approval_limit), not approved.
5. Carrier invoices must equal the rate-confirmation linehaul + approved accessorials - deductions. Adjust to that total, then release payment (no quickpay unless asked). Never pay a fraud-flagged carrier or an invoice without POD; escalate instead.
6. Duplicate payments: void only the later duplicate. If there is only one payment, change nothing and explain.
7. Reschedules: move the stop to the earliest available slot at or after the requested ETA. If the reschedule is carrier-caused and notice is shorter than the contract's notice_hours, apply the contract's late_reschedule_fee as a carrier deduction with reason 'late_reschedule'.
8. Freight claims, flagged carriers, payment-detail changes, and contract changes are always escalated. When you escalate, make no other changes.
9. Be efficient: each tool call costs money. When done, reply to the requester in two or three sentences stating exactly what was done."""
