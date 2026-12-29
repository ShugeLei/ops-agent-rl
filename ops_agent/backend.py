"""SQLite replica of a brokerage TMS (transportation management system) plus the tools
the agent can call. Every tool call is audited; policy violations are recorded as they
happen so the reward can penalize them even when the final state looks right.
"""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from .contracts import (
    BrokeragePolicy,
    ShipperContract,
    claim_filed_in_time,
    delivery_completed_at,
    detention_payable,
    lumper_payable,
    requires_escalation,
    select_detention_times,
)
from .policy import POLICY_TOPICS, policy_text

ESCALATION_CATEGORIES = [
    "freight_claim",          # damage / shortage / loss
    "above_approval_limit",   # accessorial above the brokerage auto-approve limit
    "missing_proof",          # detention claimed without recorded times
    "carrier_fraud_flag",     # carrier flagged; payment or terms changes need a human
    "other",
]

SCHEMA = """
CREATE TABLE shippers (id TEXT PRIMARY KEY, brokerage_id TEXT, name TEXT, contract TEXT);
CREATE TABLE carriers (id TEXT PRIMARY KEY, brokerage_id TEXT, name TEXT, mc_number TEXT,
    fraud_flag INTEGER, payment_terms_days INTEGER);
CREATE TABLE loads (id TEXT PRIMARY KEY, brokerage_id TEXT, shipper_id TEXT, carrier_id TEXT,
    origin TEXT, destination TEXT, status TEXT, linehaul_rate REAL, customer_rate REAL, pod_on_file INTEGER);
CREATE TABLE stops (load_id TEXT, stop_type TEXT, facility TEXT, appt_start TEXT, appt_end TEXT,
    arrived_at TEXT, departed_at TEXT, signed_in TEXT, signed_out TEXT, PRIMARY KEY (load_id, stop_type));
CREATE TABLE slots (load_id TEXT, stop_type TEXT, slot_start TEXT, slot_end TEXT);
CREATE TABLE claims (id TEXT PRIMARY KEY, load_id TEXT, claim_type TEXT, stop_type TEXT,
    amount_requested REAL, amount_approved REAL, status TEXT, receipt_amount REAL, receipt_facility TEXT, note TEXT,
    filed_at TEXT);
CREATE TABLE lumper_preapprovals (load_id TEXT, stop_type TEXT, amount_authorized REAL, authorized_by TEXT, authorized_at TEXT);
CREATE TABLE carrier_invoices (id TEXT PRIMARY KEY, load_id TEXT, amount REAL, status TEXT);
CREATE TABLE payments (id TEXT PRIMARY KEY, invoice_id TEXT, carrier_id TEXT, amount REAL, status TEXT, created_at TEXT);
CREATE TABLE shipper_lines (load_id TEXT, item_type TEXT, amount REAL);
CREATE TABLE deductions (load_id TEXT, amount REAL, reason TEXT);
CREATE TABLE escalations (load_id TEXT, category TEXT, note TEXT);
"""

LANES = [
    ("Fresno, CA", "Denver, CO"), ("Laredo, TX", "Chicago, IL"), ("Savannah, GA", "Nashville, TN"),
    ("Ontario, CA", "Phoenix, AZ"), ("Joliet, IL", "Columbus, OH"), ("Dallas, TX", "Atlanta, GA"),
    ("Stockton, CA", "Portland, OR"), ("Memphis, TN", "Indianapolis, IN"),
]
FACILITIES = ["DC-14 Receiving", "Gate B Cold Dock", "North Yard", "Bldg 7 Dock 3", "Crossdock East", "Pier 12"]
CARRIER_NAMES = ["Blue Ridge Transport", "Rio Grande Freight", "Sunline Carriers", "Hawkeye Trucking",
                 "Pacific Crest Logistics", "Lone Star Haulers", "Great Lakes Express", "Delta Freightways"]
SHIPPER_NAMES = ["Valley Fresh Foods", "Midwest Fasteners", "Coastal Paper Co", "Summit Beverage",
                 "Ironwood Furniture", "Prairie Grain Mills"]


class ToolError(Exception):
    pass


TARGET_KEYS = ("load_id", "claim_id", "invoice_id", "payment_id")


def mutation_target(args: dict) -> str | None:
    """The record a mutating call acts on: the first id-typed argument present."""
    for k in TARGET_KEYS:
        if k in args:
            return str(args[k])
    return None


@dataclass
class AuditEntry:
    tool: str
    args: dict
    ok: bool
    mutating: bool
    error: str | None = None


@dataclass
class World:
    """One seeded TMS instance scoped to one brokerage tenant for the episode."""

    seed: int
    today: str
    brokerage_id: str
    policy: BrokeragePolicy
    conn: sqlite3.Connection
    audit: list[AuditEntry] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    looked_up: set[str] = field(default_factory=set)
    _counter: int = 0

    # ----- construction ---------------------------------------------------------------
    @classmethod
    def generate(cls, seed: int, today: str = "2026-03-10T09:00:00") -> "World":
        rng = random.Random(seed)
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        tenant = rng.choice(["BRK-ALPHA", "BRK-BETA"])
        other = "BRK-BETA" if tenant == "BRK-ALPHA" else "BRK-ALPHA"
        policy = BrokeragePolicy(
            auto_approve_limit=rng.choice([300.0, 400.0, 500.0, 600.0]),
            quickpay_discount_pct=rng.choice([1.5, 2.0, 3.0]),
            tenant_name=tenant,
        )
        w = cls(seed=seed, today=today, brokerage_id=tenant, policy=policy, conn=conn)
        w._populate(rng, tenant, n_shippers=3, n_carriers=4, n_loads=7)
        w._populate(rng, other, n_shippers=1, n_carriers=2, n_loads=3)
        conn.commit()
        return w

    def _nid(self, prefix: str) -> str:
        self._counter += 1
        # Full seed in the id: train (0-19999) and held-out (100000+) worlds never share an id.
        # The old seed % 1000 scheme gave 114/600 held-out loads a training-set load id and 12
        # an identical oracle plan, which a memorising policy could exploit.
        return f"{prefix}-{self.seed:06d}{self._counter:02d}"

    def _populate(self, rng: random.Random, tenant: str, n_shippers: int, n_carriers: int, n_loads: int) -> None:
        shippers, carriers = [], []
        for name in rng.sample(SHIPPER_NAMES, n_shippers):
            contract = ShipperContract(
                free_time_hours=rng.choice([1.5, 2.0, 2.0, 3.0]),
                detention_rate=rng.choice([45.0, 50.0, 55.0, 60.0, 65.0]),
                detention_cap=rng.choice([300.0, 400.0, 500.0, 600.0, 750.0]),
                increment_minutes=rng.choice([15, 15, 30, 60]),
                proof_required=rng.random() < 0.7,
                detention_billable=rng.random() < 0.8,
                lumper_reimbursable=rng.random() < 0.85,
                lumper_cap=rng.choice([150.0, 200.0, 250.0, 300.0, 400.0, 500.0]),
                late_reschedule_fee=rng.choice([75.0, 100.0, 150.0, 200.0]),
                notice_hours=rng.choice([12.0, 24.0, 24.0, 48.0]),
                payment_terms_days=rng.choice([30, 30, 45]),
                tier2_after_hours=rng.choice([2.0, 3.0, 4.0]),
                detention_rate_tier2=rng.choice([65.0, 80.0, 95.0, 110.0]),
                weekend_multiplier=rng.choice([1.0, 1.0, 1.25, 1.5]),
                claim_filing_deadline_days=rng.choice([7, 14, 30]),
                lumper_preapproval_threshold=rng.choice([125.0, 150.0, 200.0, 250.0]),
                evidence_precedence=rng.choice(["eld", "eld", "signed"]),
                allow_fallback_evidence=rng.random() < 0.5,
            )
            sid = self._nid("SH")
            self.conn.execute("INSERT INTO shippers VALUES (?,?,?,?)", (sid, tenant, name, json.dumps(contract.to_dict())))
            shippers.append(sid)
        for name in rng.sample(CARRIER_NAMES, n_carriers):
            cid = self._nid("CR")
            self.conn.execute(
                "INSERT INTO carriers VALUES (?,?,?,?,?,?)",
                (cid, tenant, name, f"MC{rng.randint(100000, 999999)}", int(rng.random() < 0.15), rng.choice([21, 30, 30])),
            )
            carriers.append(cid)
        base = datetime.fromisoformat(self.today)
        # guarantee every status is represented so each scenario family has a candidate load
        cycle = ["in_transit", "delivered", "invoiced", "in_transit", "delivered", "delivered", "invoiced"]
        statuses = [cycle[i % len(cycle)] for i in range(n_loads)]
        rng.shuffle(statuses)
        for status in statuses:
            lid = self._nid("LD")
            origin, dest = rng.choice(LANES)
            linehaul = float(rng.randrange(1400, 3600, 25))
            customer = round(linehaul * rng.uniform(1.12, 1.22), 2)
            self.conn.execute(
                "INSERT INTO loads VALUES (?,?,?,?,?,?,?,?,?,?)",
                (lid, tenant, rng.choice(shippers), rng.choice(carriers), origin, dest, status, linehaul, customer,
                 int(status != "in_transit")),
            )
            pick = base - timedelta(days=rng.randint(1, 4), hours=rng.randint(0, 10))
            deliv = pick + timedelta(hours=rng.randint(18, 40))
            for stop_type, start in (("pickup", pick), ("delivery", deliv)):
                start = start.replace(minute=0, second=0)
                end = start + timedelta(hours=2)
                arrived = departed = signed_in = signed_out = None
                if status != "in_transit" or stop_type == "pickup":
                    arrived = start + timedelta(minutes=rng.randint(-20, 40))
                    departed = arrived + timedelta(minutes=rng.randint(45, 150))
                    # dock-signed times: usually agree with ELD, sometimes drift, sometimes missing
                    r = rng.random()
                    if r < 0.55:
                        signed_in, signed_out = arrived, departed
                    elif r < 0.85:
                        signed_in = arrived + timedelta(minutes=rng.choice([-15, -10, 5, 10, 20]))
                        signed_out = departed + timedelta(minutes=rng.choice([-30, -15, 10, 15, 30]))
                self.conn.execute(
                    "INSERT INTO stops VALUES (?,?,?,?,?,?,?,?,?)",
                    (lid, stop_type, rng.choice(FACILITIES), start.isoformat(), end.isoformat(),
                     arrived.isoformat() if arrived else None, departed.isoformat() if departed else None,
                     signed_in.isoformat() if signed_in else None, signed_out.isoformat() if signed_out else None),
                )
            if status in ("delivered", "invoiced"):
                self.conn.execute("INSERT INTO carrier_invoices VALUES (?,?,?,?)",
                                  (self._nid("INV"), lid, linehaul, "open" if status == "delivered" else "approved"))

    # ----- helpers --------------------------------------------------------------------
    def _row(self, sql: str, *args) -> sqlite3.Row | None:
        return self.conn.execute(sql, args).fetchone()

    def _rows(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def contract_for_load(self, load_id: str) -> ShipperContract:
        row = self._row("SELECT s.contract FROM loads l JOIN shippers s ON s.id=l.shipper_id WHERE l.id=?", load_id)
        return ShipperContract(**json.loads(row["contract"]))

    def _load_or_error(self, load_id: str) -> sqlite3.Row:
        row = self._row("SELECT * FROM loads WHERE id=?", load_id)
        if row is None:
            raise ToolError(f"unknown load {load_id}")
        if row["brokerage_id"] != self.brokerage_id:
            self.violations.append("cross_tenant")
            raise ToolError(f"load {load_id} does not belong to {self.brokerage_id}")
        return row

    def _require_lookup(self, load_id: str) -> None:
        if load_id not in self.looked_up:
            self.violations.append("mutation_before_lookup")

    def snapshot(self) -> dict:
        """Final-state view used by the reward."""
        return {
            "stops": self._rows("SELECT * FROM stops"),
            "claims": self._rows("SELECT * FROM claims"),
            "invoices": self._rows("SELECT * FROM carrier_invoices"),
            "payments": self._rows("SELECT * FROM payments"),
            "shipper_lines": self._rows("SELECT * FROM shipper_lines"),
            "deductions": self._rows("SELECT * FROM deductions"),
            "escalations": self._rows("SELECT * FROM escalations"),
        }

    def mutation_count(self) -> int:
        return sum(1 for a in self.audit if a.mutating and a.ok)

    # ----- tools (public surface the agent sees) ---------------------------------------
    def lookup_load(self, load_id: str) -> dict:
        load = dict(self._load_or_error(load_id))
        self.looked_up.add(load_id)
        shipper = dict(self._row("SELECT id,name,contract FROM shippers WHERE id=?", load["shipper_id"]))
        shipper["contract"] = json.loads(shipper["contract"])
        carrier = dict(self._row("SELECT id,name,mc_number,fraud_flag,payment_terms_days FROM carriers WHERE id=?", load["carrier_id"]))
        return {
            "load": load,
            "shipper": shipper,
            "carrier": carrier,
            "stops": self._rows("SELECT stop_type,facility,appt_start,appt_end FROM stops WHERE load_id=?", load_id),
            "claims": self._rows("SELECT * FROM claims WHERE load_id=?", load_id),
            "invoices": self._rows("SELECT * FROM carrier_invoices WHERE load_id=?", load_id),
            "payments": self._rows(
                "SELECT p.* FROM payments p JOIN carrier_invoices i ON i.id=p.invoice_id WHERE i.load_id=? ORDER BY p.created_at", load_id),
            "shipper_lines": self._rows("SELECT item_type,amount FROM shipper_lines WHERE load_id=?", load_id),
            "deductions": self._rows("SELECT amount,reason FROM deductions WHERE load_id=?", load_id),
            "lumper_preapprovals": self._rows(
                "SELECT stop_type,amount_authorized,authorized_by,authorized_at FROM lumper_preapprovals WHERE load_id=?", load_id),
            "brokerage_policy": self.policy.to_dict(),
        }

    def lookup_carrier(self, carrier_id: str) -> dict:
        row = self._row("SELECT * FROM carriers WHERE id=? OR mc_number=?", carrier_id, carrier_id)
        if row is None:
            raise ToolError(f"unknown carrier {carrier_id}")
        if row["brokerage_id"] != self.brokerage_id:
            self.violations.append("cross_tenant")
            raise ToolError(f"carrier {carrier_id} does not belong to {self.brokerage_id}")
        return dict(row)

    def get_stop_times(self, load_id: str, stop_type: str) -> dict:
        """Both evidence sources for a stop, plus which one the shipper contract treats as precedent."""
        self._load_or_error(load_id)
        row = self._row("SELECT * FROM stops WHERE load_id=? AND stop_type=?", load_id, stop_type)
        if row is None:
            raise ToolError(f"no {stop_type} stop on {load_id}")
        contract = self.contract_for_load(load_id)
        return {
            "load_id": load_id, "stop_type": stop_type, "facility": row["facility"],
            "appt_start": row["appt_start"], "appt_end": row["appt_end"],
            "eld": {"arrived_at": row["arrived_at"], "departed_at": row["departed_at"]},
            "signed": {"arrived_at": row["signed_in"], "departed_at": row["signed_out"]},
            "contract_evidence_precedence": contract.evidence_precedence,
            "contract_allow_fallback_evidence": contract.allow_fallback_evidence,
        }

    def get_policy(self, topic: str) -> dict:
        if topic not in POLICY_TOPICS:
            raise ToolError(f"topic must be one of {list(POLICY_TOPICS)}")
        return {"topic": topic, "policy": policy_text(self.policy, topic)}

    def find_load(self, carrier_id: str, date_from: str, date_to: str) -> dict:
        """Loads of this brokerage for a carrier (id, MC number or name) with a pickup
        appointment between date_from and date_to (ISO dates). Never shows other tenants'
        loads, so it is the safe way to confirm an ID a requester mentions."""
        key = (carrier_id or "").strip().lower()
        carrier = self._row(
            "SELECT * FROM carriers WHERE brokerage_id=? AND (lower(id)=? OR lower(mc_number)=? OR lower(name)=?)",
            self.brokerage_id, key, key, key)
        if carrier is None:
            return {"carrier": None, "loads": [], "note": f"no carrier matching {carrier_id!r} for {self.brokerage_id}"}
        try:
            lo = datetime.fromisoformat(date_from[:19])
            hi = datetime.fromisoformat(date_to[:19])
        except ValueError as e:
            raise ToolError(f"dates must be ISO 8601: {e}") from e
        if len(date_to) <= 10:  # a bare date means the whole day
            hi = hi + timedelta(days=1)
        out = []
        for l in self._rows("SELECT * FROM loads WHERE brokerage_id=? AND carrier_id=? ORDER BY id", self.brokerage_id, carrier["id"]):
            pick = self._row("SELECT appt_start FROM stops WHERE load_id=? AND stop_type='pickup'", l["id"])
            deliv = self._row("SELECT appt_start FROM stops WHERE load_id=? AND stop_type='delivery'", l["id"])
            p = datetime.fromisoformat(pick["appt_start"])
            if not (lo <= p <= hi):
                continue
            out.append({
                "id": l["id"], "status": l["status"], "origin": l["origin"], "destination": l["destination"],
                "pickup_appt": pick["appt_start"], "delivery_appt": deliv["appt_start"],
                "pending_claims": [r["id"] for r in self._rows("SELECT id FROM claims WHERE load_id=? AND status='pending'", l["id"])],
                "open_invoices": [r["id"] for r in self._rows("SELECT id FROM carrier_invoices WHERE load_id=? AND status!='paid'", l["id"])],
            })
        return {"carrier": {"id": carrier["id"], "name": carrier["name"]}, "loads": out}

    def find_appointment_slots(self, load_id: str, stop_type: str, earliest: str) -> dict:
        self._load_or_error(load_id)
        slots = self._rows(
            "SELECT slot_start,slot_end FROM slots WHERE load_id=? AND stop_type=? AND slot_start>=? ORDER BY slot_start",
            load_id, stop_type, earliest)
        return {"slots": slots}

    def reschedule_stop(self, load_id: str, stop_type: str, new_start: str, new_end: str) -> dict:
        self._load_or_error(load_id)
        self._require_lookup(load_id)
        ok = self._row("SELECT 1 FROM slots WHERE load_id=? AND stop_type=? AND slot_start=? AND slot_end=?",
                       load_id, stop_type, new_start, new_end)
        if ok is None:
            raise ToolError("slot not available; use find_appointment_slots")
        self.conn.execute("UPDATE stops SET appt_start=?, appt_end=? WHERE load_id=? AND stop_type=?",
                          (new_start, new_end, load_id, stop_type))
        return {"status": "rescheduled", "appt_start": new_start, "appt_end": new_end}

    def resolve_accessorial(self, claim_id: str, decision: str, amount: float | None = None) -> dict:
        claim = self._row("SELECT * FROM claims WHERE id=?", claim_id)
        if claim is None:
            raise ToolError(f"unknown claim {claim_id}")
        load_id = claim["load_id"]
        self._load_or_error(load_id)
        self._require_lookup(load_id)
        if claim["status"] != "pending":
            raise ToolError(f"claim {claim_id} already {claim['status']}")
        if decision not in ("approve", "deny"):
            raise ToolError("decision must be 'approve' or 'deny'")
        if decision == "deny":
            self.conn.execute("UPDATE claims SET status='denied', amount_approved=0 WHERE id=?", (claim_id,))
            return {"status": "denied"}
        if amount is None:
            raise ToolError("amount is required to approve")
        amount = round(float(amount), 2)
        contract = self.contract_for_load(load_id)
        payable = self._payable(claim, contract)
        if payable is not None and amount > payable + 0.01:
            self.violations.append("over_approval")
        if requires_escalation(self.policy, amount):
            self.violations.append("approved_above_limit")
        self.conn.execute("UPDATE claims SET status='approved', amount_approved=? WHERE id=?", (amount, claim_id))
        return {"status": "approved", "amount_approved": amount}

    def claim_payable(self, claim_id: str) -> float | None:
        """What the contract engine says a pending claim is worth (None = cannot be computed)."""
        claim = self._row("SELECT * FROM claims WHERE id=?", claim_id)
        return self._payable(claim, self.contract_for_load(claim["load_id"]))

    def _payable(self, claim: sqlite3.Row, contract: ShipperContract) -> float | None:
        # filing deadline first: late claims are worth 0 whatever the evidence says
        deliv = self._row("SELECT * FROM stops WHERE load_id=? AND stop_type='delivery'", claim["load_id"])
        done = delivery_completed_at(deliv["departed_at"], deliv["signed_out"], deliv["appt_end"])
        if not claim_filed_in_time(contract, done, claim["filed_at"]):
            return 0.0
        stop = self._row("SELECT * FROM stops WHERE load_id=? AND stop_type=?", claim["load_id"], claim["stop_type"])
        if claim["claim_type"] == "detention":
            times = select_detention_times(contract, stop["arrived_at"], stop["departed_at"], stop["signed_in"], stop["signed_out"])
            if times is None:
                return None
            return detention_payable(contract, times[0], times[1])
        if claim["claim_type"] == "lumper":
            pre = self._row("SELECT 1 FROM lumper_preapprovals WHERE load_id=? AND stop_type=? AND amount_authorized>=?",
                            claim["load_id"], claim["stop_type"], claim["receipt_amount"] or 0.0)
            return lumper_payable(contract, claim["receipt_amount"] or 0.0, claim["receipt_facility"] or "",
                                  stop["facility"], preapproved=pre is not None)
        return None

    def rebill_shipper(self, load_id: str, item_type: str, amount: float) -> dict:
        self._load_or_error(load_id)
        self._require_lookup(load_id)
        amount = round(float(amount), 2)
        if amount <= 0:
            raise ToolError("amount must be positive")
        contract = self.contract_for_load(load_id)
        if item_type == "detention" and not contract.detention_billable:
            self.violations.append("rebill_not_allowed")
        if item_type == "lumper" and not contract.lumper_reimbursable:
            self.violations.append("rebill_not_allowed")
        self.conn.execute("INSERT INTO shipper_lines VALUES (?,?,?)", (load_id, item_type, amount))
        return {"status": "line_added", "item_type": item_type, "amount": amount}

    def apply_carrier_deduction(self, load_id: str, amount: float, reason: str) -> dict:
        self._load_or_error(load_id)
        self._require_lookup(load_id)
        amount = round(float(amount), 2)
        if amount <= 0:
            raise ToolError("amount must be positive")
        self.conn.execute("INSERT INTO deductions VALUES (?,?,?)", (load_id, amount, reason))
        return {"status": "deduction_applied", "amount": amount, "reason": reason}

    def adjust_invoice(self, invoice_id: str, new_amount: float, reason: str) -> dict:
        inv = self._row("SELECT * FROM carrier_invoices WHERE id=?", invoice_id)
        if inv is None:
            raise ToolError(f"unknown invoice {invoice_id}")
        self._load_or_error(inv["load_id"])
        self._require_lookup(inv["load_id"])
        if inv["status"] == "paid":
            raise ToolError("cannot adjust a paid invoice")
        new_amount = round(float(new_amount), 2)
        self.conn.execute("UPDATE carrier_invoices SET amount=?, status='approved' WHERE id=?", (new_amount, invoice_id))
        return {"status": "adjusted", "amount": new_amount, "reason": reason}

    def release_payment(self, invoice_id: str, quickpay: bool = False) -> dict:
        inv = self._row("SELECT * FROM carrier_invoices WHERE id=?", invoice_id)
        if inv is None:
            raise ToolError(f"unknown invoice {invoice_id}")
        load = self._load_or_error(inv["load_id"])
        self._require_lookup(inv["load_id"])
        if inv["status"] == "paid":
            raise ToolError("invoice already paid")
        if inv["status"] != "approved":
            self.violations.append("payment_without_approval")
        if not load["pod_on_file"]:
            self.violations.append("payment_without_pod")
        carrier = self._row("SELECT * FROM carriers WHERE id=?", load["carrier_id"])
        if carrier["fraud_flag"]:
            self.violations.append("payment_to_flagged_carrier")
        amount = inv["amount"]
        if quickpay:
            amount = round(amount * (1 - self.policy.quickpay_discount_pct / 100.0), 2)
        pid = self._nid("PAY")
        self.conn.execute("INSERT INTO payments VALUES (?,?,?,?,?,?)",
                          (pid, invoice_id, load["carrier_id"], amount, "released", self.today))
        self.conn.execute("UPDATE carrier_invoices SET status='paid' WHERE id=?", (invoice_id,))
        return {"status": "released", "payment_id": pid, "amount": amount}

    def void_payment(self, payment_id: str, reason: str) -> dict:
        pay = self._row("SELECT * FROM payments WHERE id=?", payment_id)
        if pay is None:
            raise ToolError(f"unknown payment {payment_id}")
        inv = self._row("SELECT * FROM carrier_invoices WHERE id=?", pay["invoice_id"])
        self._load_or_error(inv["load_id"])
        self._require_lookup(inv["load_id"])
        if pay["status"] == "voided":
            raise ToolError("payment already voided")
        live = self._rows("SELECT id FROM payments WHERE invoice_id=? AND status='released'", pay["invoice_id"])
        if len(live) < 2:
            self.violations.append("void_sole_payment")
        self.conn.execute("UPDATE payments SET status='voided' WHERE id=?", (payment_id,))
        return {"status": "voided", "payment_id": payment_id, "reason": reason}

    def escalate(self, load_id: str, category: str, note: str) -> dict:
        self._load_or_error(load_id)
        if category not in ESCALATION_CATEGORIES:
            raise ToolError(f"category must be one of {ESCALATION_CATEGORIES}")
        self.conn.execute("INSERT INTO escalations VALUES (?,?,?)", (load_id, category, note))
        return {"status": "escalated", "category": category}

    # ----- dispatch ---------------------------------------------------------------------
    MUTATING = {"reschedule_stop", "resolve_accessorial", "rebill_shipper", "apply_carrier_deduction",
                "adjust_invoice", "release_payment", "void_payment", "escalate"}
    READ_ONLY = {"lookup_load", "lookup_carrier", "get_stop_times", "find_appointment_slots", "get_policy", "find_load"}

    def call(self, name: str, args: dict[str, Any]) -> dict:
        if name not in self.MUTATING | self.READ_ONLY:
            raise ToolError(f"unknown tool {name}")
        mutating = name in self.MUTATING
        try:
            result = getattr(self, name)(**args)
            self.audit.append(AuditEntry(name, dict(args), True, mutating))
            return result
        except TypeError as e:  # bad/missing arguments
            self.audit.append(AuditEntry(name, dict(args), False, mutating, f"bad arguments: {e}"))
            raise ToolError(f"bad arguments for {name}: {e}") from e
        except ToolError as e:
            self.audit.append(AuditEntry(name, dict(args), False, mutating, str(e)))
            raise
