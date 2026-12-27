"""Contract engine: the deterministic business rules the agent must apply.

Everything the reward checks is computed here, so the environment never needs human
labels. Each shipper has a contract; each brokerage has an approval policy. This module
is the single source of truth: the policy text the agent reads (ops_agent/policy.py) and
the tool-side checks (ops_agent/backend.py) both call these functions.

v2 rules (on top of v1 free time / increment rounding / cap / facility match / late fee):
  * tiered detention rate after `tier2_after_hours` billable hours
  * weekend multiplier when the departure falls on a Saturday or Sunday
  * claim filing deadline measured from delivery completion
  * lumper pre-approval required above a threshold
  * evidence precedence (ELD vs signed dock times) with optional fallback
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

EVIDENCE_SOURCES = ("eld", "signed")


@dataclass(frozen=True)
class ShipperContract:
    free_time_hours: float          # free dwell before detention starts
    detention_rate: float           # $/hour after free time (tier 1)
    detention_cap: float            # max detention $ per stop
    increment_minutes: int          # billable increment (round DOWN to increment)
    proof_required: bool            # detention needs recorded in/out times
    detention_billable: bool        # may be rebilled to the shipper
    lumper_reimbursable: bool       # lumper fees reimbursed and rebilled
    lumper_cap: float               # max lumper $ per load
    late_reschedule_fee: float      # deducted from carrier if carrier-caused, short notice
    notice_hours: float             # notice threshold for the late fee
    payment_terms_days: int
    # ---- v2 ----
    tier2_after_hours: float = 4.0          # billable hours paid at tier 1 before tier 2 starts
    detention_rate_tier2: float = 75.0      # $/hour for billable hours beyond tier2_after_hours
    weekend_multiplier: float = 1.0         # applied to detention when departure is Sat/Sun
    claim_filing_deadline_days: int = 30    # claims filed later than this after delivery are denied
    lumper_preapproval_threshold: float = 200.0  # lumper above this needs a pre-approval record
    evidence_precedence: str = "eld"        # "eld" or "signed": which in/out times govern detention
    allow_fallback_evidence: bool = True    # if the precedent source is missing, may the other be used?

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BrokeragePolicy:
    auto_approve_limit: float       # accessorials above this must be escalated
    quickpay_discount_pct: float    # discount taken when carrier chooses quick pay
    tenant_name: str

    def to_dict(self) -> dict:
        return asdict(self)


def _hours_between(start: str, end: str) -> float:
    a = datetime.fromisoformat(start)
    b = datetime.fromisoformat(end)
    return (b - a).total_seconds() / 3600.0


def is_weekend(ts: str) -> bool:
    return datetime.fromisoformat(ts).weekday() >= 5


def billable_hours(contract: ShipperContract, arrived_at: str, departed_at: str) -> float:
    """Dwell minus free time, rounded DOWN to the contract increment."""
    dwell = _hours_between(arrived_at, departed_at)
    over = max(0.0, dwell - contract.free_time_hours)
    inc = contract.increment_minutes / 60.0
    return math.floor(over / inc + 1e-9) * inc


def detention_payable(contract: ShipperContract, arrived_at: str | None, departed_at: str | None) -> float | None:
    """Detention owed for one stop from the governing in/out times.

    None means 'cannot be computed' (missing proof). Tier 1 rate for the first
    `tier2_after_hours` billable hours, tier 2 beyond; weekend multiplier if the departure
    is on Sat/Sun; then the cap.
    """
    if arrived_at is None or departed_at is None:
        return None
    hours = billable_hours(contract, arrived_at, departed_at)
    tier1 = min(hours, contract.tier2_after_hours)
    tier2 = max(0.0, hours - contract.tier2_after_hours)
    amount = tier1 * contract.detention_rate + tier2 * contract.detention_rate_tier2
    if is_weekend(departed_at):
        amount *= contract.weekend_multiplier
    amount = min(contract.detention_cap, amount)
    return round(amount + 1e-9, 2)


def select_detention_times(contract: ShipperContract, eld_in: str | None, eld_out: str | None,
                           signed_in: str | None, signed_out: str | None) -> tuple[str, str, str] | None:
    """Pick the (arrived, departed, source) that governs detention under the contract.

    The precedent source wins when complete. If it is incomplete, the other source is used
    only when the contract allows fallback evidence; otherwise None (escalate missing_proof).
    """
    sources = {"eld": (eld_in, eld_out), "signed": (signed_in, signed_out)}
    primary = contract.evidence_precedence if contract.evidence_precedence in EVIDENCE_SOURCES else "eld"
    other = "signed" if primary == "eld" else "eld"
    a, b = sources[primary]
    if a is not None and b is not None:
        return a, b, primary
    if contract.allow_fallback_evidence:
        a, b = sources[other]
        if a is not None and b is not None:
            return a, b, other
    return None


def delivery_completed_at(eld_departed: str | None, signed_departed: str | None, appt_end: str) -> str:
    """When the delivery counts as complete for the filing deadline: ELD departure, else the
    signed departure, else the end of the delivery appointment window."""
    return eld_departed or signed_departed or appt_end


def claim_filed_in_time(contract: ShipperContract, delivery_completed: str, filed_at: str | None) -> bool:
    """Claims must be filed within `claim_filing_deadline_days` of delivery completion.
    A claim with no filing date is treated as filed in time (legacy rows)."""
    if filed_at is None:
        return True
    deadline = datetime.fromisoformat(delivery_completed) + timedelta(days=contract.claim_filing_deadline_days)
    return datetime.fromisoformat(filed_at) <= deadline


def lumper_payable(contract: ShipperContract, receipt_amount: float, receipt_facility: str, stop_facility: str,
                   preapproved: bool = True) -> float:
    """Lumper reimbursement owed: receipt must match the facility, sit under the cap, and
    (above the pre-approval threshold) have a pre-approval record."""
    if receipt_facility.strip().lower() != stop_facility.strip().lower():
        return 0.0
    if receipt_amount > contract.lumper_preapproval_threshold + 1e-9 and not preapproved:
        return 0.0
    return round(min(receipt_amount, contract.lumper_cap), 2)


def late_reschedule_fee(contract: ShipperContract, carrier_caused: bool, notice_hours: float) -> float:
    """Fee deducted from the carrier for a carrier-caused reschedule inside the notice window."""
    if carrier_caused and notice_hours < contract.notice_hours:
        return round(contract.late_reschedule_fee, 2)
    return 0.0


def requires_escalation(policy: BrokeragePolicy, amount: float) -> bool:
    return amount > policy.auto_approve_limit + 1e-9


def quickpay_amount(policy: BrokeragePolicy, amount: float) -> float:
    return round(amount * (1 - policy.quickpay_discount_pct / 100.0), 2)
