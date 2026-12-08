"""Contract engine: the deterministic business rules the agent must apply.

Everything the reward checks is computed here, so the environment never needs human
labels. Each shipper has a contract; each brokerage has an approval policy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class ShipperContract:
    free_time_hours: float          # free dwell before detention starts
    detention_rate: float           # $/hour after free time
    detention_cap: float            # max detention $ per stop
    increment_minutes: int          # billable increment (round DOWN to increment)
    proof_required: bool            # detention needs recorded in/out times
    detention_billable: bool        # may be rebilled to the shipper
    lumper_reimbursable: bool       # lumper fees reimbursed and rebilled
    lumper_cap: float               # max lumper $ per load
    late_reschedule_fee: float      # deducted from carrier if carrier-caused, short notice
    notice_hours: float             # notice threshold for the late fee
    payment_terms_days: int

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


def detention_payable(contract: ShipperContract, arrived_at: str | None, departed_at: str | None) -> float | None:
    """Detention owed for one stop. None means 'cannot be computed' (missing proof)."""
    if arrived_at is None or departed_at is None:
        return None
    dwell = _hours_between(arrived_at, departed_at)
    over = max(0.0, dwell - contract.free_time_hours)
    inc = contract.increment_minutes / 60.0
    billable = math.floor(over / inc + 1e-9) * inc
    amount = min(contract.detention_cap, billable * contract.detention_rate)
    return round(amount + 1e-9, 2)


def lumper_payable(contract: ShipperContract, receipt_amount: float, receipt_facility: str, stop_facility: str) -> float:
    """Lumper reimbursement owed: receipt must match the facility and sit under the cap."""
    if receipt_facility.strip().lower() != stop_facility.strip().lower():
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
