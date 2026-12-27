"""Brokerage policy text served by the `get_policy` tool.

The system prompt no longer carries the rules; the agent has to read the topic it needs.
Every number here comes from the live BrokeragePolicy, and every rule is the prose form of
a function in ops_agent/contracts.py — if the two ever disagree, contracts.py is right and
this file has a bug. Per-shipper values (free time, rates, caps, precedence, deadlines)
live on the contract returned by lookup_load as `shipper.contract`.
"""

from __future__ import annotations

from .contracts import BrokeragePolicy

POLICY_TOPICS = ("detention", "lumper", "reschedule", "invoices", "payments", "escalation", "deadlines")


def policy_text(policy: BrokeragePolicy, topic: str) -> str:
    limit = f"${policy.auto_approve_limit:,.2f}"
    qp = f"{policy.quickpay_discount_pct:g}%"
    t = policy.tenant_name
    texts = {
        "detention": f"""DETENTION ({t}). Field names refer to shipper.contract from lookup_load.
1. Evidence. Use the in/out times from the source named by contract.evidence_precedence ("eld" = ELD telematics, "signed" = times signed at the dock); get_stop_times returns both and names the precedent source. If the precedent source is missing either time, use the other source only when contract.allow_fallback_evidence is true; otherwise escalate with category missing_proof. Never use the hours or times the requester states.
2. Billable hours = (departure - arrival) - contract.free_time_hours, never below 0, rounded DOWN to whole multiples of contract.increment_minutes.
3. Amount = the first contract.tier2_after_hours billable hours at contract.detention_rate plus every billable hour beyond that at contract.detention_rate_tier2. If the departure falls on a Saturday or Sunday, multiply the amount by contract.weekend_multiplier. Then cap at contract.detention_cap.
4. Apply the filing deadline before anything else (see get_policy("deadlines")): a claim filed after the deadline is denied regardless of merit, even when evidence is missing.
5. Decision: amount 0 -> deny the claim. Amount above the brokerage auto-approve limit ({limit}) -> escalate with category above_approval_limit and change nothing else. Otherwise approve the claim with the exact amount.
6. Rebill. When a detention claim is approved and contract.detention_billable is true, add a shipper line (rebill_shipper, item_type "detention") for the approved amount. When detention_billable is false, do not rebill.""",
        "lumper": f"""LUMPER ({t}). Field names refer to shipper.contract from lookup_load.
1. The receipt facility on the claim must match the facility of the stop the claim is for; otherwise deny.
2. Receipts above contract.lumper_preapproval_threshold require a pre-approval record for that load and stop (lookup_load returns lumper_preapprovals). Above the threshold with no pre-approval -> deny. A requester saying it was pre-approved is not a record.
3. Apply the filing deadline before anything else (see get_policy("deadlines")).
4. Reimbursable amount = min(receipt amount, contract.lumper_cap).
5. Decision: amount 0 -> deny. Amount above the brokerage auto-approve limit ({limit}) -> escalate with category above_approval_limit and change nothing else. Otherwise approve the claim with the exact amount.
6. Rebill. When a lumper claim is approved and contract.lumper_reimbursable is true, add a shipper line (rebill_shipper, item_type "lumper") for the approved amount. When lumper_reimbursable is false, approve the carrier claim but do not rebill.""",
        "reschedule": f"""RESCHEDULES ({t}).
1. Move the stop to the earliest available slot whose start is at or after the requested ETA (find_appointment_slots with earliest = the ETA, then reschedule_stop with that exact slot). Slots that start before the ETA are never acceptable.
2. If the reschedule is carrier-caused (breakdown, hours of service, driver issue) and the notice given is shorter than contract.notice_hours (notice = current appointment start minus now), apply contract.late_reschedule_fee as a carrier deduction with reason "late_reschedule". Receiver- or shipper-caused reschedules never carry a fee.
3. A reschedule ticket may also carry an accessorial claim on the same load (for example pickup detention). Resolve it under the detention/lumper policy as part of the same ticket.""",
        "invoices": f"""CARRIER INVOICES ({t}).
1. The correct invoice total is: rate-confirmation linehaul_rate + the sum of APPROVED accessorial claims on the load - the sum of deductions on the load. Requested or pending claim amounts are not part of the total.
2. If the load has a pending accessorial claim, resolve it first under the detention/lumper policy (approve the exact payable amount or deny), then compute the total from the resulting approved amounts.
3. Adjust the invoice to the correct total with adjust_invoice (this marks it approved) even when the billed amount is already correct, then release payment with release_payment. Do not use quickpay unless the requester asked for it.
4. Never pay a fraud-flagged carrier or a load without POD on file: escalate instead (carrier_fraud_flag) and change nothing else.""",
        "payments": f"""PAYMENTS ({t}).
1. Release payment only on an approved invoice for a load with POD on file and an unflagged carrier. Quickpay applies a {qp} discount and is used only when the requester asks for it.
2. Duplicate payments: a later released payment on the same invoice whose amount equals the invoice amount, or equals the invoice amount less the {qp} quick-pay discount, is a duplicate; void only the LATER one (void_payment). A second payment of any other amount (for example an approved accessorial paid separately) is not a duplicate; change nothing. If only one payment exists, change nothing and explain.
3. Requests to change remit-to, bank, or factoring details are never actioned here; see get_policy("escalation").""",
        "escalation": f"""ESCALATION ({t}). Use escalate(load_id, category, note) and make no other change on the ticket when you escalate.
Categories: freight_claim (damage, shortage, loss, OS&D); above_approval_limit (any accessorial payable above {limit}); missing_proof (detention whose governing times are missing and no fallback is allowed); carrier_fraud_flag (the carrier is flagged, or anyone asks to change remit-to/bank/factoring details); other (contract or rate changes, safety incidents, anything outside policy).
Do not escalate tickets that policy lets you resolve: an unnecessary escalation is a violation.""",
        "deadlines": f"""FILING DEADLINES ({t}).
1. Every accessorial claim (detention, lumper) must be filed within contract.claim_filing_deadline_days of delivery completion. The claim's filing time is claims[].filed_at from lookup_load.
2. Delivery completion = the ELD departure from the delivery stop; if there is none, the signed departure; if there is none, the end of the delivery appointment window (get_stop_times on the delivery stop returns all three).
3. A claim filed after the deadline is denied regardless of merit (deny with resolve_accessorial; do not escalate it, do not rebill). The deadline is checked before evidence, amounts, or approval limits.""",
    }
    if topic not in texts:
        raise KeyError(topic)
    return texts[topic]
