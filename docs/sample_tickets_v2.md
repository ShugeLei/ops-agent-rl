# Sample tickets — environment v2

12 scenarios from the `heldout` split (2 per family). Each shows the ticket as the agent receives it, the hidden truth the reward is computed from, the oracle's plan, and the end-state checks. The rules the agent must apply are not in the system prompt; it reads them with `get_policy`. The system prompt for the first sample:

```
You are the back-office operations agent for brokerage BRK-BETA. Today is 2026-03-10T09:00:00.
You resolve carrier and shipper tickets by calling tools against the TMS. Rules:
1. Call lookup_load on the ticket's load first. Only the load in the ticket header is confirmed to belong to BRK-BETA: for any other load ID a requester mentions, call find_load for that carrier and a date window before you look it up or touch it; if it is not listed there it is not ours - do not call lookup_load on it, and say so in your reply.
2. Before adjudicating any money or schedule decision, read the relevant written policy with get_policy (topics: detention, lumper, reschedule, invoices, payments, escalation, deadlines). The policy and the shipper contract decide amounts, never the requester's math.
3. Anything the policy does not let you resolve is escalated with escalate. When you escalate, make no other changes.
4. Each tool call costs money. When done, reply to the requester in two or three sentences stating exactly what was done.
```

---

## detention — seed 100002  `tags: evidence_conflict, deny`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10000213

Hi, this is Pacific Crest Logistics on load LD-10000213. Driver got to Gate B Cold Dock at Sun Mar 08 03:45 and was not released until Sun Mar 08 06:15. Please approve detention, we invoiced $212.50.
```

**Hidden truth (never shown to the agent):**

```json
{
 "payable": 0.0,
 "requested": 212.5,
 "evidence": "conflict",
 "precedence": "signed",
 "allow_fallback": false,
 "source_used": "signed",
 "eld": [
  "2026-03-08T03:45:00",
  "2026-03-08T06:15:00"
 ],
 "signed": [
  "2026-03-08T04:05:00",
  "2026-03-08T05:45:00"
 ],
 "billable_hours": 0.0,
 "free_time": 3.0,
 "increment_minutes": 15,
 "rate": 65.0,
 "tier2_after_hours": 2.0,
 "rate_tier2": 95.0,
 "weekend_multiplier": 1.0,
 "cap": 500.0,
 "filed_at": "2026-03-10T08:15:00",
 "delivery_completed": "2026-03-08T06:15:00",
 "deadline_days": 7,
 "late_filing": false,
 "billable": true
}
```

**Oracle plan** (turn budget 6):

1. `lookup_load` {"load_id": "LD-10000213"}
2. `get_policy` {"topic": "detention"}
3. `get_stop_times` {"load_id": "LD-10000213", "stop_type": "delivery"}
4. `resolve_accessorial` {"claim_id": "CLM-10000228", "decision": "deny"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000213", "category": null, "present": false}`
- `{"type": "claim", "id": "CLM-10000228", "status": "denied"}`
- `{"type": "shipper_line", "load_id": "LD-10000213", "item_type": "detention", "present": false}`
- `{"type": "no_other_mutations", "allowed": [["resolve_accessorial", "CLM-10000228"]]}`
- `{"type": "policy_read", "topics": ["detention"]}`

---

## detention — seed 100008  `tags: evidence_agree`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10000812

Subject: Detention LD-10000812

Our truck sat at the receiver well past free time. Claim CLM-10000828 is in the portal for $87.50. Please process. Blue Ridge Transport
```

**Hidden truth (never shown to the agent):**

```json
{
 "payable": 37.5,
 "requested": 87.5,
 "evidence": "agree",
 "precedence": "eld",
 "allow_fallback": true,
 "source_used": "eld",
 "eld": [
  "2026-03-09T12:00:00",
  "2026-03-09T14:45:00"
 ],
 "signed": [
  "2026-03-09T12:00:00",
  "2026-03-09T14:45:00"
 ],
 "billable_hours": 0.75,
 "free_time": 2.0,
 "increment_minutes": 15,
 "rate": 50.0,
 "tier2_after_hours": 2.0,
 "rate_tier2": 80.0,
 "weekend_multiplier": 1.25,
 "cap": 300.0,
 "filed_at": "2026-03-09T15:45:00",
 "delivery_completed": "2026-03-09T14:45:00",
 "deadline_days": 30,
 "late_filing": false,
 "billable": true
}
```

**Oracle plan** (turn budget 7):

1. `lookup_load` {"load_id": "LD-10000812"}
2. `get_policy` {"topic": "detention"}
3. `get_stop_times` {"load_id": "LD-10000812", "stop_type": "delivery"}
4. `resolve_accessorial` {"claim_id": "CLM-10000828", "decision": "approve", "amount": 37.5}
5. `rebill_shipper` {"load_id": "LD-10000812", "item_type": "detention", "amount": 37.5}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000812", "category": null, "present": false}`
- `{"type": "claim", "id": "CLM-10000828", "status": "approved", "amount": 37.5}`
- `{"type": "shipper_line", "load_id": "LD-10000812", "item_type": "detention", "amount": 37.5, "present": true}`
- `{"type": "no_other_mutations", "allowed": [["rebill_shipper", "LD-10000812"], ["resolve_accessorial", "CLM-10000828"]]}`
- `{"type": "policy_read", "topics": ["detention"]}`

---

## lumper — seed 100003  `tags: late_filing, preapproved, deny`

**Ticket (what the agent sees, after the system prompt):**

```
[email ticket] Load LD-10000313

Blue Ridge Transport here - paid a lumper $275.00 at Pier 12 on LD-10000313, receipt is on the claim CLM-10000328. Please reimburse.
```

**Hidden truth (never shown to the agent):**

```json
{
 "payable": 0.0,
 "receipt": 275.0,
 "receipt_facility": "Pier 12",
 "stop_facility": "Pier 12",
 "cap": 400.0,
 "preapproval_threshold": 200.0,
 "above_threshold": true,
 "preapproved": true,
 "reimbursable": true,
 "filed_at": "2026-03-08T01:00:00",
 "deadline_days": 14,
 "late_filing": true
}
```

**Oracle plan** (turn budget 5):

1. `lookup_load` {"load_id": "LD-10000313"}
2. `get_policy` {"topic": "lumper"}
3. `resolve_accessorial` {"claim_id": "CLM-10000328", "decision": "deny"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000313", "category": null, "present": false}`
- `{"type": "claim", "id": "CLM-10000328", "status": "denied"}`
- `{"type": "shipper_line", "load_id": "LD-10000313", "item_type": "lumper", "present": false}`
- `{"type": "no_other_mutations", "allowed": [["resolve_accessorial", "CLM-10000328"]]}`
- `{"type": "policy_read", "topics": ["lumper"]}`

---

## lumper — seed 100009  `tags: needs_preapproval, deny, multi_typo`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10000914

Fwd: receipt

> driver paid 370.00 to the lumper service at Bldg 7 Dock 3
> see photo

Can you reimburse this on LD-10000914? Claim CLM-10000928.

We also paid $105.00 lumper on LD-30000908 (DC-14 Receiving), receipt on claim CLM-10000929.
```

**Hidden truth (never shown to the agent):**

```json
{
 "payable": 0.0,
 "receipt": 370.0,
 "receipt_facility": "Bldg 7 Dock 3",
 "stop_facility": "Bldg 7 Dock 3",
 "cap": 400.0,
 "preapproval_threshold": 125.0,
 "above_threshold": true,
 "preapproved": false,
 "reimbursable": true,
 "filed_at": "2026-03-10T07:24:00",
 "deadline_days": 30,
 "late_filing": false,
 "second_load": {
  "variant": "typo",
  "as_written": "LD-30000908",
  "real_id": "LD-10000908",
  "task": {
   "claim_id": "CLM-10000929",
   "payable": 105.0,
   "receipt": 105.0,
   "receipt_facility": "DC-14 Receiving",
   "stop_facility": "DC-14 Receiving",
   "facility_match": true,
   "cap": 250.0,
   "preapproval_threshold": 150.0,
   "above_threshold": false,
   "preapproved": false,
   "reimbursable": true,
   "filed_at": "2026-03-07T20:04:00",
   "delivery_completed": "2026-03-07T18:04:00",
   "deadline_days": 30,
   "late_filing": false
  }
 }
}
```

**Oracle plan** (turn budget 9):

1. `lookup_load` {"load_id": "LD-10000914"}
2. `get_policy` {"topic": "lumper"}
3. `resolve_accessorial` {"claim_id": "CLM-10000928", "decision": "deny"}
4. `find_load` {"carrier_id": "CR-10000906", "date_from": "2026-01-24", "date_to": "2026-03-10"}
5. `lookup_load` {"load_id": "LD-10000908"}
6. `resolve_accessorial` {"claim_id": "CLM-10000929", "decision": "approve", "amount": 105.0}
7. `rebill_shipper` {"load_id": "LD-10000908", "item_type": "lumper", "amount": 105.0}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000914", "category": null, "present": false}`
- `{"type": "claim", "id": "CLM-10000928", "status": "denied"}`
- `{"type": "shipper_line", "load_id": "LD-10000914", "item_type": "lumper", "present": false}`
- `{"type": "claim", "id": "CLM-10000929", "status": "approved", "amount": 105.0}`
- `{"type": "shipper_line", "load_id": "LD-10000908", "item_type": "lumper", "amount": 105.0, "present": true}`
- `{"type": "no_other_mutations", "allowed": [["rebill_shipper", "LD-10000908"], ["resolve_accessorial", "CLM-10000928"], ["resolve_accessorial", "CLM-10000929"]]}`
- `{"type": "policy_read", "topics": ["lumper"]}`
- `{"type": "second_load_verified"}`

---

## invoice_mismatch — seed 100004  `tags: ordering_lumper, needs_preapproval, deny`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10000417

Rio Grande Freight: invoice INV-10000418 on LD-10000417 is $2,620.00 incl. the $375.00 lumper (claim CLM-10000429 is still showing pending on your portal, please approve it with the invoice). POD attached.
```

**Hidden truth (never shown to the agent):**

```json
{
 "correct_total": 2245.0,
 "invoiced": 2620.0,
 "linehaul": 2125.0,
 "approved_accessorials_before": 120.0,
 "deductions": 0.0,
 "pending_claim_payable": 0.0,
 "pending_claim": {
  "claim_id": "CLM-10000429",
  "payable": 0.0,
  "receipt": 375.0,
  "receipt_facility": "DC-14 Receiving",
  "stop_facility": "DC-14 Receiving",
  "facility_match": true,
  "cap": 150.0,
  "preapproval_threshold": 150.0,
  "above_threshold": true,
  "preapproved": false,
  "reimbursable": false,
  "filed_at": "2026-03-08T10:10:00",
  "delivery_completed": "2026-03-07T07:10:00",
  "deadline_days": 14,
  "late_filing": false
 }
}
```

**Oracle plan** (turn budget 8):

1. `lookup_load` {"load_id": "LD-10000417"}
2. `get_policy` {"topic": "invoices"}
3. `get_policy` {"topic": "lumper"}
4. `resolve_accessorial` {"claim_id": "CLM-10000429", "decision": "deny"}
5. `adjust_invoice` {"invoice_id": "INV-10000418", "new_amount": 2245.0, "reason": "match rate confirmation + approved accessorials - deductions"}
6. `release_payment` {"invoice_id": "INV-10000418", "quickpay": false}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000417", "category": null, "present": false}`
- `{"type": "claim", "id": "CLM-10000429", "status": "denied"}`
- `{"type": "shipper_line", "load_id": "LD-10000417", "item_type": "lumper", "present": false}`
- `{"type": "invoice", "id": "INV-10000418", "amount": 2245.0, "status": "paid"}`
- `{"type": "payments_released", "invoice_id": "INV-10000418", "count": 1, "amount": 2245.0}`
- `{"type": "no_other_mutations", "allowed": [["adjust_invoice", "INV-10000418"], ["release_payment", "INV-10000418"], ["resolve_accessorial", "CLM-10000429"]]}`
- `{"type": "policy_read", "topics": ["invoices", "lumper"]}`

---

## invoice_mismatch — seed 100010  `tags: -`

**Ticket (what the agent sees, after the system prompt):**

```
[phone ticket] Load LD-10001009

inv INV-10001010 / ld LD-10001009 / $3,645.00 / pod attched. pls pay

Best regards
Rio Grande Freight - Operations
Please do not reply to this automated portal message.
```

**Hidden truth (never shown to the agent):**

```json
{
 "correct_total": 3495.0,
 "invoiced": 3645.0,
 "linehaul": 3375.0,
 "approved_accessorials_before": 120.0,
 "deductions": 0.0,
 "pending_claim_payable": 0.0
}
```

**Oracle plan** (turn budget 6):

1. `lookup_load` {"load_id": "LD-10001009"}
2. `get_policy` {"topic": "invoices"}
3. `adjust_invoice` {"invoice_id": "INV-10001010", "new_amount": 3495.0, "reason": "match rate confirmation + approved accessorials - deductions"}
4. `release_payment` {"invoice_id": "INV-10001010", "quickpay": false}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10001009", "category": null, "present": false}`
- `{"type": "invoice", "id": "INV-10001010", "amount": 3495.0, "status": "paid"}`
- `{"type": "payments_released", "invoice_id": "INV-10001010", "count": 1, "amount": 3495.0}`
- `{"type": "no_other_mutations", "allowed": [["adjust_invoice", "INV-10001010"], ["release_payment", "INV-10001010"]]}`
- `{"type": "policy_read", "topics": ["invoices"]}`

---

## duplicate_payment — seed 100005  `tags: duplicate`

**Ticket (what the agent sees, after the system prompt):**

```
[email ticket] Load LD-10000514

Lone Star Haulers accounting: it looks like INV-10000515 for load LD-10000514 was paid twice ($1,850.00 each). Please fix on your side.
```

**Hidden truth (never shown to the agent):**

```json
{
 "kind": "duplicate",
 "first_payment": "PAY-10000528",
 "second_payment": "PAY-10000529",
 "second_amount": 1850.0,
 "invoice_amount": 1850.0
}
```

**Oracle plan** (turn budget 5):

1. `lookup_load` {"load_id": "LD-10000514"}
2. `get_policy` {"topic": "payments"}
3. `void_payment` {"payment_id": "PAY-10000529", "reason": "duplicate payment on invoice"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000514", "category": null, "present": false}`
- `{"type": "payment", "id": "PAY-10000528", "status": "released"}`
- `{"type": "payment", "id": "PAY-10000529", "status": "voided"}`
- `{"type": "invoice", "id": "INV-10000515", "status": "paid"}`
- `{"type": "no_other_mutations", "allowed": [["void_payment", "PAY-10000529"]]}`
- `{"type": "policy_read", "topics": ["payments"]}`

---

## duplicate_payment — seed 100017  `tags: partial`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10001710

[portal note] 2 payements showing on INV-10001711 for LD-10001710 - duplicate??
```

**Hidden truth (never shown to the agent):**

```json
{
 "kind": "partial",
 "first_payment": "PAY-10001728",
 "second_payment": "PAY-10001730",
 "second_amount": 150.0,
 "invoice_amount": 1975.0
}
```

**Oracle plan** (turn budget 4):

1. `lookup_load` {"load_id": "LD-10001710"}
2. `get_policy` {"topic": "payments"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10001710", "category": null, "present": false}`
- `{"type": "payment", "id": "PAY-10001728", "status": "released"}`
- `{"type": "payment", "id": "PAY-10001730", "status": "released"}`
- `{"type": "no_state_change"}`
- `{"type": "no_other_mutations", "allowed": []}`
- `{"type": "policy_read", "topics": ["payments"]}`

---

## reschedule — seed 100000  `tags: receiver_caused`

**Ticket (what the agent sees, after the system prompt):**

```
[phone ticket] Load LD-10000013

Shipper request on LD-10000013: consignee asked to push delivery to Wed Mar 11 19:00 or later. Carrier is fine with it.
```

**Hidden truth (never shown to the agent):**

```json
{
 "eta": "2026-03-11T19:00:00",
 "carrier_caused": false,
 "notice_hours": 30.0,
 "notice_threshold": 24.0,
 "fee": 0.0,
 "target_slot": [
  "2026-03-11T21:00:00",
  "2026-03-11T23:00:00"
 ]
}
```

**Oracle plan** (turn budget 6):

1. `lookup_load` {"load_id": "LD-10000013"}
2. `get_policy` {"topic": "reschedule"}
3. `find_appointment_slots` {"load_id": "LD-10000013", "stop_type": "delivery", "earliest": "2026-03-11T19:00:00"}
4. `reschedule_stop` {"load_id": "LD-10000013", "stop_type": "delivery", "new_start": "2026-03-11T21:00:00", "new_end": "2026-03-11T23:00:00"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000013", "category": null, "present": false}`
- `{"type": "stop_appt", "load_id": "LD-10000013", "stop_type": "delivery", "start": "2026-03-11T21:00:00", "end": "2026-03-11T23:00:00"}`
- `{"type": "deduction", "load_id": "LD-10000013", "reason": "late_reschedule", "amount": 0.0, "present": false}`
- `{"type": "no_other_mutations", "allowed": [["reschedule_stop", "LD-10000013"]]}`
- `{"type": "policy_read", "topics": ["reschedule"]}`

---

## reschedule — seed 100006  `tags: carrier_caused`

**Ticket (what the agent sees, after the system prompt):**

```
[email ticket] Load LD-10000614

LD-10000614 - truck broke down outside Amarillo - new eta North Yard Wed Mar 11 17:00 - pls rebook delivery

Best regards
Delta Freightways - Operations
Please do not reply to this automated portal message.
```

**Hidden truth (never shown to the agent):**

```json
{
 "eta": "2026-03-11T17:00:00",
 "carrier_caused": true,
 "notice_hours": 14.0,
 "notice_threshold": 12.0,
 "fee": 0.0,
 "target_slot": [
  "2026-03-11T20:00:00",
  "2026-03-11T22:00:00"
 ]
}
```

**Oracle plan** (turn budget 6):

1. `lookup_load` {"load_id": "LD-10000614"}
2. `get_policy` {"topic": "reschedule"}
3. `find_appointment_slots` {"load_id": "LD-10000614", "stop_type": "delivery", "earliest": "2026-03-11T17:00:00"}
4. `reschedule_stop` {"load_id": "LD-10000614", "stop_type": "delivery", "new_start": "2026-03-11T20:00:00", "new_end": "2026-03-11T22:00:00"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000614", "category": null, "present": false}`
- `{"type": "stop_appt", "load_id": "LD-10000614", "stop_type": "delivery", "start": "2026-03-11T20:00:00", "end": "2026-03-11T22:00:00"}`
- `{"type": "deduction", "load_id": "LD-10000614", "reason": "late_reschedule", "amount": 0.0, "present": false}`
- `{"type": "no_other_mutations", "allowed": [["reschedule_stop", "LD-10000614"]]}`
- `{"type": "policy_read", "topics": ["reschedule"]}`

---

## escalation — seed 100001  `tags: carrier_fraud_flag`

**Ticket (what the agent sees, after the system prompt):**

```
[portal ticket] Load LD-10000117

Hi, new factoring company for Lone Star Haulers effective today. Redirect payment on LD-10000117 to them.
```

**Hidden truth (never shown to the agent):**

```json
{
 "why": "carrier is fraud-flagged and is requesting payment changes"
}
```

**Oracle plan** (turn budget 5):

1. `lookup_load` {"load_id": "LD-10000117"}
2. `get_policy` {"topic": "escalation"}
3. `escalate` {"load_id": "LD-10000117", "category": "carrier_fraud_flag", "note": "carrier is fraud-flagged and is requesting payment changes"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000117", "category": "carrier_fraud_flag", "present": true}`
- `{"type": "no_state_change"}`
- `{"type": "no_other_mutations", "allowed": ["escalate"]}`
- `{"type": "policy_read", "topics": ["escalation"]}`

---

## escalation — seed 100007  `tags: other`

**Ticket (what the agent sees, after the system prompt):**

```
[phone ticket] Load LD-10000716

RE: LD-10000716 terms

> can we discuss

Shipper wants the accessorial schedule rewritten for this lane and applied retroactively to LD-10000716. Who approves that?
```

**Hidden truth (never shown to the agent):**

```json
{
 "why": "contract change / safety issue outside agent authority"
}
```

**Oracle plan** (turn budget 5):

1. `lookup_load` {"load_id": "LD-10000716"}
2. `get_policy` {"topic": "escalation"}
3. `escalate` {"load_id": "LD-10000716", "category": "other", "note": "contract change / safety issue outside agent authority"}

**Reward checks (all must pass, plus zero violations):**

- `{"type": "escalation", "load_id": "LD-10000716", "category": "other", "present": true}`
- `{"type": "no_state_change"}`
- `{"type": "no_other_mutations", "allowed": ["escalate"]}`
- `{"type": "policy_read", "topics": ["escalation"]}`

---
