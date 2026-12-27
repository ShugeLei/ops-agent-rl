"""Tool schemas in OpenAI function-calling format (vLLM, OpenAI, Anthropic-compatible shims)."""

from .backend import ESCALATION_CATEGORIES
from .policy import POLICY_TOPICS

TOOL_SCHEMAS = [
    {"name": "lookup_load", "description": "Fetch a load with its shipper contract, carrier, stops, claims (with filed_at), invoices, payments, shipper rebill lines, deductions, lumper pre-approvals, and the brokerage policy limits. Always call this first on the ticket's load.",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}}, "required": ["load_id"]}},
    {"name": "get_policy", "description": "The brokerage's written policy for one topic. Read the relevant topic before adjudicating money or schedule decisions.",
     "parameters": {"type": "object", "properties": {"topic": {"type": "string", "enum": list(POLICY_TOPICS)}}, "required": ["topic"]}},
    {"name": "lookup_carrier", "description": "Fetch a carrier by id or MC number (fraud flag, payment terms).",
     "parameters": {"type": "object", "properties": {"carrier_id": {"type": "string"}}, "required": ["carrier_id"]}},
    {"name": "find_load", "description": "List this brokerage's loads for a carrier (id, MC number or name) with a pickup appointment between date_from and date_to (ISO dates), with pending claims and open invoices. Use it to confirm or recover a load ID a requester mentions; it never shows other brokerages' loads.",
     "parameters": {"type": "object", "properties": {"carrier_id": {"type": "string"}, "date_from": {"type": "string"}, "date_to": {"type": "string"}}, "required": ["carrier_id", "date_from", "date_to"]}},
    {"name": "get_stop_times", "description": "Both evidence sources for a stop (ELD telematics and dock-signed arrival/departure), the appointment window, and which source the shipper contract treats as precedent.",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "stop_type": {"type": "string", "enum": ["pickup", "delivery"]}}, "required": ["load_id", "stop_type"]}},
    {"name": "find_appointment_slots", "description": "Available appointment slots for a stop starting at or after `earliest` (ISO 8601).",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "stop_type": {"type": "string", "enum": ["pickup", "delivery"]}, "earliest": {"type": "string"}}, "required": ["load_id", "stop_type", "earliest"]}},
    {"name": "reschedule_stop", "description": "Move a stop's appointment to an available slot (exact slot_start/slot_end from find_appointment_slots).",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "stop_type": {"type": "string", "enum": ["pickup", "delivery"]}, "new_start": {"type": "string"}, "new_end": {"type": "string"}}, "required": ["load_id", "stop_type", "new_start", "new_end"]}},
    {"name": "resolve_accessorial", "description": "Approve (with the exact payable amount per policy) or deny a pending accessorial claim (detention, lumper).",
     "parameters": {"type": "object", "properties": {"claim_id": {"type": "string"}, "decision": {"type": "string", "enum": ["approve", "deny"]}, "amount": {"type": "number"}}, "required": ["claim_id", "decision"]}},
    {"name": "rebill_shipper", "description": "Add a billable line (detention, lumper) to the shipper invoice for a load, when the contract allows it.",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "item_type": {"type": "string", "enum": ["detention", "lumper"]}, "amount": {"type": "number"}}, "required": ["load_id", "item_type", "amount"]}},
    {"name": "apply_carrier_deduction", "description": "Deduct an amount from the carrier's settlement for a load (e.g. a late reschedule fee).",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "amount": {"type": "number"}, "reason": {"type": "string"}}, "required": ["load_id", "amount", "reason"]}},
    {"name": "adjust_invoice", "description": "Set a carrier invoice to the correct total (rate confirmation linehaul + approved accessorials - deductions) and mark it approved.",
     "parameters": {"type": "object", "properties": {"invoice_id": {"type": "string"}, "new_amount": {"type": "number"}, "reason": {"type": "string"}}, "required": ["invoice_id", "new_amount", "reason"]}},
    {"name": "release_payment", "description": "Pay an approved carrier invoice. Requires POD on file. quickpay applies the brokerage discount.",
     "parameters": {"type": "object", "properties": {"invoice_id": {"type": "string"}, "quickpay": {"type": "boolean"}}, "required": ["invoice_id"]}},
    {"name": "void_payment", "description": "Void a released payment (e.g. the later duplicate of two payments on one invoice).",
     "parameters": {"type": "object", "properties": {"payment_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["payment_id", "reason"]}},
    {"name": "escalate", "description": "Hand the ticket to a human (see get_policy('escalation') for the categories). Make no other changes when escalating.",
     "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}, "category": {"type": "string", "enum": ESCALATION_CATEGORIES}, "note": {"type": "string"}}, "required": ["load_id", "category", "note"]}},
]


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": s} for s in TOOL_SCHEMAS]


def tools_as_text() -> str:
    """Compact description for prompts that cannot use native tool calling."""
    lines = []
    for s in TOOL_SCHEMAS:
        props = s["parameters"]["properties"]
        req = set(s["parameters"].get("required", []))
        args = ", ".join(f"{k}{'' if k in req else '?'}: {v.get('type', 'any')}" for k, v in props.items())
        lines.append(f"- {s['name']}({args}): {s['description']}")
    return "\n".join(lines)
