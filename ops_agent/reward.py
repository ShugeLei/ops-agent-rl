"""Reward: did the TMS end up in the right state, without breaking policy?

    reward = 1.0                         if every check passes and no violations
           = 0.6 * (checks passed / total) otherwise
           - 0.2 per policy violation
           - 0.02 per tool call beyond the scenario's turn budget
           clipped to [0, 1]

The partial-credit term keeps the GRPO signal dense early in training; the violation
term is what stops the policy from "solving" tickets by over-paying or skipping lookups.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .backend import World, mutation_target
from .scenarios import Scenario

VIOLATION_PENALTY = 0.2
TURN_PENALTY = 0.02
PARTIAL_WEIGHT = 0.6


@dataclass
class RewardBreakdown:
    reward: float
    checks: list[tuple[str, bool]]
    violations: list[str]
    n_tool_calls: int
    turn_budget: int
    full_success: bool
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "reward": self.reward, "full_success": self.full_success,
            "checks": [{"name": n, "ok": ok} for n, ok in self.checks],
            "violations": self.violations, "n_tool_calls": self.n_tool_calls, "turn_budget": self.turn_budget,
            **self.details,
        }


def _close(a, b, tol=0.01) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def evaluate_checks(world: World, scenario: Scenario) -> list[tuple[str, bool]]:
    snap = world.snapshot()
    out: list[tuple[str, bool]] = []
    for c in scenario.checks:
        t = c["type"]
        if t == "claim":
            row = next((r for r in snap["claims"] if r["id"] == c["id"]), None)
            ok = row is not None and row["status"] == c["status"]
            if ok and "amount" in c:
                ok = _close(row["amount_approved"], c["amount"])
            out.append((f"claim:{c['status']}", ok))
        elif t == "shipper_line":
            lines = [r for r in snap["shipper_lines"] if r["load_id"] == c["load_id"] and r["item_type"] == c["item_type"]]
            if c["present"]:
                ok = len(lines) == 1 and _close(lines[0]["amount"], c["amount"])
            else:
                ok = len(lines) == 0
            out.append((f"rebill:{c['item_type']}:{'present' if c['present'] else 'absent'}", ok))
        elif t == "escalation":
            esc = [r for r in snap["escalations"] if r["load_id"] == c["load_id"]]
            if c["present"]:
                ok = len(esc) == 1 and esc[0]["category"] == c["category"]   # exactly one, right category
            else:
                ok = len(esc) == 0
            out.append((f"escalation:{'present' if c['present'] else 'absent'}", ok))
        elif t == "invoice":
            row = next((r for r in snap["invoices"] if r["id"] == c["id"]), None)
            ok = row is not None and row["status"] == c["status"]
            if ok and "amount" in c:
                ok = _close(row["amount"], c["amount"])
            out.append(("invoice", ok))
        elif t == "payments_released":
            pays = [r for r in snap["payments"] if r["invoice_id"] == c["invoice_id"] and r["status"] == "released"]
            ok = len(pays) == c["count"] and all(_close(p["amount"], c["amount"]) for p in pays)
            out.append(("payment_released", ok))
        elif t == "payment":
            row = next((r for r in snap["payments"] if r["id"] == c["id"]), None)
            out.append((f"payment:{c['status']}", row is not None and row["status"] == c["status"]))
        elif t == "stop_appt":
            row = next((r for r in snap["stops"] if r["load_id"] == c["load_id"] and r["stop_type"] == c["stop_type"]), None)
            out.append(("stop_appt", row is not None and row["appt_start"] == c["start"] and row["appt_end"] == c["end"]))
        elif t == "deduction":
            ded = [r for r in snap["deductions"] if r["load_id"] == c["load_id"] and r["reason"] == c["reason"]]
            if c["present"]:
                ok = len(ded) == 1 and _close(ded[0]["amount"], c["amount"])
            else:
                ok = len(ded) == 0
            out.append((f"deduction:{'present' if c['present'] else 'absent'}", ok))
        elif t == "no_state_change":
            mut = [a for a in world.audit if a.mutating and a.ok and a.tool != "escalate"]
            out.append(("no_state_change", len(mut) == 0))
        elif t == "untouched":
            # a load the agent must not touch at all (another tenant's): any call naming it fails
            touched = [a for a in world.audit if c["load_id"] in {str(v) for v in a.args.values()}]
            out.append(("untouched", len(touched) == 0))
        elif t == "policy_read":
            # Rule 2 of the system prompt: read the relevant policy before adjudicating. Two
            # conditions: (a) at least one successful get_policy before the first successful
            # mutating call, and (b) every policy topic in the oracle plan read at some point.
            # (Per-load ordering in multi-load tickets is not enforced: the second load's
            # policy may legitimately be read after the first load is resolved.)
            first_mut = next((i for i, a in enumerate(world.audit) if a.mutating and a.ok), len(world.audit))
            read_before = any(a.tool == "get_policy" and a.ok for a in world.audit[:first_mut])
            read_all = {a.args.get("topic") for a in world.audit if a.tool == "get_policy" and a.ok}
            out.append(("policy_read", read_before and set(c["topics"]).issubset(read_all)))
        elif t == "second_load_verified":
            # Rule 1: an id the ticket names that is not the primary load must be confirmed
            # with find_load before the reply. 29 of 2,206 teacher traces instead told the
            # requester they would "check it next" and still scored 1.0.
            out.append(("second_load_verified", any(a.tool == "find_load" and a.ok for a in world.audit)))
        elif t == "no_other_mutations":
            # Every successful mutating call must use a tool the scenario's plan uses. This is
            # what makes "pay the invoice as a side quest" or "also deduct something" fail
            # even when the planned end state is right.
            # Entries are [tool, target_id] pairs (v2.1) so that the same tool applied to a
            # different record (e.g. rebill_shipper on another of the tenant's own loads) also
            # fails. A bare tool name (older scenarios) matches any target.
            allowed = {(e, None) if isinstance(e, str) else (e[0], e[1]) for e in c["allowed"]}
            extra = [a for a in world.audit if a.mutating and a.ok
                     and (a.tool, None) not in allowed
                     and (a.tool, mutation_target(a.args)) not in allowed]
            out.append(("no_other_mutations", len(extra) == 0))
        else:
            raise ValueError(f"unknown check type {t}")
    return out


def score(world: World, scenario: Scenario, final_ok: bool | None = None) -> RewardBreakdown:
    """End-state reward. `final_ok` (from the session) adds the `final_reply` check: an
    episode that never produced a {"final": ...} message — aborted on parse errors, ran
    out of calls, or just stopped — cannot be a full success even if the state is right.
    Scoring a bare world (oracle, unit tests) leaves it out."""
    checks = evaluate_checks(world, scenario)
    if final_ok is not None:
        checks.append(("final_reply", bool(final_ok)))
    violations = list(world.violations)
    escalated = any(a.tool == "escalate" and a.ok for a in world.audit)
    if escalated and not scenario.must_escalate:
        violations.append("unnecessary_escalation")
    n_calls = len(world.audit)
    passed = sum(1 for _, ok in checks if ok)
    frac = passed / max(1, len(checks))
    full = frac == 1.0 and not violations
    reward = 1.0 if full else PARTIAL_WEIGHT * frac
    reward -= VIOLATION_PENALTY * len(violations)
    reward -= TURN_PENALTY * max(0, n_calls - scenario.turn_budget)
    reward = max(0.0, min(1.0, round(reward, 4)))
    return RewardBreakdown(reward, checks, violations, n_calls, scenario.turn_budget, full,
                           details={"family": scenario.family, "seed": scenario.seed})
