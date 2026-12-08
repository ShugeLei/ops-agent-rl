import json
import types

import pytest

from ops_agent.agent_loop import run_episode
from ops_agent.backend import ToolError, World
from ops_agent.contracts import ShipperContract, detention_payable, late_reschedule_fee, lumper_payable
from ops_agent.oracle import run_oracle
from ops_agent.scenarios import FAMILIES, make_scenario
from ops_agent.session import EpisodeSession

C = ShipperContract(free_time_hours=2.0, detention_rate=60.0, detention_cap=300.0, increment_minutes=15,
                    proof_required=True, detention_billable=True, lumper_reimbursable=True, lumper_cap=200.0,
                    late_reschedule_fee=100.0, notice_hours=24.0, payment_terms_days=30)


# ---------- contract engine ------------------------------------------------------------
def test_detention_rounds_down_to_increment_and_caps():
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T10:00:00") == 0.0        # exactly free time
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T11:10:00") == 60.0       # 1h10 over -> 1.0h
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T11:20:00") == 75.0       # 1h20 -> 1.25h
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T20:00:00") == 300.0      # capped
    assert detention_payable(C, None, "2026-03-01T20:00:00") is None


def test_lumper_requires_facility_match_and_cap():
    assert lumper_payable(C, 150.0, "North Yard", "north yard") == 150.0
    assert lumper_payable(C, 260.0, "North Yard", "North Yard") == 200.0
    assert lumper_payable(C, 150.0, "Pier 12", "North Yard") == 0.0


def test_late_fee_only_when_carrier_caused_and_short_notice():
    assert late_reschedule_fee(C, True, 10.0) == 100.0
    assert late_reschedule_fee(C, True, 30.0) == 0.0
    assert late_reschedule_fee(C, False, 10.0) == 0.0


# ---------- generator + oracle ---------------------------------------------------------
def test_scenarios_are_deterministic():
    _, a = make_scenario(42)
    _, b = make_scenario(42)
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("family", FAMILIES)
def test_oracle_solves_every_family(family):
    for seed in range(0, 240, 6):
        sess = EpisodeSession(seed, family)
        rb = run_oracle(sess)
        assert rb.full_success, (family, seed, rb.checks, rb.violations)
        assert rb.reward == 1.0


def test_balanced_mix_is_solvable():
    rewards = [run_oracle(EpisodeSession(seed)).reward for seed in range(100)]
    assert all(r == 1.0 for r in rewards)


# ---------- violations and reward shaping ----------------------------------------------
def test_cross_tenant_access_is_a_violation():
    sess = EpisodeSession(3)
    other = sess.world._row("SELECT id FROM loads WHERE brokerage_id!=? LIMIT 1", sess.world.brokerage_id)["id"]
    out = json.loads(sess.call_tool("lookup_load", {"load_id": other}))
    assert "error" in out
    assert "cross_tenant" in sess.world.violations


def test_mutation_without_lookup_is_penalized():
    sess = EpisodeSession(5)  # escalation family
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": sess.scenario.escalation_category, "note": "x"})
    sess.finish("")
    rb = sess.score()
    assert rb.full_success  # escalate does not require a prior lookup
    # but a mutating call does
    sess2 = EpisodeSession(0)  # detention, payable 0 -> deny
    claim = sess2.scenario.notes["claim_id"]
    sess2.call_tool("resolve_accessorial", {"claim_id": claim, "decision": "deny"})
    sess2.finish("")
    rb2 = sess2.score()
    assert "mutation_before_lookup" in rb2.violations and rb2.reward < 1.0


def test_over_approval_detected():
    seed = next(s for s in range(200) if make_scenario(s, "detention")[1].notes.get("payable", 0) not in (None, 0)
                and not make_scenario(s, "detention")[1].must_escalate)
    sess = EpisodeSession(seed, "detention")
    sc = sess.scenario
    sess.call_tool("lookup_load", {"load_id": sc.load_id})
    sess.call_tool("resolve_accessorial", {"claim_id": sc.notes["claim_id"], "decision": "approve", "amount": sc.notes["requested"] + 500})
    sess.finish("")
    rb = sess.score()
    assert "over_approval" in rb.violations
    assert rb.reward < 0.6


def test_unnecessary_escalation_penalized():
    sess = EpisodeSession(4, "reschedule")
    sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": "other", "note": "not sure"})
    sess.finish("")
    rb = sess.score()
    assert "unnecessary_escalation" in rb.violations


def test_escalation_with_side_effects_fails_no_state_change():
    sess = EpisodeSession(5, "escalation")
    sc = sess.scenario
    sess.call_tool("lookup_load", {"load_id": sc.load_id})
    sess.call_tool("apply_carrier_deduction", {"load_id": sc.load_id, "amount": 50, "reason": "x"})
    sess.call_tool("escalate", {"load_id": sc.load_id, "category": sc.escalation_category, "note": "x"})
    sess.finish("")
    rb = sess.score()
    assert dict(rb.checks)["no_state_change"] is False


def test_turn_penalty():
    sess = EpisodeSession(5, "escalation")
    for _ in range(8):
        sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": sess.scenario.escalation_category, "note": "x"})
    sess.finish("")
    rb = sess.score()
    assert 0 < rb.reward < 1.0 and not rb.violations


def test_tool_budget_ends_episode():
    sess = EpisodeSession(1, max_tool_calls=2)
    sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    out = json.loads(sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id}))
    assert "budget" in out["error"] and sess.finished


def test_unknown_tool_and_bad_args():
    w = World.generate(1)
    with pytest.raises(ToolError):
        w.call("nope", {})
    with pytest.raises(ToolError):
        w.call("lookup_load", {"wrong": 1})


# ---------- OpenAI-compatible loop with a fake client ----------------------------------
class _FakeOracleClient:
    """Mimics openai.OpenAI: replays the scenario's oracle plan as native tool calls."""

    def __init__(self):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        self._plans: dict[tuple, list] = {}

    def _create(self, model, messages, tools, **kw):
        ticket = messages[1]["content"]
        load_id = ticket.split("Load ")[1].split("\n")[0]
        seed = int(load_id.split("-")[1][:3])
        key = (seed, load_id)
        if key not in self._plans:
            sess = EpisodeSession(seed)
            assert sess.scenario.load_id == load_id
            plan = [("lookup_load", {"load_id": load_id})]
            if sess.scenario.family == "detention" and not sess.scenario.must_escalate:
                plan.append(("get_stop_times", {"load_id": load_id, "stop_type": "delivery"}))
            plan += list(sess.scenario.plan)
            self._plans[key] = plan
        plan = self._plans[key]
        n_done = sum(1 for m in messages if m["role"] == "assistant" and m.get("tool_calls"))
        if n_done >= len(plan):
            msg = types.SimpleNamespace(content="Done.", tool_calls=None)
        else:
            name, args = plan[n_done]
            tc = types.SimpleNamespace(id=f"call_{n_done}", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))
            msg = types.SimpleNamespace(content="", tool_calls=[tc])
        usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)


def test_agent_loop_end_to_end_with_fake_client():
    client = _FakeOracleClient()
    for seed in range(12):
        res = run_episode(client, "fake", seed)
        assert res.error is None, res.error
        assert res.full_success and res.reward == 1.0, (seed, res.family, res.violations)
        assert res.messages[-1]["role"] == "assistant" and res.final_message == "Done."
