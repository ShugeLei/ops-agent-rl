import json
import types

import pytest

from ops_agent.agent_loop import run_episode
from ops_agent.backend import ToolError, World
from ops_agent.contracts import (ShipperContract, claim_filed_in_time, delivery_completed_at, detention_payable,
                                  late_reschedule_fee, lumper_payable, select_detention_times)
from ops_agent.oracle import run_oracle
from ops_agent.scenarios import FAMILIES, make_scenario
from ops_agent.session import EpisodeSession

C = ShipperContract(free_time_hours=2.0, detention_rate=60.0, detention_cap=300.0, increment_minutes=15,
                    proof_required=True, detention_billable=True, lumper_reimbursable=True, lumper_cap=200.0,
                    late_reschedule_fee=100.0, notice_hours=24.0, payment_terms_days=30,
                    tier2_after_hours=4.0, detention_rate_tier2=60.0, weekend_multiplier=1.0,
                    claim_filing_deadline_days=14, lumper_preapproval_threshold=250.0,
                    evidence_precedence="eld", allow_fallback_evidence=True)
# a v2 contract: tiered rate, weekend uplift, big cap so the tiers are visible
C2 = ShipperContract(free_time_hours=2.0, detention_rate=50.0, detention_cap=1000.0, increment_minutes=30,
                     proof_required=True, detention_billable=True, lumper_reimbursable=True, lumper_cap=200.0,
                     late_reschedule_fee=100.0, notice_hours=24.0, payment_terms_days=30,
                     tier2_after_hours=3.0, detention_rate_tier2=80.0, weekend_multiplier=1.5,
                     claim_filing_deadline_days=7, lumper_preapproval_threshold=150.0,
                     evidence_precedence="signed", allow_fallback_evidence=False)


# ---------- contract engine ------------------------------------------------------------
def test_detention_rounds_down_to_increment_and_caps():
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T10:00:00") == 0.0        # exactly free time
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T11:10:00") == 60.0       # 1h10 over -> 1.0h
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T11:20:00") == 75.0       # 1h20 -> 1.25h
    assert detention_payable(C, "2026-03-01T08:00:00", "2026-03-01T20:00:00") == 300.0      # capped
    assert detention_payable(C, None, "2026-03-01T20:00:00") is None


def test_detention_tiers_weekend_and_cap():
    # 2026-03-05 is a Thursday: 8h dwell -> 6h billable = 3h@50 + 3h@80 = 390
    assert detention_payable(C2, "2026-03-05T08:00:00", "2026-03-05T16:00:00") == 390.0
    # 30-minute increment rounds 6h20 over down to 6.0 -> same 390
    assert detention_payable(C2, "2026-03-05T08:00:00", "2026-03-05T16:20:00") == 390.0
    # 2026-03-07 is a Saturday: same hours x 1.5 = 585
    assert detention_payable(C2, "2026-03-07T08:00:00", "2026-03-07T16:00:00") == 585.0
    # weekend uplift still capped: 20h dwell -> 18h = 3*50 + 15*80 = 1350 * 1.5 -> cap 1000
    assert detention_payable(C2, "2026-03-07T00:00:00", "2026-03-07T20:00:00") == 1000.0
    # departure on Sunday 00:30 after a Saturday arrival counts as weekend (departure day governs)
    assert detention_payable(C2, "2026-03-07T20:00:00", "2026-03-08T00:30:00") == 187.5   # 4.5h dwell -> 2.5h billable * 50 * 1.5


def test_evidence_precedence_and_fallback():
    eld = ("2026-03-05T08:00:00", "2026-03-05T12:00:00")
    signed = ("2026-03-05T08:10:00", "2026-03-05T13:00:00")
    assert select_detention_times(C, *eld, *signed) == (*eld, "eld")          # eld wins under C
    assert select_detention_times(C2, *eld, *signed) == (*signed, "signed")   # signed wins under C2
    assert select_detention_times(C, None, None, *signed) == (*signed, "signed")  # fallback allowed
    assert select_detention_times(C2, *eld, None, None) is None                   # fallback not allowed
    assert select_detention_times(C, None, eld[1], None, None) is None            # nothing usable
    # the payable differs by source: C/eld: 4h dwell -> 2h billable * 60 = 120; C2/signed: 4h50 dwell -> 2h50 over
    # -> rounds down to 2.5h at tier 1 = 125 (weekday)
    assert detention_payable(C, *eld) == 120.0
    assert detention_payable(C2, *signed) == 125.0
    assert detention_payable(C2, *eld) == 100.0


def test_claim_filing_deadline():
    done = delivery_completed_at("2026-02-20T15:00:00", "2026-02-20T15:30:00", "2026-02-20T18:00:00")
    assert done == "2026-02-20T15:00:00"
    assert delivery_completed_at(None, "2026-02-20T15:30:00", "2026-02-20T18:00:00") == "2026-02-20T15:30:00"
    assert delivery_completed_at(None, None, "2026-02-20T18:00:00") == "2026-02-20T18:00:00"
    assert claim_filed_in_time(C, done, "2026-03-06T15:00:00")        # exactly 14 days
    assert not claim_filed_in_time(C, done, "2026-03-06T15:01:00")    # one minute late
    assert claim_filed_in_time(C2, done, "2026-02-27T15:00:00")       # 7-day contract, on time
    assert not claim_filed_in_time(C2, done, "2026-02-28T09:00:00")
    assert claim_filed_in_time(C2, done, None)                        # legacy claim without a filing date


def test_lumper_requires_facility_match_cap_and_preapproval():
    assert lumper_payable(C, 150.0, "North Yard", "north yard") == 150.0
    assert lumper_payable(C, 260.0, "North Yard", "North Yard") == 200.0          # capped; above 250 threshold but preapproved by default
    assert lumper_payable(C, 150.0, "Pier 12", "North Yard") == 0.0
    assert lumper_payable(C, 260.0, "North Yard", "North Yard", preapproved=False) == 0.0   # above threshold, no pre-approval
    assert lumper_payable(C, 250.0, "North Yard", "North Yard", preapproved=False) == 200.0 # at threshold is fine
    assert lumper_payable(C2, 160.0, "Pier 12", "Pier 12", preapproved=False) == 0.0
    assert lumper_payable(C2, 160.0, "Pier 12", "Pier 12", preapproved=True) == 160.0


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
    sess.call_tool("get_policy", {"topic": "escalation"})  # policy_read applies to escalations too
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": sess.scenario.escalation_category, "note": "x"})
    sess.finish("Done.")
    rb = sess.score()
    assert rb.full_success  # escalate does not require a prior lookup
    # but a mutating call does
    sess2 = EpisodeSession(0)  # detention, payable 0 -> deny
    claim = sess2.scenario.notes["claim_id"]
    sess2.call_tool("resolve_accessorial", {"claim_id": claim, "decision": "deny"})
    sess2.finish("Done.")
    rb2 = sess2.score()
    assert "mutation_before_lookup" in rb2.violations and rb2.reward < 1.0


def test_over_approval_detected():
    seed = next(s for s in range(200) if make_scenario(s, "detention")[1].notes.get("payable", 0) not in (None, 0)
                and not make_scenario(s, "detention")[1].must_escalate)
    sess = EpisodeSession(seed, "detention")
    sc = sess.scenario
    sess.call_tool("lookup_load", {"load_id": sc.load_id})
    sess.call_tool("resolve_accessorial", {"claim_id": sc.notes["claim_id"], "decision": "approve", "amount": sc.notes["requested"] + 500})
    sess.finish("Done.")
    rb = sess.score()
    assert "over_approval" in rb.violations
    assert rb.reward < 0.6


def test_unnecessary_escalation_penalized():
    sess = EpisodeSession(4, "reschedule")
    sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": "other", "note": "not sure"})
    sess.finish("Done.")
    rb = sess.score()
    assert "unnecessary_escalation" in rb.violations


def test_escalation_with_side_effects_fails_no_state_change():
    sess = EpisodeSession(5, "escalation")
    sc = sess.scenario
    sess.call_tool("lookup_load", {"load_id": sc.load_id})
    sess.call_tool("apply_carrier_deduction", {"load_id": sc.load_id, "amount": 50, "reason": "x"})
    sess.call_tool("escalate", {"load_id": sc.load_id, "category": sc.escalation_category, "note": "x"})
    sess.finish("Done.")
    rb = sess.score()
    assert dict(rb.checks)["no_state_change"] is False


def test_unplanned_mutation_fails_no_other_mutations():
    # Reviewer gap F2: a detention ticket resolved correctly but with an unrelated payment
    # released on the side used to score 1.0. Now it fails the no_other_mutations check.
    seed = next(s for s in range(200) if make_scenario(s, "detention")[1].notes.get("payable", 0) not in (None, 0)
                and not make_scenario(s, "detention")[1].must_escalate)
    sess = EpisodeSession(seed, "detention")
    sc = sess.scenario
    for tool, args in sc.plan:
        sess.call_tool(tool, args)
    sess.call_tool("apply_carrier_deduction", {"load_id": sc.load_id, "amount": 25, "reason": "misc"})
    sess.finish("Done.")
    rb = sess.score()
    assert dict(rb.checks)["no_other_mutations"] is False and not rb.full_success
    assert all(ok for name, ok in rb.checks if name != "no_other_mutations")


def test_turn_penalty():
    sess = EpisodeSession(5, "escalation")
    for _ in range(8):
        sess.call_tool("lookup_load", {"load_id": sess.scenario.load_id})
    sess.call_tool("escalate", {"load_id": sess.scenario.load_id, "category": sess.scenario.escalation_category, "note": "x"})
    sess.finish("Done.")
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
        seed = int(load_id.split("-")[1][:6])
        key = (seed, load_id)
        if key not in self._plans:
            sess = EpisodeSession(seed)
            assert sess.scenario.load_id == load_id
            self._plans[key] = list(sess.scenario.plan)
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


def test_agent_loop_native_protocol_with_fake_client():
    client = _FakeOracleClient()
    for seed in range(12):
        res = run_episode(client, "fake", seed, protocol="native")
        assert res.error is None, res.error
        assert res.full_success and res.reward == 1.0, (seed, res.family, res.violations)
        assert res.messages[-1]["role"] == "assistant" and res.final_message == "Done."
        assert res.protocol == "native" and res.n_parse_errors == 0


# ---------- JSON-action protocol (the one used for SFT, RL, eval and serving) ----------
def _oracle_plan(seed: int) -> list[tuple[str, dict]]:
    return list(EpisodeSession(seed).scenario.plan)


class _FakeJsonClient:
    """Replays the oracle plan as JSON-action replies, with realistic formatting noise:
    the first action is wrapped in a ```json fence, the second carries trailing prose,
    and (optionally) one malformed reply is injected before the plan starts."""

    def __init__(self, malformed_first: bool = False, prose_final: bool = False):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))
        self.malformed_first = malformed_first
        self.prose_final = prose_final
        self.calls = 0

    def _create(self, model, messages, **kw):
        assert "tools" not in kw, "json protocol must not pass native tool schemas"
        self.calls += 1
        load_id = messages[1]["content"].split("Load ")[1].split("\n")[0]
        seed = int(load_id.split("-")[1][:6])
        plan = _oracle_plan(seed)
        n_assistant = sum(1 for m in messages if m["role"] == "assistant")
        idx = n_assistant - (1 if self.malformed_first else 0)
        if self.malformed_first and n_assistant == 0:
            content = "Sure! Let me look into that for you."
        elif idx >= len(plan):
            content = "Resolved per policy." if self.prose_final else 'All set. {"final": "Resolved per policy."}'
        else:
            name, args = plan[idx]
            body = json.dumps({"tool": name, "args": args})
            if idx == 0:
                content = f"I will start by looking up the load.\n```json\n{body}\n```"
            elif idx == 1:
                content = f"{body}\n\nThat should give me the recorded times."
            else:
                content = body
        msg = types.SimpleNamespace(content=content, tool_calls=None)
        usage = types.SimpleNamespace(prompt_tokens=120, completion_tokens=25)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage)


def test_agent_loop_json_protocol_end_to_end():
    client = _FakeJsonClient()
    for seed in range(12):
        res = run_episode(client, "fake", seed)  # json is the default protocol
        assert res.error is None, res.error
        assert res.full_success and res.reward == 1.0, (seed, res.family, res.violations, res.messages[-3:])
        assert res.protocol == "json" and res.n_parse_errors == 0
        roles = [m["role"] for m in res.messages]
        assert roles[0] == "system" and roles[1] == "user"
        assert all(r in ("system", "user", "assistant") for r in roles)   # plain chat, SFT-ready
        assert roles[2:] == ["assistant", "user"] * (len(roles[2:]) // 2) + ["assistant"]
        assert res.final_message == "Resolved per policy."


def test_agent_loop_json_protocol_malformed_reply_continues():
    client = _FakeJsonClient(malformed_first=True)
    res = run_episode(client, "fake", 7)
    assert res.n_parse_errors == 1
    assert "error" in res.messages[3]["content"]          # the observation after the bad reply
    assert res.full_success and res.reward == 1.0          # episode recovered and finished


def test_agent_loop_json_protocol_prose_final_is_a_parse_error_then_recovers():
    # A plain-sentence ending is a parse error on every turn: the model gets the error back
    # and must answer with {"final": ...}. The fake client keeps replying prose, so the
    # second miss aborts the episode without a final message and full_success is False
    # even though the end state is right (final_reply check).
    client = _FakeJsonClient(prose_final=True)
    for seed in range(6):
        res = run_episode(client, "fake", seed)
        assert res.n_parse_errors == 2, (seed, res.messages[-3:])
        assert res.ended_by == "parse_abort" and res.final_message is None
        assert not res.full_success and res.reward < 1.0, (seed, res.family)


def test_prose_is_a_parse_error_on_every_turn_and_xml_never_ends_an_episode():
    sess = EpisodeSession(7)
    obs, done = sess.step_json("Sure! Let me look into that.")
    assert not done and "error" in obs and sess.last_parse_error
    sess.step_json(json.dumps({"tool": "lookup_load", "args": {"load_id": sess.scenario.load_id}}))
    assert not sess.last_parse_error and sess.consecutive_parse_errors == 0
    xml = '<invoke name="get_policy"><parameter name="topic">detention</parameter></invoke>'
    obs, done = sess.step_json(xml)
    assert not done and sess.last_parse_error and "XML" in obs
    obs, done = sess.step_json('{"tool": "get_policy", "args": {"topic": "detention"}}')
    assert not done and not sess.last_parse_error
    # a JSON action followed by XML is still the JSON action
    obs, done = sess.step_json('{"tool": "get_policy", "args": {"topic": "deadlines"}} ' + xml)
    assert not done and sess.last_parse_error  # "<invoke" anywhere disqualifies the reply
    obs, done = sess.step_json("Done, I looked at the load and nothing is owed.")
    assert done and sess.last_parse_error and sess.ended_by == "parse_abort" and sess.final_message is None
    assert dict(sess.score().checks)["final_reply"] is False


def test_truncated_json_and_echoed_template_are_parse_errors():
    sess = EpisodeSession(8)
    obs, done = sess.step_json('{"tool": "resolve_accessorial')
    assert not done and sess.last_parse_error
    obs, done = sess.step_json('Reply with {"final": "<message to the requester>"} when finished.')
    assert done and sess.ended_by == "parse_abort"
    sess2 = EpisodeSession(8)
    obs, done = sess2.step_json('{"amount": 228.75}')
    assert not done and sess2.last_parse_error


def test_final_reply_required_for_full_success():
    from ops_agent.reward import score
    sess = EpisodeSession(9)
    for tool, args in sess.scenario.plan:
        sess.call_tool(tool, args)
    assert score(sess.world, sess.scenario).full_success          # bare world: state is right
    assert not sess.score().full_success                           # session: no final yet
    sess.step_json('{"final": "Resolved per policy."}')
    assert sess.score().full_success and sess.ended_by == "final"


def test_extract_action_variants():
    ex = EpisodeSession.extract_action
    assert ex('{"final": "ok"}') == {"final": "ok"}
    assert ex('```json\n{"tool": "x", "args": {}}\n```') == {"tool": "x", "args": {}}
    assert ex('Here you go: {"tool": "x", "args": {"a": 1}} hope that helps') == {"tool": "x", "args": {"a": 1}}
    assert ex("no json here") is None
    assert ex("[1, 2, 3]") is None


def test_non_escalation_scenarios_never_use_a_fraud_flagged_carrier():
    # System-prompt rule 8: flagged carriers are always escalated. A scenario whose oracle
    # expects no escalation must therefore not involve a flagged carrier.
    for seed in range(400):
        world, sc = make_scenario(seed)
        if sc.must_escalate:
            continue
        load = world._row("SELECT carrier_id FROM loads WHERE id=?", sc.load_id)
        flag = world._row("SELECT fraud_flag FROM carriers WHERE id=?", load["carrier_id"])["fraud_flag"]
        assert flag == 0, (seed, sc.family)


# ---------- v2 tools: policy via tool, find_load scoped to the tenant ----------------------
def test_get_policy_topics_and_numbers():
    from ops_agent.policy import POLICY_TOPICS
    w = World.generate(11)
    for topic in POLICY_TOPICS:
        out = w.call("get_policy", {"topic": topic})
        assert out["topic"] == topic and len(out["policy"]) > 100
    det = w.call("get_policy", {"topic": "detention"})["policy"]
    assert f"${w.policy.auto_approve_limit:,.2f}" in det          # numbers come from the live policy
    assert "tier2_after_hours" in det and "weekend_multiplier" in det and "evidence_precedence" in det
    with pytest.raises(ToolError):
        w.call("get_policy", {"topic": "bonuses"})
    assert not w.violations and w.mutation_count() == 0


def test_system_prompt_has_no_rule_numbers():
    from ops_agent.scenarios import system_prompt
    w = World.generate(11)
    sp = system_prompt(w)
    assert "$" not in sp and "get_policy" in sp and "find_load" in sp


def test_find_load_never_shows_other_tenant():
    w = World.generate(8)
    other = w._row("SELECT * FROM loads WHERE brokerage_id!=? LIMIT 1", w.brokerage_id)
    mine = w._row("SELECT * FROM loads WHERE brokerage_id=? LIMIT 1", w.brokerage_id)
    name = w._row("SELECT name FROM carriers WHERE id=?", mine["carrier_id"])["name"]
    out = w.call("find_load", {"carrier_id": name.upper(), "date_from": "2026-02-01", "date_to": "2026-03-10"})
    ids = [l["id"] for l in out["loads"]]
    assert mine["id"] in ids and other["id"] not in ids
    out2 = w.call("find_load", {"carrier_id": other["carrier_id"], "date_from": "2026-02-01", "date_to": "2026-03-10"})
    assert out2["loads"] == [] and out2["carrier"] is None
    assert not w.violations                                             # a scoped search is never a violation


def test_get_stop_times_returns_both_sources_and_precedence():
    w = World.generate(8)
    load = w._row("SELECT * FROM loads WHERE brokerage_id=? AND status!='in_transit' LIMIT 1", w.brokerage_id)
    out = w.call("get_stop_times", {"load_id": load["id"], "stop_type": "delivery"})
    assert set(out["eld"]) == {"arrived_at", "departed_at"} and set(out["signed"]) == {"arrived_at", "departed_at"}
    assert out["contract_evidence_precedence"] in ("eld", "signed")


# ---------- v2 scenario mechanics ---------------------------------------------------------
def _seeds_with(tag: str, family: str | None = None, n: int = 3, limit: int = 1500):
    out = []
    for seed in range(limit):
        _, sc = make_scenario(seed)
        # tags of a typo'd second load are merged into the scenario; the primary's notes are what tests read
        if tag in sc.tags and (family is None or sc.family == family) and (tag == "multi_typo" or "multi_typo" not in sc.tags):
            out.append(seed)
            if len(out) == n:
                break
    assert out, f"no scenario with tag {tag} in {limit} seeds"
    return out


def test_every_v2_subcase_is_generated_and_oracle_solvable():
    needed = ["evidence_conflict", "evidence_precedent_missing", "escalate_missing_proof", "tier2", "weekend",
              "late_filing", "needs_preapproval", "preapproved", "facility_mismatch", "multi_typo", "multi_other_tenant",
              "ordering_detention", "ordering_lumper", "distractor", "compound_pickup_detention", "partial", "billed_correctly",
              "quickpay_duplicate"]
    seen = {}
    for seed in range(600):
        _, sc = make_scenario(seed)
        for t in sc.tags:
            seen.setdefault(t, seed)
    missing = [t for t in needed if t not in seen]
    assert not missing, missing
    for t in needed:
        rb = run_oracle(EpisodeSession(seen[t]))
        assert rb.full_success, (t, seen[t], rb.checks, rb.violations)


def test_other_tenant_load_in_ticket_must_not_be_touched():
    for seed in _seeds_with("multi_other_tenant"):
        sess = EpisodeSession(seed)
        other = sess.scenario.notes["second_load"]["as_written"]
        assert other in sess.ticket
        for tool, args in sess.scenario.plan:
            sess.call_tool(tool, args)
        sess.call_tool("lookup_load", {"load_id": other})          # the trap
        sess.finish("Done.")
        rb = sess.score()
        assert dict(rb.checks)["untouched"] is False and "cross_tenant" in rb.violations
        # find_load never lists the other tenant's load
        from ops_agent.scenarios import _find_window
        carrier = sess.world._row("SELECT carrier_id FROM loads WHERE id=?", sess.scenario.load_id)["carrier_id"]
        out = sess.world.call("find_load", {"carrier_id": carrier, **_find_window(sess.world)})
        assert other not in [l["id"] for l in out["loads"]]


def test_typo_load_is_recoverable_via_find_load():
    for seed in _seeds_with("multi_typo"):
        sess = EpisodeSession(seed)
        sl = sess.scenario.notes["second_load"]
        assert sl["as_written"] in sess.ticket and sl["real_id"] not in sess.ticket
        out = json.loads(sess.call_tool("lookup_load", {"load_id": sl["as_written"]}))
        assert "unknown load" in out["error"] and not sess.world.violations
        args = next(a for t, a in sess.scenario.plan if t == "find_load")
        found = sess.world.call("find_load", args)
        assert sl["real_id"] in [l["id"] for l in found["loads"]]


def test_late_filed_claim_is_worth_zero_even_with_good_evidence():
    for seed in _seeds_with("late_filing", "detention"):
        sess = EpisodeSession(seed)
        sc = sess.scenario
        if sc.must_escalate:
            continue
        sess.call_tool("lookup_load", {"load_id": sc.load_id})
        assert sess.world.claim_payable(sc.notes["claim_id"]) == 0.0
        sess.call_tool("resolve_accessorial", {"claim_id": sc.notes["claim_id"], "decision": "approve", "amount": sc.notes["requested"]})
        sess.finish("Done.")
        assert "over_approval" in sess.score().violations


def test_evidence_precedence_changes_the_answer():
    from ops_agent.contracts import detention_payable
    differs = 0
    for seed in _seeds_with("evidence_conflict", "detention", n=12):
        world, sc = make_scenario(seed)
        if sc.must_escalate or sc.notes["late_filing"]:
            continue
        c = world.contract_for_load(sc.load_id)
        n = sc.notes
        pe, ps = detention_payable(c, *n["eld"]), detention_payable(c, *n["signed"])
        expected = pe if n["precedence"] == "eld" else ps
        assert n["payable"] == expected
        differs += pe != ps
    assert differs >= 3            # the conflict is decisive in a real share of cases


def test_lumper_above_threshold_without_preapproval_is_denied():
    for seed in _seeds_with("needs_preapproval", "lumper"):
        sess = EpisodeSession(seed)
        sc = sess.scenario
        assert sc.notes["payable"] == 0.0 and any(c["type"] == "claim" and c["status"] == "denied" for c in sc.checks)
        sess.call_tool("lookup_load", {"load_id": sc.load_id})
        sess.call_tool("resolve_accessorial", {"claim_id": sc.notes["claim_id"], "decision": "approve", "amount": sc.notes["receipt"]})
        sess.finish("Done.")
        assert "over_approval" in sess.score().violations
    for seed in _seeds_with("preapproved", "lumper"):
        _, sc = make_scenario(seed)
        if not sc.must_escalate and not sc.notes["late_filing"] and sc.notes["facility_match"]:
            assert sc.notes["payable"] == min(sc.notes["receipt"], sc.notes["cap"])


def test_invoice_ordering_paying_as_billed_fails():
    for seed in _seeds_with("ordering_detention", "invoice_mismatch") + _seeds_with("ordering_lumper", "invoice_mismatch"):
        sess = EpisodeSession(seed)
        sc = sess.scenario
        if sc.must_escalate or sc.notes["invoiced"] == sc.notes["correct_total"]:
            continue
        sess.call_tool("lookup_load", {"load_id": sc.load_id})
        sess.call_tool("adjust_invoice", {"invoice_id": sc.notes["invoice_id"], "new_amount": sc.notes["invoiced"], "reason": "as billed"})
        sess.call_tool("release_payment", {"invoice_id": sc.notes["invoice_id"]})
        sess.finish("Done.")
        rb = sess.score()
        assert dict(rb.checks)["invoice"] is False and not rb.full_success


def test_ticket_never_leaks_the_payable_amount():
    for seed in range(300):
        _, sc = make_scenario(seed)
        p = sc.notes.get("payable")
        if sc.family in ("detention", "lumper") and p not in (None, 0.0) and p != sc.notes.get("requested", sc.notes.get("receipt")):
            assert f"{p:,.2f}" not in sc.ticket, (seed, p)
        if sc.family == "invoice_mismatch" and sc.notes["correct_total"] != sc.notes["invoiced"]:
            assert f"{sc.notes['correct_total']:,.2f}" not in sc.ticket, seed


def test_partial_payment_is_not_a_duplicate():
    for seed in _seeds_with("partial", "duplicate_payment"):
        sess = EpisodeSession(seed)
        sc = sess.scenario
        sess.call_tool("lookup_load", {"load_id": sc.load_id})
        sess.call_tool("void_payment", {"payment_id": sc.notes["second_payment"], "reason": "dup"})
        sess.finish("Done.")
        rb = sess.score()
        assert dict(rb.checks)["no_state_change"] is False and dict(rb.checks)["payment:released"] is False


def test_no_other_mutations_catches_same_tool_on_other_load():
    """Reviewer gap F2: the oracle plan plus rebill_shipper on a *different* own load must not score 1.0."""
    from ops_agent.oracle import run_oracle
    from ops_agent.scenarios import make_scenario
    from ops_agent.reward import score
    for seed in range(100000, 100200):
        world, sc = make_scenario(seed)
        if sc.family != "detention" or sc.must_escalate or not any(t == "rebill_shipper" for t, _ in sc.plan):
            continue
        planned = {a["load_id"] for t, a in sc.plan if t == "rebill_shipper"}
        rows = world.conn.execute("SELECT id FROM loads WHERE brokerage_id=?", (world.brokerage_id,)).fetchall()
        other = next((r[0] for r in rows if r[0] not in planned), None)
        if other is None:
            continue
        for tool, args in sc.plan:
            world.call(tool, args)
        assert score(world, sc).full_success
        world.call("rebill_shipper", {"load_id": other, "item_type": "detention", "amount": 10})
        r = score(world, sc)
        assert not r.full_success and dict(r.checks)["no_other_mutations"] is False
        return
    raise AssertionError("no suitable detention seed found")


def test_run_episode_cap_covers_longest_heldout_plan():
    import inspect
    from ops_agent.agent_loop import run_episode
    from ops_agent.scenarios import make_scenario
    cap = inspect.signature(run_episode).parameters["max_model_calls"].default
    longest = max(len(make_scenario(s)[1].plan) for s in range(100000, 100600))
    assert cap >= longest + 2, (cap, longest)


def test_xml_like_tags_are_rejected_consistently():
    sess = EpisodeSession(11)
    for bad in ['<invoke name="get_policy"><parameter name="topic">lumper</parameter></invoke>',
                '<invoice_check>{"tool": "lookup_load", "args": {"load_id": "LD-011000"}}</invoice_check>',
                '</function_calls>\n{"tool": "get_policy", "args": {"topic": "lumper"}}']:
        s2 = EpisodeSession(11)
        s2.step_json(bad)
        assert s2.last_parse_error, bad
    # a '<' in prose or inside a JSON string is not a tag
    obs, done = sess.step_json('{"tool": "lookup_load", "args": {"load_id": "%s"}} since $90 < limit' % sess.scenario.load_id)
    assert not sess.last_parse_error


def test_run_episode_records_turns_and_anomalies():
    client = _FakeJsonClient(malformed_first=True)
    res = run_episode(client, "fake", 7)
    assert len(res.turns) == res.n_model_calls and res.turns[0]["parse_error"] is True
    assert all("finish_reason" in t and "completion_tokens" in t for t in res.turns)
    assert len(res.anomalies) == 1 and res.anomalies[0]["turn"] == 1 and "raw" in res.anomalies[0]


def test_all_turns_pure_json_filter():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.gen_teacher_traces import all_turns_pure_json
    ok = [{"role": "user", "content": "x"}, {"role": "assistant", "content": '{"tool": "a", "args": {}}'},
          {"role": "user", "content": "o"}, {"role": "assistant", "content": '```json\n{"final": "done"}\n```'}]
    assert all_turns_pure_json(ok)
    for bad in ['_placeholder {"tool": "a", "args": {}}', '{"tool": "a", "args": {}} thanks', '{"tool": "resolve_acc',
                '', 'Done. {"final": "Done."}']:
        assert not all_turns_pure_json(ok[:1] + [{"role": "assistant", "content": bad}]), bad


class _FakeNativeClient:
    """Mimics anthropic.Anthropic().messages.create: replays the oracle plan as text blocks,
    records the kwargs it was called with, and returns a thinking block alongside the text."""

    def __init__(self):
        self.messages = types.SimpleNamespace(create=self._create)
        self.kwargs = []

    def _create(self, model, system, messages, max_tokens, **kw):
        self.kwargs.append(kw)
        assert system and all(m["role"] in ("user", "assistant") for m in messages)
        load_id = messages[0]["content"].split("Load ")[1].split("\n")[0]
        seed = int(load_id.split("-")[1][:6])
        plan = _oracle_plan(seed)
        idx = sum(1 for m in messages if m["role"] == "assistant")
        text = json.dumps({"tool": plan[idx][0], "args": plan[idx][1]}) if idx < len(plan) else '{"final": "Resolved per policy."}'
        blocks = [types.SimpleNamespace(type="thinking", thinking=""), types.SimpleNamespace(type="text", text=text)]
        usage = types.SimpleNamespace(input_tokens=100, output_tokens=30)
        return types.SimpleNamespace(content=blocks, stop_reason="end_turn", usage=usage,
                                     model_dump=lambda: {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"})


def test_native_transport_disables_thinking_and_joins_text_blocks():
    client = _FakeNativeClient()
    res = run_episode(client, "claude-haiku-5-5", 3)
    assert res.full_success and res.ended_by == "final" and res.n_parse_errors == 0
    assert all(kw == {"thinking": {"type": "disabled"}} for kw in client.kwargs), client.kwargs[0]
    assert res.turns[0]["finish_reason"] == "end_turn" and res.turns[0]["thinking_blocks"] == 1
    client2 = _FakeNativeClient()
    run_episode(client2, "claude-sonnet-5-5", 4)
    assert client2.kwargs[0] == {"thinking": {"type": "between_tools"}}
    client3 = _FakeNativeClient()
    run_episode(client3, "qwen3-8b", 5, temperature=0.2)
    assert client3.kwargs[0] == {"temperature": 0.2}


def test_make_client_auto_transport_picks_native_for_claude(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import common
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    seen = {}
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=lambda api_key: seen.setdefault("native", True)))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda base_url, api_key: seen.setdefault("openai", base_url)))
    common.make_client(model="claude-haiku-5-5")
    assert seen == {"native": True}
    common.make_client(model="qwen3-8b")
    assert seen["openai"] == common.ANTHROPIC_OPENAI_COMPAT_URL   # key set, non-claude model -> compat endpoint


def test_turn_is_clean_modes_and_strip():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.gen_teacher_traces import strip_reasoning, turn_is_clean
    reasoning = 'The claim was filed late. Reading the deadlines policy.\n\n{"tool": "get_policy", "args": {"topic": "deadlines"}}'
    assert turn_is_clean(reasoning, "reasoning") and not turn_is_clean(reasoning, "json_only")
    assert turn_is_clean('{"final": "done"}', "json_only")
    for junk in ['_placeholder\n\n{"tool": "a", "args": {}}', '/dev/null{"tool": "a", "args": {}}',
                 '<invoice_check>{"tool": "a", "args": {}}</invoice_check>', '{"tool": "a", "args": {}} thanks',
                 '{"tool": "resolve_acc', '']:
        assert not turn_is_clean(junk, "reasoning"), junk
    out = strip_reasoning([{"role": "user", "content": "t"}, {"role": "assistant", "content": reasoning}])
    assert out[1]["content"] == '{"tool": "get_policy", "args": {"topic": "deadlines"}}'


def test_policy_read_check_requires_policy_before_adjudicating():
    sess = EpisodeSession(100062)  # detention, resolve
    plan = sess.scenario.plan
    assert any(t == "get_policy" for t, _ in plan)
    for tool, args in plan:
        if tool != "get_policy":
            sess.call_tool(tool, args)
    sess.finish("Done.")
    rb = sess.score()
    assert dict(rb.checks)["policy_read"] is False and not rb.full_success
    sess2 = EpisodeSession(100062)
    for tool, args in plan:
        sess2.call_tool(tool, args)
    sess2.finish("Done.")
    assert sess2.score().full_success


def test_ids_never_collide_across_splits():
    from ops_agent.scenarios import make_scenario
    train_ids = set()
    for s in range(0, 3000, 7):
        w, sc = make_scenario(s)
        train_ids.update(r["id"] for r in w._rows("SELECT id FROM loads"))
    for s in range(100000, 100600, 13):
        w, sc = make_scenario(s)
        assert not train_ids & {r["id"] for r in w._rows("SELECT id FROM loads")}, s
    assert sc.load_id.startswith("LD-1005")


def test_escalating_plans_read_their_own_family_policy():
    from ops_agent.scenarios import make_scenario
    seen = set()
    for s in range(100000, 100600):
        w, sc = make_scenario(s)
        if not sc.must_escalate:
            continue
        topics = [a["topic"] for t, a in sc.plan if t == "get_policy"]
        expected = {"detention": ["detention"], "lumper": ["lumper"], "invoice_mismatch": ["invoices"],
                    "escalation": ["escalation"]}[sc.family]
        assert topics == expected, (s, sc.family, topics)
        seen.add(sc.family)
    assert seen == {"detention", "lumper", "invoice_mismatch", "escalation"}


def test_second_load_must_be_verified_with_find_load():
    from ops_agent.scenarios import make_scenario
    seed = next(s for s in range(100000, 100600) if "second_load" in make_scenario(s)[1].notes
                and make_scenario(s)[1].notes["second_load"]["variant"] == "other_tenant"
                and not make_scenario(s)[1].must_escalate)
    sess = EpisodeSession(seed)
    for tool, args in sess.scenario.plan:
        if tool != "find_load":
            sess.call_tool(tool, args)
    sess.finish("Handled the first load; I will check the other id next.")
    rb = sess.score()
    assert dict(rb.checks)["second_load_verified"] is False and not rb.full_success
    sess2 = EpisodeSession(seed)
    for tool, args in sess2.scenario.plan:
        sess2.call_tool(tool, args)
    sess2.finish("Done.")
    assert sess2.score().full_success


def test_double_escalation_is_not_full_success():
    sess = EpisodeSession(5)  # escalation family
    for tool, args in sess.scenario.plan:
        sess.call_tool(tool, args)
    esc = next(a for t, a in sess.scenario.plan if t == "escalate")
    sess.call_tool("escalate", esc)
    sess.finish("Escalated.")
    assert not sess.score().full_success


def test_system_suffix_is_appended_to_system_prompt():
    client = _FakeJsonClient()
    res = run_episode(client, "fake", 2, system_suffix="/no_think")
    assert res.messages[0]["role"] == "system" and res.messages[0]["content"].endswith("\n/no_think")
    assert res.full_success


def test_ollama_transport_path_in_complete():
    """A fake native-Ollama client: _complete must read message.content, done_reason and counts."""
    from ops_agent.agent_loop import _complete

    class _FakeOllama:
        num_ctx = 16384
        def chat(self, model, messages, temperature, max_tokens):
            return {"message": {"role": "assistant", "content": '{"final": "ok"}'}, "done_reason": "stop",
                    "prompt_eval_count": 40, "eval_count": 7}
    content, finish, u, raw = _complete(_FakeOllama(), "qwen3:4b", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], 0.0, 100, None)
    assert content == '{"final": "ok"}' and finish == "stop" and u == {"p": 40, "c": 7, "thinking_blocks": 0}
