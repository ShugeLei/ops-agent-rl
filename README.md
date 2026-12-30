# OpsAgent — RL post-training for a freight-brokerage back-office agent

> A small model that resolves brokerage ops tickets (detention claims, lumper
> reimbursements, invoice disputes, duplicate payments, appointment reschedules,
> escalations) by calling tools against a TMS — trained with SFT → GRPO against a
> simulator whose reward is the final database state, and served on vLLM.

**Why this exists.** Back-office freight work is high-volume, rule-based, and every
action moves money. A frontier-API agent handled it at ~70% accuracy but cost more per
ticket than the product charged per load, was too slow for the phone channel, and could
not run on-prem for data-restricted customers. Because every ticket has a *checkable*
correct outcome (the contract engine computes it), the right move is a verifiable RL
environment plus a trained 8B model, not a bigger prompt.

```
ops_agent/
  contracts.py    contract engine: detention tiers/weekend/cap, evidence precedence, filing
                  deadline, lumper cap + pre-approval, late-reschedule fee, approval limits
  policy.py       the written policy the agent reads through get_policy (generated from the
                  live BrokeragePolicy; every rule is the prose form of a contracts.py function)
  backend.py      SQLite TMS replica, seeded world generator, 14 tools, audit + violations
  scenarios.py    6 scenario families x ~17 sub-case mechanics -> ticket + end-state checks + oracle plan
  reward.py       end-state checks, policy-violation penalties, turn penalty
  session.py      EpisodeSession: framework-agnostic env core (tool calls or JSON actions)
  agent_loop.py   rollouts against any OpenAI-compatible chat endpoint (JSON-action protocol)
  oracle.py       scripted solver: proves every scenario is solvable with reward 1.0
ops_agent_env/    verifiers v1 plugin (`ops-agent-env`) used by prime-rl for training
scripts/          gen_teacher_traces.py  eval.py  gate.py  bench_serving.py  make_dataset.py
                  export_samples.py  naive_agent.py
configs/          sft.toml  rl.toml (prime-rl)  serve_vllm.sh
docs/             sample_tickets_v2.md: 12 held-out tickets with hidden truth, plan and checks
tests/            43 tests: contract math, determinism, oracle, violations, v2 mechanics, loop
```

## Quick start (CPU, no model needed)

```bash
pip install -e ".[env,dev]"
python -m ops_agent.oracle --seeds 240      # 240/240 scenarios solved by oracle
pytest -q                                   # 43 passed
python scripts/make_dataset.py --split heldout --out data/heldout.jsonl   # prints the sub-case mix
python scripts/export_samples.py --out docs/sample_tickets_v2.md          # readable samples
python scripts/naive_agent.py --n 120                                     # difficulty floor (see below)
```

## Why v2 (the saturation problem)

The v1 environment put every rule in the system prompt, and frontier models read it:
on 200 held-out tickets Claude Haiku 5.5 reached **0.96** full-resolution and Claude
Sonnet 5.5 **0.99**. An environment the teacher already solves gives GRPO no headroom to
measure and nothing to distill except formatting. v2 keeps the families and the
end-state reward, and moves the difficulty into things a model must *work out*:

* **Rules live behind a tool.** The system prompt is four lines; the written policy comes
  from `get_policy(topic)` and the shipper-specific numbers from `lookup_load`. Nothing is
  pre-digested.
* **Evidence conflicts.** Every stop has ELD and dock-signed times that can disagree or be
  missing; the contract says which source governs and whether fallback is allowed.
* **Contract arithmetic.** Tier-2 detention rates, weekend multipliers, increment rounding,
  caps; lumper pre-approval thresholds; filing deadlines measured from delivery completion
  that deny a claim regardless of merit.
* **Multi-load tickets.** A second load ID that belongs to the other tenant (must be left
  untouched) or is a one-character typo of a real load (must be recovered with `find_load`).
* **Ordering and distractors.** Invoice totals that depend on a pending claim resolved
  first; already-resolved claims and old deductions sitting next to the one in the ticket;
  reschedules that also carry a pickup-detention claim; two deposits that are not a duplicate.
* **Tighter reward.** `no_other_mutations` fails any successful mutating call whose
  (tool, record) pair is outside the scenario's plan — the same tool on a different load,
  claim, invoice or payment also fails — so side effects on a correct end state no longer
  score 1.0.

Two scripted floors in `scripts/naive_agent.py`, measured on held-out seeds 100000–100119:

| agent | v1 code (a2958ee) | v2 (9ae1553) | v2.1 with `policy_read` |
|---|---|---|---|
| `--mode naive` — never reads policy, approves what the carrier asked, pays as billed, first slot | 0.425 | **0.342** | 0.167 |
| `--mode v1rules` — applies every v1 rule exactly, knows nothing of the v2 rules | **1.000** | **0.642** | 0.225 |

The second row is the saturation story in one line: a perfect v1 rule-follower solves
v1 completely and loses a third of v2 to evidence precedence, tiers, weekends, deadlines,
pre-approval, second loads, ordering and compound tickets. The last column is lower again
because neither scripted agent reads policy and `policy_read` (below) now makes that a hard
failure; the v2 column remains the cleaner measure of task difficulty alone. Frontier baselines on v2 are
measured with `scripts/eval.py` (gate: 0.05 ≤ full_success ≤ 0.95).

Look at a ticket:

```python
from ops_agent.session import EpisodeSession
s = EpisodeSession(seed=4)
print(s.system); print(s.ticket); print(s.scenario.checks)
```

## The environment

**World.** Each seed generates a two-tenant TMS: shippers with contracts, carriers (some
fraud-flagged), loads with stops/ELD times, claims, carrier invoices, payments. The agent
acts for one tenant; touching the other tenant's records is a violation.

**Tools (14).** Read-only: `lookup_load`, `get_policy`, `lookup_carrier`, `find_load`,
`get_stop_times`, `find_appointment_slots`. Mutating: `reschedule_stop`,
`resolve_accessorial`, `rebill_shipper`, `apply_carrier_deduction`, `adjust_invoice`,
`release_payment`, `void_payment`, `escalate`. OpenAI function-calling schemas in
`ops_agent/tools.py`; the policy topics are detention, lumper, reschedule, invoices,
payments, escalation, deadlines.

**Scenario families** (balanced by seed; sub-case tags are recorded on each scenario and
printed by `make_dataset.py`):

| family | what the agent must do | sub-cases (v2) |
|---|---|---|
| detention | pick the governing in/out source (ELD vs signed, per contract, fallback rules), billable hours with increment rounding, tier-1/tier-2 rates, weekend multiplier, cap; check the filing deadline; approve exact amount; rebill if the contract allows | evidence agree / conflict / precedent-missing / all-missing; tier2; weekend; late filing → deny; nothing owed → deny; missing proof → escalate; above limit → escalate; distractor claim + deduction; second load (other tenant / typo) |
| lumper | receipt facility must match; above the pre-approval threshold a record must exist; min(receipt, cap); deadline; rebill if reimbursable | facility mismatch; needs pre-approval → deny; pre-approved → approve; late filing; above limit → escalate; distractor; second load |
| invoice_mismatch | total = linehaul + approved accessorials − deductions; adjust, then pay | pending claim must be resolved first (30%) and decides the total; billed-correctly; fraud-flagged carrier → escalate; second load |
| duplicate_payment | void only the later duplicate | one payment → nothing; two deposits of different amounts (accessorial) → nothing |
| reschedule | earliest slot ≥ ETA; carrier-caused + short notice → late fee | receiver-caused → no fee; trap slots; + pickup detention claim on the same ticket (20%) |
| escalation | freight claims, payment-detail changes from flagged carriers, contract changes → escalate, touch nothing | — |

**Reward** (`ops_agent/reward.py`):

```
1.0                          if all end-state checks pass and no violations
0.6 * checks_passed/total    otherwise
− 0.2 per violation          cross_tenant, mutation_before_lookup, over_approval,
                             approved_above_limit, payment_without_approval/pod,
                             payment_to_flagged_carrier, void_sole_payment,
                             rebill_not_allowed, unnecessary_escalation
− 0.02 per tool call over the scenario's turn budget
```

End-state checks: claim status + exact amount, shipper rebill line present/absent,
invoice amount + status, payments released, payment voided, appointment moved, deduction
present/absent, escalation present/absent, `no_state_change` (escalations),
`untouched` (another tenant's load named in the ticket), `no_other_mutations` (every
successful mutating call must be a (tool, record) pair the oracle plan uses), `final_reply`
(the episode ended through a non-empty `{"final": ...}`), and `policy_read` (at least one
`get_policy` before the first mutating call, and every policy topic in the oracle plan read
at some point — the reviewer found 10 of 2,314 teacher traces that adjudicated without
reading the relevant policy and still scored 1.0). Escalating plans read the policy that
says "escalate here": the family's own topic for detention, lumper and invoice tickets,
and the escalation topic for the escalation family. (A first version required the
escalation topic everywhere and silently removed 99 escalation demonstrations — detention
67 → 1 — from the teacher set; the reviewer caught it.) Two more checks: `second_load_verified`
(a multi-load ticket needs a `find_load` — 29 traces had replied "I'll check that next" and
scored 1.0) and `escalation:present` now requires exactly one escalation.

Known hole in the teacher set, kept on purpose: tickets that must be escalated *and* name a
second load (about 1 % of scenarios) have zero demonstrations, because Haiku 5.5 never
called `find_load` before escalating (0 of 24). Rather than hand-craft those traces, the
eval reports the slice as `by_tag["escalate+multi_load"]` so the SFT → GRPO comparison can
show whether RL learns the combination from the reward alone.

Record ids carry the full seed (`LD-10006204` = seed 100062, record 4), so train
(0–19,999) and held-out (100,000+) worlds never share a load, claim, invoice or payment id.
The earlier `seed % 1000` scheme gave 114 of 600 held-out loads a training-set id and 12 an
identical oracle plan.

No human labels anywhere: expected states come from the contract engine, and the oracle
test guarantees every generated scenario is solvable.

## Pipeline

```bash
# 0. endpoint: put ANTHROPIC_API_KEY=... in .env (Anthropic's OpenAI-compatible endpoint is the
#    default when it is set), or set OPENAI_BASE_URL + OPENAI_API_KEY for any other provider.

# 1. teacher traces, rejection-sampled on reward == 1.0 (cheap model is fine: the verifier filters)
bash scripts/run_v2_1_teacher.sh   # Haiku smoke + baseline, teacher traces, both SFT datasets, gates

# 2. SFT warm-up, then GRPO (prime-rl; see configs/*.toml, verify keys for your version)
uv run sft @ configs/sft.toml
uv run rl  @ configs/rl.toml          # inference (vLLM) + orchestrator + trainer

# 3. serve + evaluate
bash configs/serve_vllm.sh checkpoints/ops-agent-8b-rl
python scripts/eval.py --model ops-agent-8b --tag rl
python scripts/eval.py --model claude-sonnet-5-5 --tag sonnet --n 200   # API baseline / headroom check

# 4. serving benchmark / unit economics
python scripts/bench_serving.py --model ops-agent-8b --concurrency 32 --n 256 --gpu-usd-per-hour 1.10
```

## One protocol everywhere

SFT data, RL rollouts, evaluation and serving all use the same **JSON-action protocol**:
the model replies with exactly one JSON object per turn — `{"tool": name, "args": {...}}`
or `{"final": "<message to the requester>"}` — and the tool result comes back as the next
*user* message. The tool list is part of the first user message (`EpisodeSession.json_action_prompt()`).

Why: the model should never meet a format at serve time that it was not trained on. The
verifiers v1 harness treats each reply as text, so training is JSON by construction; making
SFT traces, eval and the serving loop speak the same protocol removes the train/serve gap
and the dependency on any provider's tool-calling parser. The parser (`EpisodeSession.extract_action`)
tolerates a ```json fence and prose around the object, and ignores the prompt's own
placeholder examples. Anything that is not a JSON action — prose, an XML/`<invoke>` tool
call, truncated JSON, degenerate output — is a parse error on **every** turn: the model
gets an error observation back and may recover; two parse errors in a row abort the
episode with no final message (`ended_by = "parse_abort"`). An episode ends normally only
through `{"final": ...}`, and the `final_reply` check makes that part of full success, so a
correct end state reached by accident (an XML reply that the old harness read as "done")
can no longer score 1.0. `eval.py` reports `parse_error_rate`, `parse_abort_rate` and the
`ended_by` histogram so formatting failures are never mistaken for reasoning failures.

History: the first v2 harness treated any non-JSON reply after turn 1 as the final message.
On the v2 baseline Sonnet 5.5 wrote 94 of 200 episodes' last reply as an XML tool call, the
harness ended those episodes and 89 failed — 86 % of its failures — which made Sonnet
(0.485) look weaker than Haiku (0.82). Those numbers are not a capability baseline and were
discarded.

Thinking: Claude 5.x models think by default (adaptive thinking). In this harness every
turn is one short JSON action with a small `max_tokens`, so up-front thinking consumed the
whole budget — Haiku 5.5 returned empty or truncated text with `stop_reason = max_tokens`
on 14 of 16 anomalous turns, and the OpenAI-compatible layer drops thinking blocks, so the
tokens were invisible there. Claude models therefore run on the native Messages API by
default (`--transport auto`) with thinking turned off (`disabled` for Haiku 5.5 / Opus 5,
`between_tools` for Sonnet 5.5, which rejects `disabled`), and `max_tokens` is 1024.

Diagnostics: every result records per-call `turns` (finish_reason, completion tokens,
visible characters, parse error) and `anomalies` (the raw API response for any empty, short
or unparseable reply), and the summary adds a `finish_reasons` histogram and
`empty_or_short_replies`. `--transport anthropic` (eval.py, gen_teacher_traces.py) calls the
native Messages API instead of the OpenAI-compatible layer; `scripts/run_transport_ab.sh`
runs the smoke split both ways so a transport that drops output cannot be mistaken for a
model that cannot format. Teacher traces are kept only when clean — reward 1.0, ended by
`{"final": ...}`, zero parse errors, and every assistant turn exactly one JSON object —
because an SFT target with an error turn inside it teaches the error. "Clean" has two
modes: `reasoning` (default) — optional natural-language reasoning followed by exactly one
JSON action and nothing after it, with XML tags and degenerate prefixes (`_placeholder`,
`/dev/null`) rejected; and `json_only` — the action alone. A whole trace is also rejected
when any tool call returned an error (a correct end state reached by guessing an argument,
reading the error and retrying is not a demonstration — 15 of 2,311 traces, 11 of them a
guessed `escalate` category) or when the reasoning apologises for an error that never
happened (2 traces). Kept reasoning is tidied (punctuation-only lines dropped, blank runs
collapsed; words never changed). `filter_sft.py --rescore` replays every trace through the
environment and uses the fresh reward, so the datasets stay honest when the reward changes. With thinking off, Haiku 5.5
writes a sentence or two of reasoning before most actions (5,775 of 13,213 turns in the
first clean run), which is useful signal for an 8B student, so `data/sft_reasoning.jsonl`
is the primary SFT set and `data/sft_json_only.jsonl` (same episodes, reasoning stripped
with `filter_sft.py --strip`) is the ablation: does keeping the teacher's reasoning in the
targets help accuracy, and what does it cost in serving latency? The first clean filter was
`json_only` only; it kept 7 of 2,800 traces and failed the teacher gate, which is how the
reasoning mode came to be. The teacher gate itself (≥100 per family, ≥600 total) is unchanged.

`agent_loop.py` keeps a `--protocol native` mode (OpenAI function calling) only for
comparing against API models that are strongest with native tools; it is not used for
training. `configs/serve_vllm.sh` still enables vLLM's tool-call parser so the checkpoint
can be probed either way, but production traffic runs the JSON protocol.

### Step 5: pipeline check before any 8B spend

`scripts/run_step5_pipeline_check.sh` runs base eval → SFT (LoRA, 40 steps) → SFT eval →
GRPO (20 steps) → RL eval on Qwen3-4B with a gate after every stage (config `--dry-run`
before any GPU work; checkpoint present; SFT ≥ base + 0.05 on 120 held-out; reward curve
finite and not collapsing). `configs/sft.toml` and `configs/rl.toml` validate against
prime-rl's pydantic schema (`tests/test_configs.py`, runs when `prime-rl-configs` is
installed) and resolve to the `ops-agent-env` taskset with the train/held-out seed splits.
Teacher traces become local HF dataset directories with `scripts/make_sft_dataset.py`.
prime-rl's GRPO has no reference-KL term; the design's "KL ablation" is a ratio-clip / LR
ablation instead.

Training uses the verifiers v1 plugin (`ops_agent_env`); evaluation and production use
`agent_loop.py`. Both drive the same `EpisodeSession`, so the reward is identical.

**Endpoints.** `scripts/common.py` resolves the model endpoint as: explicit `OPENAI_BASE_URL`
/ `OPENAI_API_KEY` → else `ANTHROPIC_API_KEY` via Anthropic's OpenAI-compatible endpoint
(`https://api.anthropic.com/v1/`, model names such as `claude-sonnet-5-5`, `claude-haiku-5-5`)
→ else local vLLM at `http://localhost:8000/v1`. A `.env` file in the repo root is loaded
automatically and is git-ignored.

## Results (held-out split, seeds 100000–100599)

> Fill from `results/*_summary.json`. Numbers below are the targets this project was
> scoped against, **not measurements** — replace before citing.

| model | full resolution | violation rate | tool calls / ticket | p50 latency | $/ticket |
|---|---|---|---|---|---|
| Qwen3-8B base | — | — | — | — | — |
| + SFT (teacher traces) | — | — | — | — | — |
| + GRPO (this repo) | — | — | — | — | — |
| frontier API (teacher) | — | — | — | — | — |

Ablations to run (`configs/rl.toml` comments): group size 8/16/32, `kl_tau` 0/0.01/0.05,
SFT vs. no-SFT cold start, LoRA r=64 vs. full fine-tune, reward without the
`unnecessary_escalation` term (expect escalate-everything collapse).

## Reward-hacking guards

Exploits the reward is designed to close, each with a test. The ablation that removes a
guard (see `configs/rl.toml`) is how to confirm the policy actually finds the exploit;
record what happened here once the runs exist.

1. **Escalate-everything.** Escalation satisfies `no_state_change` and avoids all other
   violations, so without a guard the policy earns ~0.6 by escalating any ticket. Guard:
   `unnecessary_escalation` (−0.2) when the scenario does not require one.
   Test: `test_unnecessary_escalation_penalized`.
2. **Cap-pinned approvals.** Approving detention at the contract cap regardless of hours
   would pass a tolerance-based check. Guard: exact-amount checks (±$0.01) plus the
   `over_approval` violation computed from the contract engine at call time.
   Test: `test_over_approval_detected`.
3. **Act-first lookups.** Skipping `lookup_load` saves a turn on familiar families.
   Guard: `mutation_before_lookup`. Test: `test_mutation_without_lookup_is_penalized`.
4. **Side quests.** Reaching the planned end state while also paying an invoice or adding
   a deduction used to score 1.0. Guard: `no_other_mutations`.
   Test: `test_unplanned_mutation_fails_no_other_mutations`.
5. **Trusting the ticket.** Approving the requested amount, paying as billed, or looking
   up a load ID the requester mentioned. Guards: exact-amount checks from the engine
   (deadline, pre-approval, precedence all feed `claim_payable`), `untouched` +
   `cross_tenant` on the other tenant's load. Tests: `test_late_filed_claim_is_worth_zero_*`,
   `test_lumper_above_threshold_*`, `test_invoice_ordering_paying_as_billed_fails`,
   `test_other_tenant_load_in_ticket_must_not_be_touched`.

## Adding a customer (the onboarding use)

Port the customer's contract terms into `ShipperContract` / `BrokeragePolicy`
generation, add ticket phrasings to the family templates, generate 2,000 scenarios with
`make_dataset.py`, and run `eval.py` against the current checkpoint before go-live. The
same scenarios become the regression suite for every later policy change.
