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
  contracts.py    contract engine: detention, lumper, late-reschedule fee, approval limits
  backend.py      SQLite TMS replica, seeded world generator, 12 tools, audit + violations
  scenarios.py    6 scenario families -> ticket text + expected end-state checks + oracle plan
  reward.py       end-state checks, policy-violation penalties, turn penalty
  session.py      EpisodeSession: framework-agnostic env core (tool calls or JSON actions)
  agent_loop.py   rollouts against any OpenAI-compatible chat endpoint (JSON-action protocol)
  oracle.py       scripted solver: proves every scenario is solvable with reward 1.0
ops_agent_env/    verifiers v1 plugin (`ops-agent-env`) used by prime-rl for training
scripts/          gen_teacher_traces.py  eval.py  bench_serving.py  make_dataset.py
configs/          sft.toml  rl.toml (prime-rl)  serve_vllm.sh
tests/            20 tests: contract math, determinism, oracle, violations, loop
```

## Quick start (CPU, no model needed)

```bash
pip install -e ".[env,dev]"
python -m ops_agent.oracle --seeds 120      # 120/120 scenarios solved by oracle
pytest -q                                   # 20 passed
python scripts/make_dataset.py --split heldout --out data/heldout.jsonl
```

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

**Tools (12).** `lookup_load`, `lookup_carrier`, `get_stop_times`,
`find_appointment_slots`, `reschedule_stop`, `resolve_accessorial`, `rebill_shipper`,
`apply_carrier_deduction`, `adjust_invoice`, `release_payment`, `void_payment`,
`escalate`. OpenAI function-calling schemas in `ops_agent/tools.py`.

**Scenario families** (balanced by seed; sub-cases make each family non-trivial):

| family | what the agent must do | sub-cases |
|---|---|---|
| detention | compute payable from ELD times, free time, increment rounding, cap; approve exact amount; rebill shipper if contract allows | no detention owed → deny; times missing → escalate `missing_proof`; above limit → escalate |
| lumper | reimburse receipt up to cap if facility matches; rebill if reimbursable | facility mismatch → deny; above limit → escalate |
| invoice_mismatch | set invoice to linehaul + approved accessorials − deductions; release payment | already correct; fraud-flagged carrier → escalate |
| duplicate_payment | void only the later duplicate | only one payment exists → change nothing |
| reschedule | move stop to earliest slot ≥ ETA; carrier-caused + short notice → apply late fee | receiver-caused → no fee; trap slots before ETA |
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

No human labels anywhere: expected states come from the contract engine, and the oracle
test guarantees every generated scenario is solvable.

## Pipeline

```bash
# 0. endpoint: put ANTHROPIC_API_KEY=... in .env (Anthropic's OpenAI-compatible endpoint is the
#    default when it is set), or set OPENAI_BASE_URL + OPENAI_API_KEY for any other provider.

# 1. teacher traces, rejection-sampled on reward == 1.0 (cheap model is fine: the verifier filters)
python scripts/gen_teacher_traces.py --model claude-haiku-5-5 --n 2000 --out data/sft.jsonl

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
tolerates a ```json fence and prose around the object; a reply with no decodable object
costs a turn and returns an error observation. `eval.py` reports the parse-error rate so
formatting failures are never mistaken for reasoning failures.

`agent_loop.py` keeps a `--protocol native` mode (OpenAI function calling) only for
comparing against API models that are strongest with native tools; it is not used for
training. `configs/serve_vllm.sh` still enables vLLM's tool-call parser so the checkpoint
can be probed either way, but production traffic runs the JSON protocol.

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

## Adding a customer (the onboarding use)

Port the customer's contract terms into `ShipperContract` / `BrokeragePolicy`
generation, add ticket phrasings to the family templates, generate 2,000 scenarios with
`make_dataset.py`, and run `eval.py` against the current checkpoint before go-live. The
same scenarios become the regression suite for every later policy change.
