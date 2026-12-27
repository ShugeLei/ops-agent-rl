# Working rules for this repository

These rules apply to every task in this repo: writing code, running pipelines, generating data, training, evaluating, writing docs.

## 1. Gate every step — never run the next step on an unverified one

- Break any multi-step job into steps with an explicit **pass condition** before starting. State the plan and the pass conditions first.
- After each step, run a **programmatic check** and stop on failure. Prefer hard thresholds in code (`scripts/gate.py`, `pytest`, `python -m ops_agent.oracle`) over reading output and judging "looks fine".
- A step that spends money or GPU time (API calls, training) must be preceded by a cheap probe (smoke split, 1 GPU, 20 steps) whose gate passed.
- If a gate fails: stop, report what failed and why, do not "fix" the threshold to make it pass, do not continue.

## 2. Separate reviewer

- For any step that produces data, results, or a model, spawn a **separate reviewer subagent** (fresh context, read-only) that samples at least 10 items (`python scripts/gate.py sample <results.jsonl> --n 10`) and answers: is the output what the step promised, or is something being gamed, skipped, or mis-parsed? The reviewer compares trajectories against the scenario's oracle plan and reward checks, not against its own opinion.
- The reviewer's findings go in the final report verbatim. The producer does not grade its own work.

## 3. Code changes

- Run `python -m pytest -q tests` and `python -m ops_agent.oracle --seeds 60` before every commit; both must pass.
- Smallest change that solves the problem. If a script crashes mid-pipeline, fix the crash only, re-run the gate, and say in the commit message what changed.
- Never weaken a reward term, a violation check, or a gate threshold without saying so explicitly in the commit message and the report.

## 4. Secrets and data

- `.env` holds API keys and is git-ignored. Never print, log, or commit a key.
- `results/` and `data/` are git-ignored by default; pipeline scripts `git add -f` the specific files they produce, on a `results/...` branch, never on `main`.

## 5. Reporting

- End every task with: what ran, each gate's result (pass/fail with the number), the reviewer's findings, cost and time actually spent, commit hash and branch, and anything not done.
- Numbers come from files in `results/`; never estimate a metric that a script can compute.
