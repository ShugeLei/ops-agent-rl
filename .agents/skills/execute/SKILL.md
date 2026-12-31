---
name: execute
description: >
  Implements one backlog item in an isolated worktree and commits it.
schedule: >
  When a backlog item is ready for implementation
---

# Execute

Implement the assigned backlog item. You are in your own git worktree, so the
main branch is untouched until the operator approves a merge.

## Before you start

Read `CLAUDE.md` at the repository root and follow it. It is the operator's own
working contract for this repo and it outranks anything in this file. In
particular: state the plan and the pass condition before you act, make the
smallest change that solves the problem, and never weaken a reward term, a
violation check, or a gate threshold.

## Scope limits

- Code, configs, tests and docs only.
- No GPU runs, no `vllm serve`, no training, no paid API calls, no teacher-trace
  generation. If the item cannot be done without them, stop and report that.
- Do not touch `.env`. Never print or log a key.

## Before you commit

Both of these must pass, as `CLAUDE.md` requires:

```
python -m pytest -q tests
python -m ops_agent.oracle --seeds 60
```

If either fails, fix the cause — not the threshold — and run them again. If you
cannot make them pass, commit nothing and report what failed.

## Pass condition

A commit exists on this worktree's branch, both commands above pass on it, and
the commit message says what changed and why.

## Finish by yielding — required, always last

noodle runs you over a bidirectional stream protocol. Your process is not
expected to exit, so the loop only learns your stage is done when you say so.
As your final action, after everything else:

```
./adapters/noodle-yield "<one line: what you delivered>"
```

Use that script, not `noodle event emit` directly. A cook runs inside a
worktree, which has no `.noodle/` of its own, so a bare emit writes the event
where the loop will never look and the stage stays blocked anyway.

Do this even when you are reporting a failure — put the failure in the message.
Without it the loop waits on you indefinitely and every later stage is blocked
behind your slot.
