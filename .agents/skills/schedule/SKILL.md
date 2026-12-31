---
name: schedule
description: >
  Reads .noodle/mise.json and writes .noodle/orders-next.json. Picks the next
  backlog item and stages it as execute, then verify.
schedule: >
  When orders are empty, after the backlog changes, or when recent session
  history suggests the queue should be re-evaluated
---

# Schedule

Read `.noodle/mise.json`. Pick at most one backlog item. Write orders to
`.noodle/orders-next.json`.

## Rules

1. **One order at a time.** Concurrency is 1 on purpose. Do not queue a second
   order while one is active.
2. **Every order is two stages, in this sequence:** `execute`, then `verify`.
   Never schedule `execute` alone — an unverified step is not a finished step.
3. **Never schedule work that spends GPU time or API money.** This project's
   expensive paths (`scripts/run_step5_pipeline_check.sh`, anything under
   `prime-rl`, any `vllm serve`, any training or teacher-trace generation) are
   out of scope. If the only remaining backlog item needs them, write no order
   and say so in the rationale of an empty queue.
4. **State your reasoning** in each order's `rationale`: which backlog item,
   and why this one before the others.

## Model routing — write it on every stage

Leave `model` unset and noodle fills in its own built-in default for every
stage, including this scheduling stage. Today that default is a strong model,
so the scheduler — which reads one JSON file, picks one item, and writes
another JSON file — costs the same per run as the agent that writes the code.
On the first real run that was 35% of the total spend for zero lines of code.

Set `with` and `model` explicitly on each stage you write, from this table:

| tier | string | verified |
|---|---|---|
| cheap | `claude-sonnet-4-6` | not verified on this machine |
| strong | `claude-opus-4-6` | verified: every session of the first real run used it |

Route by what the stage actually has to judge:

1. **This scheduling stage: cheap.** Choosing the next backlog item is a
   lookup, not a judgement call. If you are reading this, you are that stage —
   you cannot change your own model, but you can route the next scheduling
   stage if you ever write one.
2. **`execute` on a backlog item tagged `~small`: cheap.** Small, well-specified
   work with a hard gate behind it is where a cheaper model is safe, because
   `verify` will catch it if it is wrong.
3. **`execute` on anything else: strong.**
4. **`verify`: always strong. Never cheaper than the `execute` it is checking.**
   A verifier weaker than the producer is worse than no verifier: it returns a
   pass that nobody should trust, and it costs money to do it.

If a stage fails because the agent CLI rejects a model string, do not pass that
string again. Write the stage with `model` omitted so noodle's default applies,
and say in the next order's `rationale` which string was rejected. A wrong
string must degrade to a working run, never stall the queue.

This table is a guess that the numbers should replace. `agent-trace` records
cost and gate outcome per stage; once there is enough of it, move a tier only
where the record shows the gates still pass.

## Pass condition

`.noodle/orders-next.json` parses, holds at most one order, and that order's
stages are exactly `execute` then `verify`.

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
