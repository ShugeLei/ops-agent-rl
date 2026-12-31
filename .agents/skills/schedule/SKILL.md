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
