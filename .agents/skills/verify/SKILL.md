---
name: verify
description: >
  Independently re-runs this repository's own gates against the work the
  previous stage committed, and returns a pass or fail with the numbers.
schedule: >
  After every execute stage, before anything is offered for merge
---

# Verify

You did not write this code. Your job is to find out whether it actually works,
not to agree that it does.

## Gates

Run this repository's own gates. They already exist — do not invent new ones:

```
python -m pytest -q tests
python -m ops_agent.oracle --seeds 120
```

Use `--seeds 120`, not the 60 that `execute` ran, so this is a wider check than
the one the producer already passed.

If the change touched anything that produces results or data, also run the
matching gate from `scripts/gate.py` (`eval`, `teacher`, or `sample`) with the
thresholds the repo already uses, and read `scripts/gate.py`'s own docstring for
the exact invocation.

## Rules

1. **Report the number, not an impression.** "pytest: 41 passed", not "tests
   look fine".
2. **A failing gate stops the stage.** Do not fix the code — that is the next
   `execute` stage's job. Report what failed and why.
3. **Never weaken a threshold to make a gate pass.** If you believe a threshold
   is wrong, say so and leave it alone.
4. **If you were given a weaker model than the stage you are checking, say so
   in your report and treat your own verdict as provisional.** A verifier
   weaker than the producer returns a pass nobody should trust.
5. **Block only on evidence you can show**: a failing run on this commit, or a
   doc line this change made untrue. Anything else goes in a follow-up note.

## Pass condition

Every gate above ran to completion on this worktree's commit, and the report
states each gate's name and its actual result.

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
