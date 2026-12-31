# Todos

<!-- next-id: 2 -->

## Inbox

1. [x] Enforce the policy.py <-> contracts.py contract with a test: every `contract.<field>` and `policy.<field>` named in the prose in ops_agent/policy.py must exist as an annotated field on ShipperContract or BrokeragePolicy, and the test must fail loudly if one does not. policy.py's own docstring already states this invariant ("if the two ever disagree, contracts.py is right and this file has a bug") but nothing enforces it. Today 16 referenced fields all resolve, so this is drift protection, not a fix. Pass condition: a new test in tests/ that fails when a referenced field is renamed in contracts.py, verified by temporarily renaming one and seeing it fail, then restoring. Do not change policy.py prose or contracts.py fields as part of this task. #tests #drift ~small
