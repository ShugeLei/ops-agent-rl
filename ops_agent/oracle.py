"""Scripted oracle: executes the scenario's plan through the public tool surface.

Used to (a) prove every generated scenario is solvable with reward 1.0, and (b) produce
ground-truth trajectories for debugging. It is *not* used as training data — teacher
traces come from a real model so the SFT set contains natural reasoning text.
"""

from __future__ import annotations

from .reward import RewardBreakdown
from .session import EpisodeSession


def run_oracle(session: EpisodeSession) -> RewardBreakdown:
    s = session.scenario
    session.call_tool("lookup_load", {"load_id": s.load_id})
    if s.family == "detention" and not s.must_escalate:
        session.call_tool("get_stop_times", {"load_id": s.load_id, "stop_type": "delivery"})
    for tool, args in s.plan:
        session.call_tool(tool, args)
    session.finish("Resolved per policy.")
    return session.score()


def __main__():
    import argparse

    from .scenarios import FAMILIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    args = ap.parse_args()
    bad = 0
    for seed in range(args.seeds):
        sess = EpisodeSession(seed)
        rb = run_oracle(sess)
        if not rb.full_success:
            bad += 1
            print(f"seed={seed} family={sess.scenario.family} reward={rb.reward} checks={rb.checks} viol={rb.violations}")
    print(f"{args.seeds - bad}/{args.seeds} scenarios solved by oracle; families={FAMILIES}")


if __name__ == "__main__":
    __main__()
