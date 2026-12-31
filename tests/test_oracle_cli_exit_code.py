"""The oracle CLI is used as a gate in scripts/run_step5_pipeline_check.sh,
scripts/run_v2_baseline.sh and scripts/run_v2_1_teacher.sh, all of which run
under `set -euo pipefail`. A gate that exits 0 on failure cannot stop anything,
so the exit code is the contract these tests pin.

run_oracle is stubbed rather than driven to a real failure: a genuine failing
seed would mean the oracle is broken, which is a different defect. What is
under test here is only what the CLI does once a seed has failed.
"""
import sys

import pytest

from ops_agent import oracle


class _Bundle:
    """Minimal stand-in for what run_oracle returns."""

    def __init__(self, full_success):
        self.full_success = full_success
        self.reward = 1.0 if full_success else 0.0
        self.checks = {}
        self.violations = []


def _run(monkeypatch, full_success, seeds=2):
    monkeypatch.setattr(oracle, "run_oracle", lambda _sess: _Bundle(full_success))
    monkeypatch.setattr(sys, "argv", ["ops_agent.oracle", "--seeds", str(seeds)])
    return oracle.__main__()


def test_cli_exits_nonzero_when_any_seed_fails(monkeypatch, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, full_success=False)
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "0/2 scenarios solved" in out, out


def test_cli_exits_zero_when_every_seed_passes(monkeypatch, capsys):
    _run(monkeypatch, full_success=True)          # must not raise
    assert "2/2 scenarios solved" in capsys.readouterr().out


def test_cli_still_reports_each_failing_seed(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _run(monkeypatch, full_success=False, seeds=3)
    out = capsys.readouterr().out
    for seed in range(3):
        assert ("seed=%d" % seed) in out, out
