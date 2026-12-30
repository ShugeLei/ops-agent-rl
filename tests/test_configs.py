"""configs/*.toml must validate against prime-rl's pydantic schema and resolve to our taskset.
Skipped when prime-rl-configs is not installed (pip install packages/prime-rl-configs from the
prime-rl repo; it needs no GPU)."""
import tomllib
from pathlib import Path

import pytest

prime_cfg = pytest.importorskip("prime_rl.configs")
ROOT = Path(__file__).resolve().parents[1]


def test_sft_config_validates():
    from prime_rl.configs.entrypoints.sft import SFTConfig
    cfg = SFTConfig.model_validate(tomllib.load(open(ROOT / "configs/sft.toml", "rb")))
    assert cfg.data.source[0].dataset.startswith("data/hf/")
    assert cfg.renderer.name == "qwen3" and cfg.renderer.enable_thinking is False


def test_rl_config_validates_and_points_at_our_env():
    import ops_agent_env
    from prime_rl.configs.entrypoints.rl import RLConfig
    from scripts.common import SPLITS
    cfg = RLConfig.model_validate(tomllib.load(open(ROOT / "configs/rl.toml", "rb")))
    src = cfg.orchestrator.train.source[0]
    assert isinstance(src.env.taskset, ops_agent_env.OpsAgentTasksetConfig)
    assert src.env.taskset.seed_start == SPLITS["train"].start
    ev = cfg.orchestrator.eval.source[0]
    assert ev.env.taskset.seed_start == SPLITS["heldout"].start
    assert cfg.orchestrator.renderer.enable_thinking is False
