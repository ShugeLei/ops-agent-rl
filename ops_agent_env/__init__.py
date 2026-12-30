"""verifiers v1 plugin: `ops-agent-env`.

The engine plays the user. The model answers with one JSON action per turn
({"tool": ..., "args": ...} or {"final": ...}); the env steps the TMS host-side and
returns the tool result as the next user turn. Reward is the end-state score.

    vf eval ops-agent-env --env.taskset.num-tasks 200 -m <model>
    (prime-rl: point the orchestrator at this taskset id; see configs/rl.toml)
"""

from __future__ import annotations

from collections.abc import Iterator

import verifiers.v1 as vf

from ops_agent.scenarios import FAMILIES
from ops_agent.session import EpisodeSession

__all__ = ["OpsAgentTaskset", "OpsAgentEnv"]


class OpsAgentTasksetConfig(vf.TasksetConfig):
    seed_start: int = 0
    num_tasks: int = 2000
    family: str | None = None          # one of FAMILIES, or None for the balanced mix
    max_tool_calls: int = 16


class OpsAgentData(vf.TaskData):
    info: dict


class OpsAgentTask(vf.Task[OpsAgentData, vf.State, vf.TaskConfig]):
    pass


class OpsAgentEnvConfig(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig()


class OpsAgentEnv(vf.Env[OpsAgentEnvConfig]):
    async def run(self, task, agents):
        info = task.data.info
        sess = EpisodeSession(info["seed"], info.get("family"), max_tool_calls=info.get("max_tool_calls", 16))
        async with agents.agent.interaction(task) as interaction:
            segment = await interaction.turn()
            while not segment.terminated:
                obs, done = sess.step_json(segment.last_reply)
                if done:
                    break
                segment = await interaction.turn(obs)
        if not sess.finished:
            sess.finish("", ended_by="model_cap")   # agent stopped without {"final": ...}: fails final_reply
        rb = sess.score()
        trace = interaction.trace
        trace.record_reward("ops_reward", rb.reward, 1.0)
        trace.record_metrics({
            "full_success": float(rb.full_success),
            "n_violations": float(len(rb.violations)),
            "n_tool_calls": float(rb.n_tool_calls),
            "checks_passed": sum(1.0 for _, ok in rb.checks if ok) / max(1, len(rb.checks)),
        })
        trace.info["family"] = sess.scenario.family
        trace.info["violations"] = rb.violations


class OpsAgentTaskset(vf.Taskset[OpsAgentTask, OpsAgentTasksetConfig]):
    INFINITE = False

    def load(self) -> Iterator[OpsAgentTask]:
        cfg = self.config
        if cfg.family is not None and cfg.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        for i in range(cfg.num_tasks):
            seed = cfg.seed_start + i
            sess = EpisodeSession(seed, cfg.family)
            yield OpsAgentTask(
                OpsAgentData(
                    name=f"{sess.scenario.family}#{seed}",
                    prompt=sess.json_action_prompt(),
                    system_prompt=sess.system,
                    info={"seed": seed, "family": cfg.family, "max_tool_calls": cfg.max_tool_calls},
                ),
                cfg.task,
            )
