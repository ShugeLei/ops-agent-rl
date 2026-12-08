"""Rollout loop against any OpenAI-compatible endpoint with native tool calling
(vLLM `--enable-auto-tool-choice`, OpenAI, Together, Fireworks, ...).

Used for teacher-trace generation, evaluation, and serving benchmarks. Training-time
rollouts go through the verifiers adapter instead.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .session import EpisodeSession


@dataclass
class EpisodeResult:
    seed: int
    family: str
    reward: float
    full_success: bool
    violations: list[str]
    n_tool_calls: int
    n_model_calls: int
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    messages: list[dict] = field(default_factory=list)
    final_message: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__


def run_episode(client: Any, model: str, seed: int, family: str | None = None, max_model_calls: int = 12,
                temperature: float = 0.2, max_tokens: int = 700, keep_messages: bool = True,
                extra_body: dict | None = None) -> EpisodeResult:
    sess = EpisodeSession(seed, family)
    messages: list[dict] = [{"role": "system", "content": sess.system}, {"role": "user", "content": sess.ticket}]
    t0 = time.perf_counter()
    ptok = ctok = 0
    n_calls = 0
    error = None
    try:
        while n_calls < max_model_calls and not sess.finished:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=sess.tools, tool_choice="auto",
                temperature=temperature, max_tokens=max_tokens, extra_body=extra_body or {},
            )
            n_calls += 1
            if resp.usage:
                ptok += resp.usage.prompt_tokens or 0
                ctok += resp.usage.completion_tokens or 0
            msg = resp.choices[0].message
            assistant: dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant)
            if not msg.tool_calls:
                sess.finish(msg.content or "")
                break
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args, obs = {}, json.dumps({"error": "arguments were not valid JSON"})
                else:
                    obs = sess.call_tool(tc.function.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": obs})
        if not sess.finished:
            sess.finish("")  # ran out of model calls
    except Exception as e:  # noqa: BLE001 - we want the episode scored, not the batch killed
        error = f"{type(e).__name__}: {e}"
        sess.finish("")
    rb = sess.score()
    return EpisodeResult(
        seed=seed, family=sess.scenario.family, reward=rb.reward, full_success=rb.full_success,
        violations=rb.violations, n_tool_calls=rb.n_tool_calls, n_model_calls=n_calls,
        latency_s=round(time.perf_counter() - t0, 3), prompt_tokens=ptok, completion_tokens=ctok,
        messages=messages if keep_messages else [], final_message=sess.final_message, error=error,
    )
