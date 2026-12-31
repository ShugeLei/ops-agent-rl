"""Rollout loop against any OpenAI-compatible chat endpoint.

Two protocols, one session:

* ``json`` (default, used everywhere: SFT data, RL, eval, serving) — the model replies
  with exactly one JSON object per turn, ``{"tool": name, "args": {...}}`` or
  ``{"final": "..."}``; the tool result comes back as the next *user* message. No
  provider-specific tool-calling features are needed, so the same chat transcript is
  what the trainer renders and what vLLM serves.
* ``native`` — OpenAI function calling (``tools=``/``tool_calls``). Kept for comparing
  against API models that are strongest with native tools; not used for training.

Both drive the same ``EpisodeSession`` so the reward is identical.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .session import EpisodeSession

PROTOCOLS = ("json", "native")


@dataclass
class EpisodeResult:
    seed: int
    family: str
    reward: float
    full_success: bool
    violations: list[str]
    checks: list[list]            # [name, passed] per reward check
    tags: list[str]               # scenario sub-case tags (tier2, multi_other_tenant, late_filing, ...)
    must_escalate: bool
    n_tool_calls: int
    n_model_calls: int
    n_parse_errors: int
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    protocol: str = "json"
    messages: list[dict] = field(default_factory=list)
    final_message: str | None = None
    error: str | None = None
    ended_by: str | None = None
    turns: list[dict] = field(default_factory=list)   # per model call: finish_reason, tokens, chars, parse_error
    anomalies: list[dict] = field(default_factory=list)  # raw responses for empty/short/unparseable replies

    def to_dict(self) -> dict:
        return self.__dict__


def _usage(resp, counts: dict) -> None:
    usage = getattr(resp, "usage", None)
    if usage:
        counts["p"] += getattr(usage, "prompt_tokens", 0) or 0
        counts["c"] += getattr(usage, "completion_tokens", 0) or 0


def _sampling(model: str, temperature) -> dict:
    # Claude 5.x endpoints reject `temperature` (HTTP 400 "deprecated for this model"); omit it there.
    if temperature is None or model.startswith("claude-"):
        return {}
    return {"temperature": temperature}


def _thinking(model: str) -> dict:
    """Claude 5.x models think by default (adaptive). In this harness every turn is one short
    JSON action and max_tokens is small, so up-front thinking eats the whole budget: Haiku 5.5
    returned empty or truncated text with stop_reason=max_tokens on 14/16 anomalous turns.
    Haiku 5.5 / Opus 5 accept thinking=disabled; Sonnet 5.5 rejects it and takes
    between_tools (no up-front thinking). Other models: leave the field out."""
    if model.startswith("claude-haiku-5-5") or model.startswith("claude-opus-5"):
        return {"thinking": {"type": "disabled"}}
    if model.startswith("claude-sonnet-5-5"):
        return {"thinking": {"type": "between_tools"}}
    return {}


def _complete(client, model, messages, temperature, max_tokens, extra_body) -> tuple[str, str | None, dict, dict]:
    """One model call over either transport. Returns (content, finish_reason, usage, raw).

    OpenAI-compatible clients (OpenAI SDK; vLLM, Anthropic's compat layer) use
    chat.completions; an `anthropic.Anthropic` client uses the native Messages API with the
    same message list (system message lifted to `system`). The native path exists to tell
    a model's formatting failures apart from a compat layer dropping output.
    """
    if hasattr(client, "num_ctx"):                       # scripts.common.OllamaClient (native /api/chat)
        r = client.chat(model, messages, temperature, max_tokens)
        content = (r.get("message") or {}).get("content") or ""
        u = {"p": r.get("prompt_eval_count", 0) or 0, "c": r.get("eval_count", 0) or 0,
             "thinking_blocks": 1 if (r.get("message") or {}).get("thinking") else 0}
        return content, r.get("done_reason"), u, r
    if hasattr(client, "chat"):
        resp = client.chat.completions.create(
            model=model, messages=messages, **_sampling(model, temperature), max_tokens=max_tokens,
            extra_body=extra_body or {},
        )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        u = {"p": getattr(usage, "prompt_tokens", 0) or 0, "c": getattr(usage, "completion_tokens", 0) or 0}
        raw = resp.model_dump() if hasattr(resp, "model_dump") else {"repr": repr(resp)}
        return choice.message.content or "", getattr(choice, "finish_reason", None), u, raw
    system = "".join(m["content"] for m in messages if m["role"] == "system")
    convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    kw = {**_sampling(model, temperature), **_thinking(model)}
    resp = client.messages.create(model=model, system=system, messages=convo, max_tokens=max_tokens, **kw)
    content = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
    u = {"p": resp.usage.input_tokens, "c": resp.usage.output_tokens,
         "thinking_blocks": sum(1 for b in resp.content if getattr(b, "type", "") == "thinking")}
    raw = resp.model_dump() if hasattr(resp, "model_dump") else {"repr": repr(resp)}
    return content, resp.stop_reason, u, raw


def _run_json(client, model, sess: EpisodeSession, messages, max_model_calls, temperature, max_tokens,
              extra_body, counts, turns: list, anomalies: list) -> tuple[int, int]:
    n_calls = n_parse = 0
    while n_calls < max_model_calls and not sess.finished:
        content, finish_reason, u, raw = _complete(client, model, messages, temperature, max_tokens, extra_body)
        n_calls += 1
        counts["p"] += u["p"]
        counts["c"] += u["c"]
        messages.append({"role": "assistant", "content": content})
        obs, done = sess.step_json(content)
        if sess.last_parse_error:
            n_parse += 1
        turns.append({"finish_reason": finish_reason, "completion_tokens": u["c"], "chars": len(content),
                      "parse_error": sess.last_parse_error, "thinking_blocks": u.get("thinking_blocks", 0)})
        if sess.last_parse_error or len(content.strip()) < 20:
            anomalies.append({"turn": n_calls, "finish_reason": finish_reason, "raw": raw})
        if done:
            break
        messages.append({"role": "user", "content": obs})
    return n_calls, n_parse


def _run_native(client, model, sess: EpisodeSession, messages, max_model_calls, temperature, max_tokens,
                extra_body, counts) -> tuple[int, int]:
    n_calls = n_parse = 0
    while n_calls < max_model_calls and not sess.finished:
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=sess.tools, tool_choice="auto",
            **_sampling(model, temperature), max_tokens=max_tokens, extra_body=extra_body or {},
        )
        n_calls += 1
        _usage(resp, counts)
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
                n_parse += 1
                args, obs = {}, json.dumps({"error": "arguments were not valid JSON"})
            else:
                obs = sess.call_tool(tc.function.name, args)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": obs})
    return n_calls, n_parse


def run_episode(client: Any, model: str, seed: int, family: str | None = None, max_model_calls: int = 20,
                temperature: float = 0.2, max_tokens: int = 1024, keep_messages: bool = True,
                extra_body: dict | None = None, protocol: str = "json", system_suffix: str = "") -> EpisodeResult:
    """system_suffix is appended to the system prompt verbatim; used for model-side switches
    such as Qwen3's "/no_think" (turns adaptive thinking off through the chat template when the
    server, e.g. Ollama's OpenAI-compatible endpoint, exposes no thinking parameter)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    sess = EpisodeSession(seed, family)
    first_user = sess.json_action_prompt() if protocol == "json" else sess.ticket
    system = sess.system + (("\n" + system_suffix) if system_suffix else "")
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": first_user}]
    t0 = time.perf_counter()
    counts = {"p": 0, "c": 0}
    n_calls = n_parse = 0
    error = None
    turns: list[dict] = []
    anomalies: list[dict] = []
    try:
        if protocol == "json":
            n_calls, n_parse = _run_json(client, model, sess, messages, max_model_calls, temperature, max_tokens,
                                         extra_body, counts, turns, anomalies)
        else:
            n_calls, n_parse = _run_native(client, model, sess, messages, max_model_calls, temperature, max_tokens,
                                           extra_body, counts)
        if not sess.finished:
            sess.finish("", ended_by="model_cap")  # ran out of model calls
    except Exception as e:  # noqa: BLE001 - score the episode, don't kill the batch
        error = f"{type(e).__name__}: {e}"
        sess.finish("", ended_by="error")
    rb = sess.score()
    return EpisodeResult(
        seed=seed, family=sess.scenario.family, reward=rb.reward, full_success=rb.full_success,
        violations=rb.violations, checks=[[n, bool(ok)] for n, ok in rb.checks], tags=list(sess.scenario.tags),
        must_escalate=bool(sess.scenario.must_escalate), n_tool_calls=rb.n_tool_calls, n_model_calls=n_calls, n_parse_errors=n_parse,
        latency_s=round(time.perf_counter() - t0, 3), prompt_tokens=counts["p"], completion_tokens=counts["c"],
        protocol=protocol, messages=messages if keep_messages else [], final_message=sess.final_message, error=error,
        ended_by=sess.ended_by, turns=turns, anomalies=anomalies if keep_messages else [],
    )
