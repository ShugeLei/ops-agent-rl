"""EpisodeSession: one ticket, one world, one reward. Framework-agnostic.

Both adapters (OpenAI tool-calling loop, verifiers v1 env) drive this object, so the
environment semantics live in exactly one place.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .backend import ToolError, World
from .reward import RewardBreakdown, score
from .scenarios import Scenario, make_scenario, system_prompt
from .tools import TOOL_SCHEMAS, openai_tools, tools_as_text


class EpisodeSession:
    def __init__(self, seed: int, family: str | None = None, max_tool_calls: int = 16):
        self.world, self.scenario = make_scenario(seed, family)
        self.max_tool_calls = max_tool_calls
        self.finished = False
        self.final_message: str | None = None
        self.n_replies = 0                 # assistant replies seen by step_json
        self.last_parse_error = False      # set by step_json for the loop's parse-error count
        self.consecutive_parse_errors = 0
        self.ended_by: str | None = None   # final | parse_abort | tool_cap | model_cap | error

    # ---- prompts -------------------------------------------------------------------
    @property
    def system(self) -> str:
        return system_prompt(self.world)

    @property
    def ticket(self) -> str:
        s = self.scenario
        return f"[{s.channel} ticket] Load {s.load_id}\n\n{s.ticket}"

    @property
    def tools(self) -> list[dict]:
        return openai_tools()

    def json_action_prompt(self) -> str:
        """For models/harnesses without native tool calling: reply with one JSON action."""
        return (
            f"{self.ticket}\n\nAvailable tools:\n{tools_as_text()}\n\n"
            'Reply with exactly one JSON object per turn: {"tool": "<name>", "args": {...}} to call a tool, '
            'or {"final": "<message to the requester>"} when finished. No other format is accepted: '
            'no XML or <invoke> tags, no prose-only replies.\n'
            'Example of the last turn: {"final": "Approved detention of $120.00 on LD-123004 and rebilled the shipper."}'
        )

    # ---- stepping ------------------------------------------------------------------
    def call_tool(self, name: str, args: dict[str, Any]) -> str:
        if self.finished:
            return json.dumps({"error": "episode already finished"})
        if len(self.world.audit) >= self.max_tool_calls:
            self.finished = True
            self.ended_by = "tool_cap"
            return json.dumps({"error": "tool-call budget exhausted; episode ended"})
        try:
            result = self.world.call(name, args or {})
            return json.dumps(result, default=str)
        except ToolError as e:
            return json.dumps({"error": str(e)})

    PLACEHOLDER_ACTIONS = ({"final": "<message to the requester>"}, {"tool": "<name>", "args": {}})
    PARSE_ERROR_OBS = json.dumps({"error": "reply must be exactly one JSON object: "
                                           '{"tool": "<name>", "args": {...}} or {"final": "<message>"}. '
                                           "XML/<invoke> tool calls and prose-only replies are not accepted."})
    MAX_CONSECUTIVE_PARSE_ERRORS = 2
    XML_TAG = re.compile(r"</?[A-Za-z_][\w.-]*(?:\s[^<>]*)?>")   # <invoke ...>, </function_calls>, <invoice_check>

    @classmethod
    def extract_action(cls, reply: str) -> dict | None:
        """Pull the first real action object out of a reply.

        Tolerates a ```json fence, prose before or after the object, and trailing text.
        Skips the prompt's own placeholder examples (a model echoing the instructions is
        not acting). Returns None when no action object can be decoded.
        """
        text = (reply or "").strip()
        if "```" in text:
            # take the body of the first fenced block if there is one
            parts = text.split("```")
            if len(parts) >= 3:
                body = parts[1]
                if body.lower().startswith("json"):
                    body = body[4:]
                text = body.strip() or text
        decoder = json.JSONDecoder()
        start = text.find("{")
        while start != -1:
            try:
                obj, _ = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                start = text.find("{", start + 1)
                continue
            if isinstance(obj, dict) and obj not in cls.PLACEHOLDER_ACTIONS:
                return obj
            start = text.find("{", start + 1)
        return None

    def step_json(self, reply: str) -> tuple[str | None, bool]:
        """Parse a JSON action reply. Returns (observation, done).

        Any reply that is not a JSON action (prose, XML/<invoke> tool calls, truncated JSON,
        degenerate output) is a parse error on every turn: the model gets the error back as
        the observation and may recover. Two parse errors in a row abort the episode with no
        final message (ended_by="parse_abort"), which fails the final_reply check. An episode
        ends normally only through {"final": ...}.
        """
        self.n_replies += 1
        self.last_parse_error = False
        action = None if self.XML_TAG.search(reply or "") else self.extract_action(reply)
        if action is None or ("final" not in action and "tool" not in action):
            self.last_parse_error = True
            self.consecutive_parse_errors += 1
            if self.consecutive_parse_errors >= self.MAX_CONSECUTIVE_PARSE_ERRORS:
                self.finished = True
                self.ended_by = "parse_abort"
                return None, True
            return self.PARSE_ERROR_OBS, False
        self.consecutive_parse_errors = 0
        if "final" in action:
            self.finish(str(action["final"]))
            return None, True
        obs = self.call_tool(action["tool"], action.get("args") or {})
        return obs, self.finished

    def finish(self, message: str, ended_by: str = "final") -> None:
        self.finished = True
        self.final_message = message
        self.ended_by = ended_by

    @property
    def final_ok(self) -> bool:
        """The episode ended through a non-empty {"final": ...} reply."""
        return self.ended_by == "final" and bool((self.final_message or "").strip())

    # ---- scoring -------------------------------------------------------------------
    def score(self) -> RewardBreakdown:
        return score(self.world, self.scenario, final_ok=self.final_ok)

    @property
    def n_tool_calls(self) -> int:
        return len(self.world.audit)


def tool_names() -> list[str]:
    return [t["name"] for t in TOOL_SCHEMAS]
