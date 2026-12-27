"""EpisodeSession: one ticket, one world, one reward. Framework-agnostic.

Both adapters (OpenAI tool-calling loop, verifiers v1 env) drive this object, so the
environment semantics live in exactly one place.
"""

from __future__ import annotations

import json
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
            'or {"final": "<message to the requester>"} when finished.\n'
            'Example of the last turn: {"final": "Approved detention of $120.00 on LD-123004 and rebilled the shipper."}'
        )

    # ---- stepping ------------------------------------------------------------------
    def call_tool(self, name: str, args: dict[str, Any]) -> str:
        if self.finished:
            return json.dumps({"error": "episode already finished"})
        if len(self.world.audit) >= self.max_tool_calls:
            self.finished = True
            return json.dumps({"error": "tool-call budget exhausted; episode ended"})
        try:
            result = self.world.call(name, args or {})
            return json.dumps(result, default=str)
        except ToolError as e:
            return json.dumps({"error": str(e)})

    @staticmethod
    def extract_action(reply: str) -> dict | None:
        """Pull the first top-level JSON object out of a reply.

        Tolerates a ```json fence, prose before or after the object, and trailing text.
        Returns None when no JSON object can be decoded.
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
            if isinstance(obj, dict):
                return obj
            start = text.find("{", start + 1)
        return None

    def step_json(self, reply: str) -> tuple[str | None, bool]:
        """Parse a JSON action reply. Returns (observation, done).

        A reply with no JSON object at all is a parse error on the first turn (the model
        has not acted yet), but after that it is read as the final message to the
        requester: models that finish with prose instead of {"final": ...} end the episode
        normally and are scored on the state they left behind.
        """
        self.n_replies += 1
        self.last_parse_error = False
        action = self.extract_action(reply)
        if action is None:
            if self.n_replies > 1 and (reply or "").strip():
                self.finish((reply or "").strip())
                return None, True
            self.last_parse_error = True
            return json.dumps({"error": "reply must contain a single JSON object: "
                                        '{"tool": name, "args": {...}} or {"final": "..."}'}), False
        if "final" in action:
            self.finish(str(action["final"]))
            return None, True
        if "tool" not in action:
            return json.dumps({"error": "missing 'tool' or 'final'"}), False
        obs = self.call_tool(action["tool"], action.get("args") or {})
        return obs, self.finished

    def finish(self, message: str) -> None:
        self.finished = True
        self.final_message = message

    # ---- scoring -------------------------------------------------------------------
    def score(self) -> RewardBreakdown:
        return score(self.world, self.scenario)

    @property
    def n_tool_calls(self) -> int:
        return len(self.world.audit)


def tool_names() -> list[str]:
    return [t["name"] for t in TOOL_SCHEMAS]
