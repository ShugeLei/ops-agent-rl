"""Shared helpers for the scripts: endpoint client, seed splits, concurrency."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

# Seed ranges are the dataset split. Train and held-out never overlap, and the held-out
# range is what every eval in the README reports on.
SPLITS = {
    "train": range(0, 20_000),
    "heldout": range(100_000, 100_600),
    "smoke": range(200_000, 200_030),
}

ANTHROPIC_OPENAI_COMPAT_URL = "https://api.anthropic.com/v1/"


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines, '#' comments, optional quotes). No dependency.

    Existing environment variables win; the file never overrides them.
    """
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        os.environ.setdefault(key, val)


def resolve_endpoint(base_url: str | None = None, api_key: str | None = None) -> tuple[str, str]:
    """Pick the endpoint: explicit args > OPENAI_BASE_URL/OPENAI_API_KEY > Anthropic
    (OpenAI-compatible endpoint, when ANTHROPIC_API_KEY is set) > local vLLM."""
    load_dotenv()
    if base_url or os.environ.get("OPENAI_BASE_URL"):
        return (base_url or os.environ["OPENAI_BASE_URL"],
                api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ANTHROPIC_OPENAI_COMPAT_URL, api_key or os.environ["ANTHROPIC_API_KEY"]
    return "http://localhost:8000/v1", api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")


class OllamaClient:
    """Minimal client for Ollama's native /api/chat (the OpenAI-compatible /v1 endpoint cannot
    turn thinking off or set the context length; the native API takes `think` and
    `options.num_ctx` per request)."""

    def __init__(self, host: str = "http://localhost:11434", num_ctx: int = 16384, think: bool = False):
        self.host, self.num_ctx, self.think = host.rstrip("/"), num_ctx, think

    def chat(self, model: str, messages: list[dict], temperature: float | None, max_tokens: int) -> dict:
        import json
        import urllib.request

        options = {"num_ctx": self.num_ctx, "num_predict": max_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        body = {"model": model, "messages": messages, "stream": False, "think": self.think, "options": options}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.load(r)


def make_client(base_url: str | None = None, api_key: str | None = None, transport: str = "auto",
                model: str | None = None):
    """transport="openai": any OpenAI-compatible endpoint (vLLM, Anthropic compat layer).
    transport="anthropic": the native Anthropic Messages API (needs `pip install anthropic`
    and ANTHROPIC_API_KEY). transport="ollama": Ollama's native /api/chat with thinking off and
    num_ctx set (OLLAMA_HOST, OLLAMA_NUM_CTX, OLLAMA_THINK=1 to keep thinking).
    "auto": native for claude-* models when no OPENAI_BASE_URL is set
    (the compat layer cannot turn thinking off and drops thinking blocks silently), else openai."""
    load_dotenv()
    if transport == "ollama":
        return OllamaClient(host=base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                            num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", "16384")),
                            think=os.environ.get("OLLAMA_THINK", "0") == "1")
    if transport == "auto":
        native = bool(model and model.startswith("claude-") and not base_url
                      and not os.environ.get("OPENAI_BASE_URL") and os.environ.get("ANTHROPIC_API_KEY"))
        transport = "anthropic" if native else "openai"
    if transport == "anthropic":
        from anthropic import Anthropic

        return Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
    from openai import OpenAI

    url, key = resolve_endpoint(base_url, api_key)
    return OpenAI(base_url=url, api_key=key)


def run_parallel(fn: Callable[[int], object], seeds: Iterable[int], workers: int):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, s): s for s in seeds}
        for fut in as_completed(futures):
            yield fut.result()
