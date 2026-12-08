"""Shared helpers for the scripts: endpoint client, seed splits, concurrency."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable

# Seed ranges are the dataset split. Train and held-out never overlap, and the held-out
# range is what every eval in the README reports on.
SPLITS = {
    "train": range(0, 20_000),
    "heldout": range(100_000, 100_600),
    "smoke": range(200_000, 200_030),
}


def make_client(base_url: str | None = None, api_key: str | None = None):
    from openai import OpenAI

    return OpenAI(
        base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
        api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
    )


def run_parallel(fn: Callable[[int], object], seeds: Iterable[int], workers: int):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, s): s for s in seeds}
        for fut in as_completed(futures):
            yield fut.result()
