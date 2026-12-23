"""JSONL persistence layer for TaskPulse jobs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JobStore:
    """Append/rewrite JSONL store for local jobs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        items: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            items.append(json.loads(stripped))
        return items

    def save_all(self, jobs: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(job, ensure_ascii=False) for job in jobs]
        self.path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
