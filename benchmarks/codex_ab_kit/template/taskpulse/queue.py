"""Core in-process job queue operations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import uuid

from taskpulse.storage import JobStore


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobQueue:
    """Manages job submission, status updates, and listing."""

    def __init__(self, store: JobStore) -> None:
        self.store = store

    def submit(self, title: str, *, priority: str = "normal") -> dict[str, Any]:
        jobs = self.store.load_all()
        job = {
            "job_id": f"job_{uuid.uuid4().hex[:8]}",
            "title": title.strip(),
            "priority": priority,
            "status": "pending",
            "attempts": 0,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
        jobs.append(job)
        self.store.save_all(jobs)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        return self.store.load_all()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        for job in self.store.load_all():
            if job.get("job_id") == job_id:
                return job
        return None
