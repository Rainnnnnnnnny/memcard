"""Starter unit tests for TaskPulse."""

from pathlib import Path

from taskpulse.queue import JobQueue
from taskpulse.storage import JobStore


def test_submit_and_list(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "store.jsonl")
    queue = JobQueue(store)

    created = queue.submit("sync-metrics", priority="high")
    assert created["status"] == "pending"
    assert created["priority"] == "high"

    items = queue.list_jobs()
    assert len(items) == 1
    assert items[0]["job_id"] == created["job_id"]
    assert queue.get_job(created["job_id"]) == created
