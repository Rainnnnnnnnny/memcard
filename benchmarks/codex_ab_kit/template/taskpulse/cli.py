"""Minimal argparse CLI for TaskPulse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from taskpulse.queue import JobQueue
from taskpulse.storage import JobStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="taskpulse", description="Local job queue CLI")
    parser.add_argument("--store", default="store.jsonl", help="Path to JSONL job store")
    sub = parser.add_subparsers(dest="command", required=True)

    submit_p = sub.add_parser("submit", help="Submit a new job")
    submit_p.add_argument("title")
    submit_p.add_argument("--priority", default="normal", choices=["high", "normal", "low"])

    sub.add_parser("list", help="List jobs as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    queue = JobQueue(JobStore(Path(args.store)))

    if args.command == "submit":
        job = queue.submit(args.title, priority=args.priority)
        print(json.dumps(job, ensure_ascii=False))
        return 0
    if args.command == "list":
        print(json.dumps(queue.list_jobs(), ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
