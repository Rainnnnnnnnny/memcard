"""Generate deterministic ~560-line realistic diagnostic JSONL fixture for the Codex A/B kit."""

from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: generate_fixture.py <target_repo_dir>")
    out = pathlib.Path(sys.argv[1]) / "fixtures" / "sample_events.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    services = ["ingest-api", "worker-pool", "billing-sync", "notifier"]
    lines: list[str] = []
    for i in range(1, 561):
        if i in (47, 189, 342, 498):
            lines.append('{"ts": "2026-12-01T10:00:00Z", "service": "ingest-api", CORRUPTED_LINE')
            continue
        svc = services[i % len(services)]
        latency = 42 + (i * 19) % 130
        status = "ok"
        err = None
        if svc == "billing-sync" and i % 28 == 0:
            latency = 1480 + (i % 90)
            status = "timeout"
            err = "upstream_504"
        elif svc == "worker-pool" and i % 37 == 0:
            latency = 910 + (i % 45)
            status = "error"
            err = "queue_backpressure"
        rec = {
            "seq": i,
            "ts": f"2026-12-01T10:{(i // 60) % 60:02d}:{i % 60:02d}Z",
            "service": svc,
            "status": status,
            "latency_ms": latency,
            "error": err,
            "payload_bytes": 512 + (i * 73) % 4096,
            "trace_note": f"span-{i:04d} worker-shard-{i % 7} batch-window-{i // 25:02d} diagnostic-context-padding",
        }
        lines.append(json.dumps(rec))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
