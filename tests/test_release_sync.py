"""Release checks use synthetic files only."""

import runpy
from pathlib import Path

import pytest


@pytest.fixture
def release(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "sync_release.py"
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "LICENSE", "README.md", "README.zh-CN.md", "CHANGELOG.md"):
        (source / name).write_text("clean", encoding="utf-8")
    return runpy.run_path(str(script))["sync_release"], source, tmp_path / "target"


@pytest.mark.parametrize("preview", [False, True])
def test_failed_preflight_never_copies_or_logs_private_data(release, capsys, preview):
    sync, source, target = release
    (source / "scripts").mkdir()
    address = "synthetic" + "@mail.invalid"
    (source / "scripts/sync_release.py").write_text(" " * (2**21) + address, encoding="utf-8")
    assert sync(source, target, dry_run=preview) == 1
    assert not target.exists()
    output = capsys.readouterr()
    assert "Non-placeholder email" in output.err
    assert address not in output.err + output.out


def test_nested_target_is_rejected(release):
    sync, source, _ = release
    assert sync(source, source / "src") == 2
    assert sync(source, source.parent) == 2


def test_invalid_text_is_rejected_before_sync(release):
    sync, source, target = release
    (source / "README.md").write_bytes(b"\xff")
    assert sync(source, target) == 1
    assert not target.exists()
