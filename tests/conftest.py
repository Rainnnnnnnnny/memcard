"""Explicit, temporary synthetic Markdown inputs for offline replay tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest


def synthetic_replay(count: int) -> Iterator[str]:
    """Preserve the replay lengths, rule anchors and topic boundary under test."""
    for n in range(1, count + 1):
        user = f"合成测试第{n}轮，继续讨论方案。"
        if count == 113 and n == 1:
            user += "序章：守夜人的誓言。拒绝公开登台。"
        if count == 113 and n == 3:
            user += "角色必须永不说谎。"
        if count == 72 and n == 39:
            user += "换个角度，讨论新系统。"
        elif n % 8 == 0:
            user += "本阶段定稿。"
        answer = f"模拟回答 {n}。" + "".join(
            f"第{i}步验证第{n}项功能的输入和输出。" for i in range(75)
        )
        yield f"## Turn {n}\n### User\n{user}\n### Model\n{answer}\n"


def _write_replay(tmp_path: Path, turns: int) -> Path:
    path = tmp_path / f"synthetic-{turns}.md"
    path.write_text("".join(synthetic_replay(turns)), encoding="utf-8")
    return path


@pytest.fixture
def replay_113(tmp_path: Path) -> Path:
    return _write_replay(tmp_path, 113)


@pytest.fixture
def replay_72(tmp_path: Path) -> Path:
    return _write_replay(tmp_path, 72)


@pytest.fixture
def engineering_transcript(tmp_path: Path) -> Path:
    """Exercise fenced tool arguments and long results in the engineering parser."""
    path = tmp_path / "synthetic-engineering.md"
    fence = chr(96) * 3
    output = "sample output " * 2200
    with path.open("w", encoding="utf-8") as stream:
        for n in range(8):
            stream.write(
                f"## 👤 用户 {n}\n> 检查合成模块 {n}\n### 🔧 sample\n"
                f"**调用参数**\n{fence}\n{{}}\n{fence}\n"
                f"**实际输出**\n{fence}\n{output}\n{fence}\n"
                f"## 🤖 助手\n模块 {n} 检查通过。\n"
            )
    return path
