"""Abstract LLMBackend protocol and cross-platform CLI execution helpers."""

from __future__ import annotations

import asyncio
import time
import os
import shutil
import sys
import subprocess
import tempfile
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from episodic_ctx.llm.client import UpstreamLLMError
from episodic_ctx.models import extract_text_content

MEMCARD_INTERNAL_ENV = "MEMCARD_INTERNAL"
BackendTier = Literal["lightweight", "primary"]

_CLI_FLAG_CACHE_LOCK = threading.Lock()
_CLI_FLAG_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def cli_cache_key(backend_name: str, binary: str) -> tuple[str, str]:
    """Process-level key `(backend_name, resolved_binary_path)` isolating distinct binaries/stubs."""
    resolved = resolve_cli_binary(binary) or binary
    argv = resolve_cli_argv(resolved, [])
    normalized = "|".join(os.path.normcase(str(part)) for part in argv)
    return (backend_name, normalized)


def get_cli_flag_cache(backend_name: str, binary: str) -> dict[str, Any]:
    """Return mutable process-level flag/model capability cache shared across driver instances."""
    key = cli_cache_key(backend_name, binary)
    with _CLI_FLAG_CACHE_LOCK:
        entry = _CLI_FLAG_CACHE.get(key)
        if entry is None:
            entry = {
                "unsupported_flags": set(),
                "unsupported_models": set(),
            }
            _CLI_FLAG_CACHE[key] = entry
        return entry


def clear_cli_flag_cache() -> None:
    """Clear process-level CLI flag/model cache (primarily for isolated tests)."""
    with _CLI_FLAG_CACHE_LOCK:
        _CLI_FLAG_CACHE.clear()


class BackendError(UpstreamLLMError):
    """Raised when a pluggable LLMBackend fails to produce valid structured JSON."""


@dataclass(frozen=True)
class BackendJSONResult:
    """Structured JSON output plus white-box usage telemetry from any LLMBackend."""

    data: dict[str, Any]
    model: str
    backend_name: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    usage_estimated: bool = True


@dataclass(frozen=True)
class BackendProbeResult:
    """Zero-cost local capability/health report consumed by `memcard doctor`."""

    backend_name: str
    available: bool
    detail: str
    binary_path: str | None = None
    version: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _windows_msix_codex_roots() -> list[Path]:
    """Query HKCU AppModel Repository for OpenAI.Codex MSIX roots (bypasses WindowsApps ListFolder ACL)."""
    try:
        import winreg
    except ImportError:
        return []
    subkey = r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages"
    roots: list[tuple[str, Path]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            idx = 0
            while True:
                try:
                    pkg_name = winreg.EnumKey(key, idx)
                    idx += 1
                except OSError:
                    break
                if not pkg_name.startswith("OpenAI.Codex_"):
                    continue
                try:
                    with winreg.OpenKey(key, pkg_name) as pkg_key:
                        folder, _ = winreg.QueryValueEx(pkg_key, "PackageRootFolder")
                        if isinstance(folder, str) and folder:
                            roots.append((pkg_name, Path(folder)))
                except OSError:
                    continue
    except OSError:
        return []
    roots.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in roots]


def resolve_cli_binary(binary: str, *, platform: str | None = None,
                       windows_apps_dir: Path | None = None) -> str | None:
    """Prefer explicit files and PATH before checking Windows Store Codex packages."""
    try:
        path = Path(binary)
        if path.is_file():
            return str(path)
        found = shutil.which(binary)
        if found:
            return found
        if (platform or os.name) == "nt" and path.name.lower() in ("codex", "codex.exe"):
            candidates: list[Path] = []
            if windows_apps_dir is not None:
                candidates = sorted(windows_apps_dir.glob("OpenAI.Codex_*"), key=lambda p: p.name, reverse=True)
            else:
                candidates.extend(_windows_msix_codex_roots())
                default_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "WindowsApps"
                try:
                    for pkg in sorted(default_root.glob("OpenAI.Codex_*"), key=lambda p: p.name, reverse=True):
                        if pkg not in candidates:
                            candidates.append(pkg)
                except OSError:
                    pass
            for package in candidates:
                exe = package / "app" / "resources" / "codex.exe"
                try:
                    if exe.is_file():
                        return str(exe)
                except OSError:
                    continue
    except OSError:
        return None
    return None


def resolve_cli_argv(binary: str, args: list[str]) -> list[str]:
    """Resolve an executable into a subprocess-safe argv list on Windows and POSIX.

    On Windows, npm-installed CLIs (`claude.cmd`, `codex.cmd`) cannot be launched directly by
    `create_subprocess_exec` without routing through `cmd.exe /d /c`.
    """
    resolved = shutil.which(binary)
    target = resolved or binary
    if sys.platform == "win32" and Path(target).suffix.lower() in {".cmd", ".bat"}:
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return [comspec, "/d", "/c", target, *args]
    return [target, *args]


def ensure_neutral_cwd(path: Path | None = None) -> Path:
    """Ensure an isolated empty directory with zero CLAUDE.md / AGENTS.md system prompt tax."""
    target = path or (Path(tempfile.gettempdir()) / "memcard_neutral_cwd")
    target.mkdir(parents=True, exist_ok=True)
    return target


def format_messages_for_cli(messages: list[dict[str, Any]]) -> str:
    """Flatten chat messages into a clean UTF-8 prompt string suitable for CLI stdin piping."""
    blocks: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content = extract_text_content(msg.get("content")).strip()
        if content:
            blocks.append(f"[{role}]\n{content}")
    return "\n\n".join(blocks) + "\n"


class LLMBackend(ABC):
    """Uniform structured-JSON backend contract for Gatekeeper and SinglePassConsolidator."""

    name: str = "abstract"

    def tier_summary(self) -> dict[str, str]:
        """Read local driver settings only, without probing binaries or endpoints."""
        result = {}
        for tier in ("primary", "lightweight"):
            result[tier + "_model"] = self.model_for(tier) if hasattr(self, "model_for") else "unknown"
            result[tier + "_effort"] = self.effort_for(tier) if hasattr(self, "effort_for") else "unknown"
        return result

    @abstractmethod
    async def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: BackendTier,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
        effort_override: str | None = None,
        model_override: str | None = None,
    ) -> BackendJSONResult:
        """Execute a structured JSON completion for the requested tier."""

    @abstractmethod
    async def probe(self) -> BackendProbeResult:
        """Verify local availability without making any paid external API calls."""

    async def aclose(self) -> None:
        """Release underlying resources if owned by this backend."""
        return None

def completion_result(data, usage, model, name, messages, started):
    from episodic_ctx.models import estimate_tokens

    usage = usage or {}
    inp = usage.get("input_tokens", usage.get("prompt_tokens"))
    out = usage.get("output_tokens", usage.get("completion_tokens"))
    return BackendJSONResult(data, model, name,
        estimate_tokens(format_messages_for_cli(messages)) if inp is None else inp,
        estimate_tokens(str(data)) if out is None else out,
        (time.perf_counter() - started) * 1000, inp is None or out is None)


async def run_cli(driver, binary, args, messages, tier, timeout, *, env_overrides=None):
    timeout = timeout or getattr(driver.config, f"timeout_{tier}_seconds")
    argv = resolve_cli_argv(binary, args)
    job = None
    options = {}
    try:
        if sys.platform == "win32":
            from episodic_ctx.llm.backends._win_job import CliJob

            job = CliJob()
            argv = job.wrap(argv)
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("ANTIGRAVITY_")}
        overrides = (env_overrides if env_overrides is not None
                     else (driver.env_overrides_for(tier) if hasattr(driver, "env_overrides_for")
                           else driver.INTERNAL_ENV_OVERRIDES))
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=driver.neutral_cwd(),
            env={**clean_env, **overrides, "PYTHONUTF8": "1"}, **options)
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(format_messages_for_cli(messages).encode()), timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            await asyncio.shield(_stop_cli(proc, job))
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise BackendError(f"{driver.name} timeout after {timeout:g}s") from exc
    except OSError as exc:
        raise BackendError(str(exc)) from exc
    finally:
        if job is not None:
            job.close()

    if proc.returncode:
        raise BackendError(err.decode(errors="replace")[:500] or f"exit {proc.returncode}")
    return out.decode(errors="replace")


async def _stop_cli(proc, job):
    if job is not None:
        try:
            if proc.returncode is None:
                await asyncio.to_thread(
                    subprocess.run, ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=0.5, check=False,
                )
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            # A successful taskkill also need not have seen every descendant.
            # Close the job before waiting on pipes inherited by grandchildren.
            job.close()
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    await proc.wait()
