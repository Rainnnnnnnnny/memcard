"""Shared diagnostic snapshot. Never initialize a repository or run a subscription CLI."""
from __future__ import annotations

import asyncio
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from contextlib import closing, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from pydantic import ValidationError

from episodic_ctx import __version__
from episodic_ctx.config import build_memcard_default_config, get_memcard_home
from episodic_ctx.daemon import lifecycle
from episodic_ctx.harnesses import (
    ANTIGRAVITY_HOOK_COMMANDS, CODEX_HOOK_COMMANDS,
    AntigravityAdapter, ClaudeCodeAdapter, CodexAdapter,
)
from episodic_ctx.harnesses.base import load_json, owned_http_hook
from episodic_ctx.harnesses.claude_code import CLAUDE_HOOK_COMMANDS
from episodic_ctx.llm.backends import AntigravityBackend, create_backend, resolve_cli_binary
from episodic_ctx.llm.backends.codex_cli import resolve_codex_configured_model
from episodic_ctx.models import utc_now_iso
from episodic_ctx.storage.scope import ScopeManager

DiagnosticSeverity = Literal["ok", "info", "warn", "fail"]
Category = Literal["daemon", "executables", "hosts", "config_backend", "safety", "ledger"]


@dataclass
class DiagnosticItem:
    id: str
    category: Category
    severity: DiagnosticSeverity
    title_en: str
    title_zh: str
    detail_en: str
    detail_zh: str
    remediation_en: str = ""
    remediation_zh: str = ""
    command: str = ""
    fix_action: str | None = None
    fix_via_http: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    version: str
    generated_at: str
    platform: str
    python_version: str
    overall: DiagnosticSeverity
    counts: dict[str, int]
    items: list[DiagnosticItem]
    fixable_actions: list[str]
    legacy_checks: dict[str, Any]


FIX = "memcard doctor --fix"
HTTP_ACTIONS = frozenset({"ensure_home_runtime", "repair_installed_hooks"})


def live_state(home):
    return lifecycle.live_state(home, timeout=.5)


def _daemon(home, state, add):
    if not state:
        if (home / "daemon.json").exists():
            add("daemon.stale_state", "daemon", "warn", "Daemon", "后台服务",
                "Health check failed or PID changed.", "健康检查失败或进程号不匹配。",
                action="clean_stale_daemon_state")
        else:
            add("daemon.offline", "daemon", "warn", "Daemon", "后台服务",
                "No running service found.", "未发现运行中的服务。",
                command="memcard daemon start", action="start_daemon")
    elif state.build_id != lifecycle.compute_code_build_id():
        add("daemon.build_drift", "daemon", "warn", "Daemon", "后台服务",
            "Running code differs from disk.", "运行版本与磁盘代码不一致。",
            command="memcard daemon restart", action="restart_daemon")
    else:
        add("daemon.liveness", "daemon", "ok", "Daemon", "后台服务",
            f"Current build on port {state.port}.", f"版本一致，端口 {state.port}。")
    token = ""
    with suppress(OSError, UnicodeError):
        token = (home / "local.token").read_text("utf8").strip()
    neutral = (home / "tmp/neutral_cwd").is_dir()
    en, zh = "Local token missing or empty.", "本地令牌缺失或为空。"
    if token:
        en, zh = ("Runtime ready.", "运行目录就绪。") if neutral else (
            "Neutral working directory missing.", "缺少隔离工作目录。")
    add("daemon.runtime", "daemon", "ok" if token and neutral else
        "warn" if home.exists() and not token else "info", "Runtime", "运行目录",
        en, zh,
        action=None if neutral and token else "ensure_home_runtime",
        meta=dict(token_present=bool(token), neutral_ready=neutral))


def _json(path):
    try:
        data = load_json(path)
        if isinstance(data, dict):
            return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _records(value):
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _executable(command):
    if not isinstance(command, str) or not command or "\0" in command:
        return False
    if command.replace("\\", "/").startswith("//"):
        return False
    path = Path(command)
    if path.is_absolute():
        return path.is_file() and os.access(path, os.X_OK)
    return path.name == command and bool(shutil.which(command))


@dataclass
class HostCheck:
    name: str
    adapter: Any
    installed: bool
    registered: bool
    problem: str = ""
    app: bool = False
    http: bool = False

    @property
    def repairable(self):
        return self.installed and self.problem in {"files", "path", "disabled", "drift"}


def _antigravity(adapter):
    manifest = _json(adapter.plugin_json_path)
    server = _mapping(_mapping(_json(adapter.mcp_config_path).get("mcpServers")).get("memcard"))
    hooks = _mapping(_json(adapter.hooks_path).get("memcard"))
    command = server.get("command")
    prefix = f'"{command}"' if " " in str(command) else str(command)
    registered = bool(command) and all(
        any(h.get("type") == "command" and h.get("command") == cmd.replace("memcard", prefix, 1)
            for h in _records(hooks.get(event)))
        for event, cmd in ANTIGRAVITY_HOOK_COMMANDS.items())
    problem = ""
    if (not manifest or not adapter.rules_path.is_file() or not server or not hooks
            or not isinstance(server.get("args"), list) or server["args"][:1] != ["mcp"]):
        problem = "files"
    elif not registered or not _executable(command):
        problem = "path"
    return HostCheck("antigravity", adapter, adapter.plugin_dir.is_dir(), registered, problem)


def _standard_host(user, state, codex):
    if codex:
        adapter = CodexAdapter(home_dir=user)
        path, commands = adapter.hooks_path, CODEX_HOOK_COMMANDS
        config = {}
        with suppress(ValueError, OSError, RecursionError):
            config = tomllib.loads(adapter.config_toml_path.read_text("utf-8-sig"))
        servers = _mapping(config.get("mcp_servers"))
        features = _mapping(config.get("features"))
        enabled = features.get("hooks", features.get("codex_hooks")) is True
    else:
        adapter = ClaudeCodeAdapter(home_dir=user)
        path, commands = adapter.settings_path, CLAUDE_HOOK_COMMANDS
        servers = _mapping(_json(user / ".claude.json").get("mcpServers"))
        enabled = True
    hooks = _mapping(_json(path).get("hooks"))
    found, valid = set(), set()
    http = drift = ambiguous = False
    for event, cmd in commands.items():
        suffix = "/internal/hook/" + cmd.split()[-1]
        for group in _records(hooks.get(event)):
            for h in _records(group.get("hooks")):
                if h.get("command") == cmd:
                    found.add(event)
                    if h.get("type", "command") == "command":
                        valid.add(event)
                elif not codex and h.get("type") == "http" and re.fullmatch(
                        r"http://127\.0\.0\.1:[0-9]+" + suffix, str(h.get("url"))):
                    found.add(event)
                    if not owned_http_hook(h, suffix):
                        ambiguous = True
                        continue
                    valid.add(event)
                    http = True
                    if state and (h["url"] != state.base_url + suffix or
                                  _mapping(h.get("headers")).get(lifecycle.TOKEN_HEADER) != state.token):
                        drift = True
    entry = _mapping(servers.get("memcard"))
    registered = len(found) == len(commands)
    problem = ""
    if ambiguous and not http and len(valid) != len(commands):
        problem = "ambiguous"
    elif not enabled:
        problem = "disabled"
    elif len(valid) != len(commands) or not entry:
        problem = "files"
    elif entry.get("command") != "memcard" and not _executable(entry.get("command")):
        problem = "custom"
    elif not isinstance(entry.get("args"), list) or entry["args"][:1] != ["mcp"]:
        problem = "custom"
    elif drift:
        problem = "drift"
    args = entry.get("args")
    return HostCheck("codex" if codex else "claude", adapter,
                     bool(valid) or "memcard" in servers, registered, problem,
                     isinstance(args, list) and "--app" in args, http)


def inspect_hosts(user, cwd, state):
    if cwd is not None:
        local = AntigravityAdapter(home_dir=user, workspace_dir=cwd)
        if local.plugin_dir.is_dir():
            yield _antigravity(local)
    yield _antigravity(AntigravityAdapter(home_dir=user))
    yield _standard_host(user, state, True)
    yield _standard_host(user, state, False)


def _hosts(user, cwd, state, add):
    legacy = {}
    problems = {
        "ambiguous": ("HTTP hook ownership unclear.", "HTTP Hook 归属不明确。"),
        "custom": ("Custom MCP command or arguments invalid.", "自定义 MCP 命令或参数无效。"),
        "files": ("Incomplete plugin, hooks or MCP configuration.", "插件文件、Hook 或 MCP 配置不完整。"),
        "path": ("Executable missing or hook command mismatch.", "可执行文件失效或 Hook 命令不匹配。"),
        "disabled": ("Codex hooks are disabled.", "Codex 未开启 Hook。"),
        "drift": ("HTTP hook port or token is stale.", "HTTP Hook 端口或令牌已过期。"),
    }
    for check in inspect_hosts(user, cwd, state):
        name = check.name
        title = {"codex": "Codex", "claude": "Claude Code", "antigravity": "Antigravity"}[name]
        key = "hooks." + name
        if name in legacy:
            if not check.installed:
                continue
            key += ".global"
            title += " (global)"
        legacy.setdefault(name, check.registered)
        if not check.installed:
            detected = check.adapter.detect()[0]
            add(key, "hosts", "info", title, title,
                "MemCard optional." if detected else "Host not detected.",
                "可按需安装 MemCard。" if detected else "未检测到宿主。",
                command=f"memcard install --target {name}" if detected else "")
        elif check.problem:
            manual = not check.repairable
            add(key, "hosts", "warn" if check.problem == "drift" else "fail",
                title, title.replace("(global)", "（全局）"), *problems[check.problem],
                "Check custom settings before reinstalling." if manual else "",
                "请先核对自定义配置再重新安装。" if manual else "",
                action=None if manual else "repair_installed_hooks")
        else:
            add(key, "hosts", "ok", title, title.replace("(global)", "（全局）"), "Hooks and MCP ready.", "Hook 与 MCP 就绪。",
                "Confirm /hooks trust once." if name == "codex" else "",
                "首次安装后请在 /hooks 确认信任。" if name == "codex" else "")
    return legacy


def _config(home, add):
    try:
        cfg = lifecycle.companion_config(home)
        # Pydantic accepts arbitrary strings. Reject values unsafe for OS
        # environment or file lookups before invoking any backend probe.
        for name in ("primary", "gatekeeper"):
            env = getattr(cfg.models, name).api_key_env
            if "\0" in env or "=" in env:
                raise ValueError("api_key_env")
        for name in ("claude_binary", "codex_binary", "antigravity_binary"):
            value = getattr(cfg.backend, name)
            if "\0" in value or value.startswith(("\\\\", "//")):
                raise ValueError(name)
    except (yaml.YAMLError, OSError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        location = "config.yaml"
        if isinstance(exc, ValidationError):
            fields = ".".join(str(k) for k in exc.errors(include_input=False)[0]["loc"]
                              if isinstance(k, int) or re.fullmatch("[a-z_]+", str(k)))
            location += " / " + (fields or exc.title)
        elif type(exc) is ValueError and str(exc) in {
                "api_key_env", "claude_binary", "codex_binary", "antigravity_binary"}:
            location += " / " + str(exc)
        elif mark := getattr(exc, "problem_mark", None):
            location += f" L{mark.line + 1}"
        add("config.yaml", "config_backend", "fail", "Configuration", "配置文件",
            "Invalid configuration at " + location, "配置无效，位置 " + location,
            "Correct YAML or field values, then retry.", "请修正 YAML 或字段值后重试。")
        return build_memcard_default_config(memcard_home=home)
    add("config.yaml", "config_backend", "ok", "Configuration", "配置文件",
        "Valid settings or defaults.", "配置或默认值有效。")
    return cfg


def _ollama(url):
    try:
        base = httpx.URL(url)
        if base.scheme not in ("http", "https") or base.host not in ("127.0.0.1", "localhost", "::1"):
            return "info", "Non-local endpoint skipped.", "已跳过非本机地址。"
        # Construct from validated components only. Drop credentials, query and fragment.
        root = base.path.rstrip("/").removesuffix("/v1")
        target = httpx.URL(scheme=base.scheme, host=base.host, port=base.port, path=root + "/api/tags")
        httpx.get(target, trust_env=False, timeout=.5).raise_for_status()
        return "ok", "Local Ollama responded.", "本机 Ollama 已响应。"
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, OverflowError):
        return "warn", "Local Ollama unavailable.", "本机 Ollama 无响应。"


def _drivers(cfg, user, add):
    binary = shutil.which("memcard")
    add("cli.memcard_path", "executables", "ok" if binary else "warn", "MemCard", "MemCard",
        "On PATH." if binary else "memcard missing from PATH.",
        "PATH 可用。" if binary else "PATH 中未找到 memcard。",
        "" if binary else "Activate the virtual environment or add Scripts/bin to PATH.",
        "" if binary else "请激活虚拟环境或将 Scripts/bin 加入 PATH。")
    ag = asdict(asyncio.run(AntigravityBackend(cfg.backend).probe()))
    clis = dict(claude=shutil.which("claude"), codex=resolve_cli_binary("codex"), antigravity=ag)
    for name in ("claude", "codex", "antigravity"):
        found = ag["available"] if name == "antigravity" else clis[name]
        en, zh = ("CLI available.", "命令行可用。") if found else ("Optional CLI absent.", "未安装可选命令行。")
        if name == "antigravity" and not found:
            en = "Antigravity Desktop uses native zero-key memcard_commit_card in chat. No agy required."
            zh = "桌面版 Antigravity 默认在对话内调用 memcard_commit_card 原生免 Key 封卡，无需安装 agy。"
        add("cli." + name, "executables", "ok" if found else "info", name.title(), name.title(), en, zh)

    # Avoid a fallback read from the process user's Codex configuration.
    for tier in ("primary", "lightweight"):
        key = f"codex_{tier}_model"
        if getattr(cfg.backend, key).strip().lower() in ("", "auto"):
            model = resolve_codex_configured_model(codex_home=user / ".codex")
            setattr(cfg.backend, key, model if model and model.lower() != "auto" else "cli_default")
    probe = asdict(asyncio.run(create_backend(cfg, llm_client=None).probe()))
    # Keep the six-check probe shape without echoing endpoint userinfo,
    # query parameters or secrets embedded in custom endpoint paths.
    if " url=" in probe["detail"]:
        probe["detail"] = re.sub(r" url=.* key_set=", " url=<configured> key_set=",
                                 probe["detail"], flags=re.S)
    provider = cfg.backend.provider
    advice = ()
    if provider == "auto":
        level = "ok" if clis["claude"] or clis["codex"] or ag["available"] else "info"
        en = "Zero-key companion, same-host only. Native memcard_commit_card or optional BYOK/Ollama."
        zh = "免 Key 伴生，按宿主隔离。可原生调用 memcard_commit_card，或选配 BYOK/Ollama。"
    elif provider == "ollama":
        level, en, zh = _ollama(cfg.backend.ollama_base_url)
        if level == "warn":
            advice = ("Start Ollama and check its port.", "请启动 Ollama 并检查端口。")
    elif provider == "byok_http":
        missing = [k for k in ("primary", "gatekeeper")
                   if not getattr(cfg.models, k).resolve_api_key().strip()]
        level = "warn" if missing else "ok"
        en, zh = "Keys configured.", "已配置密钥。"
        if missing:
            en, zh = "Missing key, no request sent: " + ", ".join(missing), "缺少密钥，未发起请求：" + ", ".join(missing)
            advice = ("Export the configured api_key_env variables or load .env.", "请设置 api_key_env 对应环境变量或加载 .env。")
    else:
        level = "ok" if probe["available"] else "info" if provider == "antigravity" else "warn"
        en, zh = ("Same-host CLI ready.", "同宿主命令行就绪。") if probe["available"] else (
            "Selected CLI missing. Check the same-host binary.", "指定命令行缺失，请核对同宿主程序路径。")
    add("backend.driver", "config_backend", level, provider, provider, en, zh, *advice)
    return clis, probe


def _breaker(home, add):
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", "from episodic_ctx.hook_entry import run_hook_cli; "
             "raise SystemExit(run_hook_cli(['codex','stop']))"],
            env={**os.environ, "MEMCARD_HOME": str(home), "MEMCARD_INTERNAL": "1"},
            stdin=subprocess.DEVNULL, capture_output=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ok = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    add("safety.recursion_breaker", "safety", "ok" if ok else "fail", "Recursion guard", "递归熔断",
        "Internal hook bypassed." if ok else "Guard failed. Check the Python installation.",
        "内部调用已跳过 Hook。" if ok else "熔断验证失败，请检查 Python 安装。")
    return ok


def _ledger(home, cwd, add, preview=False):
    path = home / "index.db"
    exists = path.is_file()
    writable = os.access(home, os.W_OK) and home.is_dir()
    pid = branch = ""
    if cwd:
        with suppress(OSError, ValueError, RuntimeError):
            scope = ScopeManager(None, memcard_home=home).resolve_scope(cwd)
            pid, branch = scope.project_id, scope.git_branch
    errors = {}
    latest = ""
    try:
        # No migrations, project registration or temp write. Avoid creating WAL sidecars.
        uri = path.resolve().as_uri() + "?mode=ro"
        wal = home / "index.db-wal"
        immutable = preview or not wal.exists()
        if immutable:
            uri += "&immutable=1"
        with closing(sqlite3.connect(uri if exists else ":memory:", uri=True, timeout=.5)) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            if exists and immutable:
                # Immutable connections report DELETE even for a checkpointed WAL database.
                # SQLite header offsets 18 and 19 hold the write/read format versions.
                with path.open("rb") as stream:
                    stream.seek(18)
                    if stream.read(2) == b"\x02\x02":
                        mode = "wal"
            healthy = conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_events'").fetchone():
                for event, stamp in conn.execute(
                        "SELECT event_type, created_at FROM audit_events ORDER BY id DESC LIMIT 50"):
                    if isinstance(event, str) and re.search("error|fail|fallback|conflict", event, re.I):
                        key = event if re.fullmatch(r"[a-zA-Z_.-]{1,64}", event) else "other_error"
                        errors[key] = errors.get(key, 0) + 1
                        if isinstance(stamp, str) and re.fullmatch(r"[0-9T: .+Z-]{10,40}", stamp):
                            latest = max(stamp, latest)
    except (sqlite3.Error, OSError):
        mode, healthy = "unknown", False
    level = "fail" if not healthy or (home.exists() and not writable) else "ok" if exists else "info"
    en, zh = ("Database not initialized.", "账本尚未初始化。") if not exists else (
        f"Integrity OK ({mode}).", f"完整性正常（{mode}）。")
    if level == "fail":
        en, zh = "Database check or write access failed.", "账本检查失败或目录不可写。"
    elif preview and exists and wal.exists():
        level = "info"
        en, zh = "Preview covers checkpointed data only.", "预演只检查已写回主库的数据。"
    add("ledger.sqlite", "ledger", level, "SQLite", "账本", en, zh,
        "Check permissions and backups." if level == "fail" else "",
        "请检查权限及备份。" if level == "fail" else "",
        meta=dict(writable=writable, exists=exists, journal_mode=mode, project_id=pid, branch=branch))
    total = sum(errors.values())
    add("ledger.recent_errors", "ledger", "warn" if errors else "ok" if exists and healthy else "info",
        "Recent events", "近期事件", f"{total} issues in last 50 events.", f"最近 50 条事件中有 {total} 条异常。",
        "Review local audit records." if errors else "", "请在本机查看审计记录。" if errors else "",
        meta=dict(counts=errors, latest=latest, total=total))
    return dict(writable=writable, integrity="ok" if healthy else "failed", project_id=pid)


def run_diagnostics(*, home_dir=None, memcard_home=None, cwd=None, preview=False):
    user, home = home_dir or Path.home(), memcard_home or get_memcard_home()
    items = []

    def add(key, category, level, title, zh_title, en, zh, advice="", zh_advice="",
            *, action=None, command="", meta=None):
        items.append(DiagnosticItem(key, category, level, title, zh_title, en, zh, advice, zh_advice,
                                    command or (FIX if action else ""), action, action in HTTP_ACTIONS, meta or {}))

    state = live_state(home)
    _daemon(home, state, add)
    cfg = _config(home, add)
    clis, backend = _drivers(cfg, user, add)
    hooks = _hosts(user, cwd, state, add)
    if preview:
        add("safety.recursion_breaker", "safety", "info", "Recursion guard", "递归熔断",
            "Preview skips subprocess checks.", "预演跳过子进程检查。")
    checks = dict(daemon=state.base_url if state else "offline", clis=clis,
                  hooks=hooks, recursion_breaker=False if preview else _breaker(home, add),
                  backend=backend, ledger=_ledger(home, None if preview else cwd, add, preview))
    counts = {s: sum(i.severity == s for i in items) for s in ("ok", "info", "warn", "fail")}
    overall = "fail" if counts["fail"] else "warn" if counts["warn"] else "ok"
    actions = list(dict.fromkeys(i.fix_action for i in items if i.fix_action))
    return DiagnosticReport(__version__, utc_now_iso(), platform.system(), platform.python_version(),
                            overall, counts, items, actions, checks)


_SECRET = re.compile(
    r"(?i)(?:Bearer\s+|(?:X-MemCard-Token|api[_-]?key|secret|token)\s*[:=]\s*)\S+"
    r"|sk-[\w-]{8,}|AIza[\w-]{16,}|ghp_[a-z0-9]+|[0-9a-f]{32,}")


def redact_text(text: str, *, secrets_to_mask=(), paths_to_mask=(), usernames_to_mask=()):
    for secret in secrets_to_mask:
        if secret:
            text = text.replace(secret, "<REDACTED>")
    text = _SECRET.sub("<REDACTED>", text)
    paths = paths_to_mask if isinstance(paths_to_mask, dict) else {p: "<PATH>" for p in paths_to_mask}
    for path, replacement in sorted(paths.items(), key=lambda x: -len(str(x[0]))):
        if path:
            pattern = re.escape(str(path).replace("\\", "/")).replace("/", r"[\\/]")
            text = re.sub(pattern, replacement, text, flags=re.I)
    for username in sorted({str(u) for u in usernames_to_mask if u}, key=len, reverse=True):
        escaped = re.escape(username)
        if len(username) >= 3:
            pattern = r"(?<![A-Za-z0-9])" + escaped + r"(?![A-Za-z0-9])"
        else:
            pattern = r"(?<=[\\/])" + escaped + r"(?=[\\/]|$)"
        text = re.sub(pattern, "<USER>", text, flags=re.I)
    return text


def build_redacted_bundle(report, *, home_dir=None, memcard_home=None, project_root=None):
    user, home = home_dir or Path.home(), memcard_home or get_memcard_home()
    paths = {user: "<HOME>", home: "<MEMCARD_HOME>", project_root: "<PROJECT_ROOT>"}
    usernames = [user.name, Path.home().name]
    with suppress(OSError, AttributeError):
        usernames.append(os.getlogin())
    secrets = []
    with suppress(OSError, UnicodeError):
        secrets.append((home / "local.token").read_text("utf8").strip())
    # Never serialize legacy probes, event names, branch names, arbitrary metadata or exception text.
    items = []
    for item in report.items:
        fields = {key: redact_text(getattr(item, key), paths_to_mask=paths,
                                   secrets_to_mask=secrets, usernames_to_mask=usernames)
                  for key in ("title_en", "detail_en", "remediation_en", "command")}
        safe = {k: v for k, v in item.meta.items() if k in
                ("writable", "exists", "token_present", "neutral_ready", "total") and type(v) in (bool, int)}
        items.append(dict(id=item.id, category=item.category, severity=item.severity,
                          fix_action=item.fix_action, meta=safe, **fields))
    return dict(schema="memcard.diagnostics.bundle.v1", version=report.version,
                generated_at=report.generated_at, platform=report.platform, python_version=report.python_version,
                overall=report.overall, counts=report.counts, items=items,
                summary_flags=dict(fixable=bool(report.fixable_actions),
                                   requires_cli=any(a not in HTTP_ACTIONS for a in report.fixable_actions)))
