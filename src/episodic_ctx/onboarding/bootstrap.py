"""Explicit, project-bound history onboarding. No background discovery."""
import asyncio
import hashlib
import io
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from episodic_ctx.harnesses.base import parse_log
from episodic_ctx.models import GateDecision
from episodic_ctx.rhythm.estimator import AdaptiveRhythmEstimator
from episodic_ctx.rhythm.wake_policy import BREAK_ICE_KEYWORDS
from episodic_ctx.storage.sqlite_repo import clean_preview


@dataclass(frozen=True)
class DiscoveredTranscript:
    source_harness: str
    external_session_id: str
    transcript_path: str
    cwd: str
    turn_count: int
    prose_tokens: int
    modified_at: float
    preview_title: str
    already_imported: bool
    rhythm_calibrated: bool
    content_sha256: str = ""


class HistoryChanged(ValueError):
    """The selected log or its project/track binding changed."""


def _local(path):
    # Reject network/device names before filesystem calls, including on Windows.
    return not str(path).replace(chr(92), "/").startswith("//")


def _same_path(first, second):
    if not first or not second:
        return False
    a, b = str(first), str(second)
    if os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b)):
        return True
    if not (_local(a) and _local(b)):
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def _belongs_to_project(candidate_cwd, canonical_root):
    try:
        if not candidate_cwd or not _local(candidate_cwd) or not Path(candidate_cwd).is_absolute():
            return False
        path, root = (os.path.normcase(str(Path(x).resolve())) for x in (candidate_cwd, canonical_root))
        return os.path.commonpath([path, root]) == root
    except (OSError, RuntimeError, ValueError, TypeError):
        return False


def _evidence(event, host):
    if not isinstance(event, dict):
        return {}, None
    if event.get("type") in ("session_meta", "turn_context"):
        data = event.get("payload")
        if isinstance(data, dict):
            return data, data.get("id") if event["type"] == "session_meta" else None
    return event, event.get("sessionId") if host == "claude_code" else None


def _snapshot(path, host, root, external=None):
    """Header gate first, then validate and parse exactly the same local bytes."""
    if not _local(path) or path.resolve(strict=True) != path or path.is_symlink():
        raise HistoryChanged()
    cwd = None
    checked = set()
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        if stat.st_nlink != 1 or not os.path.samestat(stat, path.stat()):
            raise HistoryChanged()
        header_size = 5 if host == "codex" else 10
        header = []
        for line in islice(stream, header_size):
            header.append(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if host == "codex" and (not isinstance(event, dict) or event.get("type") not in ("session_meta", "turn_context")):
                continue
            data, identity = _evidence(event, host)
            if identity:
                external = identity
            if "cwd" in data:
                cwd = data["cwd"]
                if not _belongs_to_project(cwd, root):
                    raise HistoryChanged()
                checked.add(cwd)
        if not cwd and host != "antigravity":
            raise HistoryChanged()
        if external and not isinstance(external, str):
            raise HistoryChanged()
        external = external or path.stem
        raw = b"".join(header) + stream.read()
        if len(raw) != stat.st_size or os.fstat(stream.fileno()).st_mtime_ns != stat.st_mtime_ns:
            raise HistoryChanged()
    for line in io.BytesIO(raw):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        data, identity = _evidence(event, host)
        if identity and identity != external:
            raise HistoryChanged()
        if "cwd" in data and data["cwd"] not in checked:
            if not _belongs_to_project(data["cwd"], root):
                raise HistoryChanged()
            checked.add(data["cwd"])
    return cwd or root, external, raw


def discover_project_transcripts(repo, scope, *, codex_home=None, claude_home=None,
                                 extra_paths=None, max_files=20):
    rows = repo.bootstrap_inventory(scope.project_id) if repo else []
    known = {}
    candidates = {}
    root = scope.canonical_root

    def add(path, host, external=None, directory=None):
        try:
            if not _local(path) or path.suffix.lower() != ".jsonl" or path.is_symlink():
                return
            path = path.resolve(strict=True)
            if directory and not path.is_relative_to(directory):
                return
            if path.is_file() and path.suffix.lower() == ".jsonl":
                candidates[path] = (path.stat().st_mtime, host, external)
        except (OSError, RuntimeError, ValueError):
            return

    for path in extra_paths or ():
        add(Path(path), "antigravity")
    for host, directory, pattern in (
        ("codex", Path(codex_home or Path.home()/".codex")/"sessions", "rollout-*.jsonl"),
        ("claude_code", Path(claude_home or Path.home()/".claude")/"projects", "*.jsonl"),
    ):
        if not _local(directory) or not directory.is_dir():
            continue
        # Never descend through a linked host history directory or subdirectory.
        def linked(p):
            return p.is_symlink() or getattr(p, "is_junction", lambda: False)()
        if linked(directory) or linked(directory.parent):
            continue
        directory = directory.resolve()
        for parent, dirs, files in os.walk(directory):
            dirs[:] = [name for name in dirs if not linked(Path(parent)/name)]
            for name in files:
                path = Path(parent)/name
                if path.match(pattern):
                    add(path, host, directory=directory)
    blocked = set()
    for host, external, path, branch, count, calibrated, tracked in rows:
        if branch != scope.git_branch and (scope.task_track or tracked):
            blocked.add((host, external))
            if path:
                blocked.add(Path(path))
                if _local(path):
                    try:
                        blocked.add(Path(path).resolve())
                    except (OSError, RuntimeError, ValueError):
                        pass
            continue
        if host == "antigravity" and path:
            existing = candidates.get(Path(path))
            if not existing or existing[1] == host:
                add(Path(path), host, external)
        imported, fitted = known.get((host, external), (False, False))
        known[host, external] = imported or bool(count), fitted or bool(calibrated)

    result = []
    seen = set()
    for path in sorted(candidates, key=lambda p: (-candidates[p][0], str(p)))[:200]:
        if len(result) >= max_files:
            break
        if path in blocked:
            continue
        modified, host, external = candidates[path]
        try:
            cwd, external, raw = _snapshot(path, host, root, external)
            key = host, external
            if key in blocked or key in seen:
                continue
            turns = parse_log(path, external, 0, 1, .75, snapshot=raw).turns
        except (OSError, RuntimeError, ValueError, TypeError):
            continue
        if turns:
            seen.add(key)
            title = next(filter(None, (clean_preview(t.user_content, 48) for t in turns)), "")
            result.append(DiscoveredTranscript(host, external, str(path), cwd, len(turns),
                sum(t.prose_token_estimate for t in turns), modified, title, *known.get(key, (False, False)), hashlib.sha256(raw).hexdigest()))
    return result


def extract_bootstrap_episodes(turns, *, default_max_turns=12, default_max_prose=8000):
    samples = []
    n = tokens = 0
    for turn in turns:
        text = turn.user_content.lower()
        close = any(word in text for word in ("定稿", "就这么定", "搞定了", "先这样", "done", "ship it", "looks good"))
        if not close and any(word in text for word in (*BREAK_ICE_KEYWORDS, "重写", "rewrite")):
            if n >= 2:
                samples.append((n, tokens))
            n = tokens = 0
        n += 1
        tokens += turn.prose_token_estimate
        if close or n >= default_max_turns or tokens >= default_max_prose:
            if n >= 2:
                samples.append((n, tokens))
            n = tokens = 0
    if n >= 2:
        samples.append((n, tokens))
    return samples


def _read(item, scope):
    path = Path(item.transcript_path)
    try:
        cwd, external, raw = _snapshot(path, item.source_harness, scope.canonical_root, item.external_session_id)
        if (cwd, external) != (item.cwd, item.external_session_id) or hashlib.sha256(raw).hexdigest() != item.content_sha256:
            raise HistoryChanged()
        return parse_log(path, external, 0, 1, .75, snapshot=raw)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise HistoryChanged("Transcript changed. Discover again.") from exc


def _session(repo, scope, item, path=None):
    return repo.find_or_create_harness_session(scope.project_id, scope.git_branch,
        item.source_harness, item.external_session_id, path)


def _flags(repo, scope, item):
    rows = []
    for row in repo.bootstrap_inventory(scope.project_id):
        same_session = tuple(row[:2]) == (item.source_harness, item.external_session_id)
        same_path = _same_path(row[2], item.transcript_path)
        if (same_session or same_path) and row[3] != scope.git_branch and (scope.task_track or row[6]):
            raise HistoryChanged("Track changed")
        if same_session and row[2] and not same_path:
            raise HistoryChanged("Session path changed")
        if same_session:
            rows.append(row)
    return any(r[4] for r in rows), any(r[5] for r in rows)


def _modified_iso(item) -> str:
    return datetime.fromtimestamp(float(item.modified_at), tz=timezone.utc).isoformat()


def _offline(repo, scope, items, task_type, calibrate, latest, limit):
    # Choose once from the preview, never fall through to an older conversation
    # when another process wins the race to import the selected session.
    target = next((i for i in items if not i.already_imported), None) if latest else None
    samples = {}
    active = None
    for item in items:
        if item != target and (not calibrate or _flags(repo, scope, item)[1]):
            continue
        parsed = _read(item, scope)
        if item == target:
            active = parsed
        if calibrate:
            samples[item] = extract_bootstrap_episodes(parsed.turns)

    estimator = AdaptiveRhythmEstimator(repo)
    sessions = added = 0
    imported = None
    with repo.fold_transaction():
        for item, episodes in samples.items():
            if not episodes or _flags(repo, scope, item)[1]:
                continue
            was_imported = _flags(repo, scope, item)[0]
            sid = _session(repo, scope, item).session_id
            for n, tokens in episodes:
                estimator.record_natural_closure(task_type=task_type, project_id=scope.project_id,
                    session_id=sid, trigger_kind="bootstrap", turns_count=n, prose_tokens=tokens, weight=.6)
            if not was_imported:
                repo.set_session_updated_at(sid, _modified_iso(item))
            sessions += 1
            added += len(episodes)
        if active:
            imported = _import(repo, scope, target, limit, active)
        baseline = estimator.get_baseline(task_type)
    return dict(calibrated_sessions=sessions, observations_added=added, t_hat=baseline.t_hat,
                k_hat=baseline.k_hat, sample_count=baseline.sample_count, imported_session_id=imported)


def calibrate_rhythm_from_transcripts(repo, scope, items, *, task_type="engineering"):
    return _offline(repo, scope, items, task_type, True, False, 20)


def _import(repo, scope, item, limit, parsed):
    from episodic_ctx.harnesses.base import cursor_hash as compute_cursor_hash
    path = Path(item.transcript_path)
    boundary = compute_cursor_hash(path, parsed.new_offset) if path.is_file() else ""
    with repo.fold_transaction():
        if _flags(repo, scope, item)[0] or not parsed.turns:
            return None
        meta = _session(repo, scope, item, item.transcript_path)
        if repo.transcript_cursor(meta):
            return None
        sid = meta.session_id
        for t in parsed.turns[-limit:]:
            repo.append_turn(sid, t.user_content, t.assistant_content, raw_messages=t.raw_messages,
                             prose_token_estimate=t.prose_token_estimate, io_token_estimate=t.io_token_estimate)
        repo.advance_transcript(meta, parsed.new_offset)
        if boundary:
            with repo._connect() as db:
                db.execute("UPDATE sessions SET cursor_hash=? WHERE session_id=?", (boundary, sid))
        repo.update_session_host_tokens(sid, total_tokens=parsed.host_total_tokens,
            delta_tokens=parsed.host_delta_tokens, context_tokens=parsed.host_context_tokens,
            context_window=parsed.host_context_window, host_model=parsed.host_model)
        # Preserve the log's true historical mtime so importing an older session
        # never hijacks a currently active conversation on the same branch.
        repo.set_session_updated_at(sid, _modified_iso(item))
        return sid


@contextmanager
def _fold_slot(repo, scope, item):
    """Nonblocking process lock. Closing the handle also releases it after a crash."""
    key = json.dumps([scope.project_id, item.source_harness, item.external_session_id])
    directory = repo.db_path.parent / "bootstrap-locks"
    directory.mkdir(exist_ok=True)
    with (directory / hashlib.sha256(key.encode()).hexdigest()).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
        else:
            yield True


def _fold_input(repo, scope, item):
    parsed = _read(item, scope)
    with repo.fold_transaction():
        imported, _ = _flags(repo, scope, item)
        if not imported:
            _import(repo, scope, item, item.turn_count, parsed)
        meta = _session(repo, scope, item)
        if not _same_path(meta.transcript_path, item.transcript_path):
            return None, []
        turns = repo.get_active_turns(meta.session_id)
        if not turns or meta.transcript_offset != parsed.new_offset or len(turns) > len(parsed.turns):
            return None, []
        # A live Hook may have appended other material since authorization.
        for current, source in zip(turns, parsed.turns[-len(turns):]):
            if (current.user_content, current.assistant_content, current.raw_messages) != (
                    source.user_content, source.assistant_content, source.raw_messages):
                return None, []
        return meta.session_id, turns


async def apply_bootstrap(engine, manager, scope, items, *, calibrate_rhythm=True,
                          import_latest_active=True, fold_cards=False, max_fold_sessions=1, max_active_turns=20):
    from episodic_ctx.daemon.routes_hooks import scoped_engine, fold_branch

    repo = manager.repo
    items = sorted(items, key=lambda i: -i.modified_at)
    project_profile = repo.get_project_profile(scope.project_id)
    result = await asyncio.to_thread(_offline, repo, scope, items, project_profile, calibrate_rhythm,
                                     import_latest_active, max(1, min(20, max_active_turns)))
    skipped = []
    folded = []
    for item in items[:max(0, min(max_fold_sessions, 3))] if fold_cards else ():
        host = item.source_harness
        with _fold_slot(repo, scope, item) as acquired:
            if not acquired:
                skipped.append(f"{host}: fold in progress")
                continue
            view = scoped_engine(engine, manager, scope, host)
            lane = {"codex_cli": "codex", "claude_cli": "claude_code", "antigravity": "antigravity"}
            try:
                available = (lane.get(getattr(view.backend, "name", ""), host) == host
                             and hasattr(view.backend, "probe") and (await view.backend.probe()).available)
            except (OSError, RuntimeError, ValueError):
                available = False
            if not available:
                skipped.append(f"{host}: use memcard_commit_card or configure BYOK/Ollama")
                continue
            sid, turns = await asyncio.to_thread(_fold_input, repo, scope, item)
            decision = GateDecision(should_fold=True, is_close=True, topic_shift=False, complexity="high",
                                    trigger_source="manual_cmd", reason="bootstrap")
            if turns and sid not in view._in_flight_folds and await fold_branch(
                    view, manager, scope, sid, decision, turns, historical=True):
                folded.append(sid)
            else:
                skipped.append(f"{host}: no eligible history or already folding")
    return dict(result, folded_sessions=folded, skipped_folds=skipped)
