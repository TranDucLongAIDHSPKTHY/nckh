"""Test-split lock: the test split is opened ONCE, after the protocol and the configurations are locked.

- The evaluator (taxsem/eval/evaluator.py) refuses the "test" split unless a test session is open.
- Only `taxsem.experiments.final_test` opens a session, after checking that the protocol is frozen at stage "full".
- Every opening is recorded in results/test_registry.json (time, protocol hash, hash of the selection file).
  A completed run_id cannot be opened again unless a reason is given (--rerun-reason); the reason is recorded too.
"""

import contextlib
import datetime

from taxsem import common

REGISTRY = common.RESULT_DIR / "test_registry.json"
_SESSION = {"open": False, "run_id": None}


class TestSplitLocked(PermissionError):
    pass


def is_open():
    return bool(_SESSION["open"])


def require_open():
    if not _SESSION["open"]:
        raise TestSplitLocked("The test split is locked. It is opened once, through "
                              "`python -m taxsem.experiments.final_test`, after the protocol is frozen (stage full).")


def registry():
    return common.read_json(REGISTRY) if REGISTRY.is_file() else {}


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


@contextlib.contextmanager
def open_test(run_id, protocol_hash, selection_sha256, rerun_reason=None, registry_path=None):
    """Open a test session for one run_id. The registry is written before opening; the entry is marked completed when
    the block ends normally."""
    path = registry_path or REGISTRY
    book = common.read_json(path) if path.is_file() else {}
    entry = book.get(run_id)
    if entry and entry.get("status") == "completed" and not rerun_reason:
        raise TestSplitLocked("run_id {} already opened the test split at {}. It is not reopened; if this is unavoidable "
                              "(e.g. a machine failure), rerun with --rerun-reason and record it in report/RESEARCH_LOG.md."
                              .format(run_id, entry["opened_at"]))
    history = list(entry.get("history", [])) if entry else []
    if entry:
        history.append({k: entry.get(k) for k in ("opened_at", "status", "protocol_hash", "selection_sha256")})
    book[run_id] = {"opened_at": _now(), "status": "opened", "protocol_hash": protocol_hash,
                    "selection_sha256": selection_sha256, "rerun_reason": rerun_reason, "history": history}
    common.write_json(path, book)
    _SESSION.update(open=True, run_id=run_id)
    try:
        yield
        book = common.read_json(path)
        book[run_id]["status"] = "completed"
        book[run_id]["completed_at"] = _now()
        common.write_json(path, book)
    finally:
        _SESSION.update(open=False, run_id=None)


@contextlib.contextmanager
def _unit_test_override():
    """ONLY for tests/: opens the test split on synthetic data to check the evaluator."""
    _SESSION.update(open=True, run_id="unit-test")
    try:
        yield
    finally:
        _SESSION.update(open=False, run_id=None)
