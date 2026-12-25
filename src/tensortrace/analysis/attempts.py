"""The log of patches that were scored with one file of tests.

It lies beside the tests (``tests.jsonl`` gets ``tests.log.jsonl``), one JSON
object per line, and holds each patch's operations in full, so that any of
them can be made into a patch file again.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


def log_path(tests: str | Path) -> Path:
    path = Path(tests)
    return path.with_name(path.stem + ".log.jsonl")


def settings(tests: str | Path, fingerprint: str, chat: bool, tokens: int,
             max_shift: float) -> dict:
    """What a score depends on besides the patch."""
    digest = hashlib.sha256(Path(tests).read_bytes()).hexdigest()[:16]
    return {"tests": digest, "model": fingerprint, "chat": bool(chat), "tokens": tokens,
            "max_shift": max_shift}


def attempt_key(ops: list[dict], used: dict) -> str:
    """The same for patches that do the same, however they came about."""
    plain = [{k: v for k, v in op.items() if k not in ("source", "found_at")} for op in ops]
    return hashlib.sha256(json.dumps([plain, used], sort_keys=True).encode()).hexdigest()[:16]


def read_attempts(tests: str | Path) -> list[dict]:
    """Every attempt, oldest first, numbered by ``id``. A line that was cut
    short, by a crash for example, is passed over."""
    path = log_path(tests)
    if not path.exists():
        return []
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            entry = json.loads(line)
            if {"key", "used", "ops", "result"} <= set(entry):
                out.append({**entry, "id": number})
        except (json.JSONDecodeError, TypeError):
            continue
    return out


def add_attempt(tests: str | Path, ops: list[dict], used: dict, model: dict,
                result: dict) -> int:
    """Append one; returns its ``id``."""
    path = log_path(tests)
    old = path.read_bytes() if path.exists() else b""
    entry = {"key": attempt_key(ops, used), "time": datetime.now().isoformat(timespec="seconds"),
             "used": used, "model": model, "ops": ops, "result": result}
    with open(path, "ab") as file:
        if old and not old.endswith(b"\n"):
            file.write(b"\n")
            old += b"\n"
        file.write((json.dumps(entry, ensure_ascii=False) + "\n").encode())
    return old.count(b"\n") + 1


def rank(result: dict) -> tuple:
    """Sorts better results first. Equal scores are told apart by the measures
    that move before a test flips, coarsely, then by which disturbs less."""
    change, keep = result.get("change", {}), result.get("keep", {})
    return (-result["score"], -round(change.get("next_p", 0.0), 1), keep.get("mean_shift_bits", 0.0))
