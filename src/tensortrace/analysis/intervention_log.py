"""Intervention logs (Part II section 15).

A machine-readable trace of everything the session did — breakpoint hits,
edits applied, replays and their downstream deltas — consumable by analysis
scripts for quantitative follow-up ("how often did disabling neuron 1342
change the top-1 logit?").

Entries are JSON objects with a ``type`` tag; :meth:`write` dumps the whole
log to a JSON file (newline-delimited on request).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class InterventionLog:
    """Append-only machine-readable trace of interventions and effects."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    # ------------------------------------------------------------ recording

    def _append(self, kind: str, **fields) -> dict:
        entry: dict[str, Any] = {
            "type": kind,
            "timestamp": time.time(),
            **fields,
        }
        self.entries.append(entry)
        return entry

    def record_breakpoint(self, point, label: str = "") -> dict:
        return self._append("breakpoint", point=[point.token_pos,
                                                 point.layer,
                                                 point.op.name],
                            label=label)

    def record_edit(self, record, source: str = "manual") -> dict:
        from tensortrace.edits.script import record_to_dict

        return self._append("edit", source=source, record=record_to_dict(record))

    def record_rule_fire(self, record) -> dict:
        return self.record_edit(record, source="rule")

    def record_chain(self, name: str, n_links: int) -> dict:
        return self._append("chain", name=name, n_links=n_links)

    def record_replay(self, branch: str, checkpoint_kv: int,
                      max_new_tokens: int) -> dict:
        return self._append("replay", branch=branch,
                            checkpoint_kv=checkpoint_kv,
                            max_new_tokens=max_new_tokens)

    def record_diff(self, summary: str, flips: int, tokens: int) -> dict:
        return self._append("diff", summary=summary, flips=flips, tokens=tokens)

    def record_divergence(self, layer: int, norm: float, token_pos: int) -> dict:
        return self._append("divergence", layer=layer, norm=norm,
                            token_pos=token_pos)

    def record_nonfinite(self, point, tensor: str, channels: list[int]) -> dict:
        return self._append("nonfinite",
                            point=[point.token_pos, point.layer, point.op.name],
                            tensor=tensor, channels=channels)

    # ------------------------------------------------------------ output

    def write(self, path: str | Path, *, ndjson: bool = False) -> None:
        path = Path(path)
        if ndjson:
            path.write_text("\n".join(json.dumps(e) for e in self.entries))
        else:
            path.write_text(json.dumps(self.entries, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "InterventionLog":
        text = Path(path).read_text()
        if text.lstrip().startswith("["):
            entries = json.loads(text)
        else:
            entries = [json.loads(line) for line in text.splitlines() if line.strip()]
        log = cls()
        log.entries = entries
        return log

    def __len__(self) -> int:
        return len(self.entries)
