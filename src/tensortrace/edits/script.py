"""Edit scripts: declarative YAML/JSON import/export (Part II section 15).

A script is a declarative record of every edit — tensor, index, operation,
value, scope, lifetime, label, and the breakpoint/execution point under
which it was applied. Scripts can be loaded into a fresh session to
recreate an experiment, or edited by hand for batch sweeps.

Format (a JSON object with one key, ``edits``)::

    {
      "tensortrace": "0.2",
      "edits": [
        {
          "tensor": "blk.7.ffn_gate.weight",
          "index": [1342],
          "op": "ZERO",
          "value": 0.0,
          "scope": "WEIGHT",
          "lifetime": "SESSION",
          "label": "disable neuron 1342",
          "created_at": [3, "FFN_GATE", 7],
          "original_value": 0.123,
          "original_block_b64": null
        }
      ]
    }

``index`` entries are ints or ``{"start": .., "stop": .., "step": ..}``
objects. ``created_at`` is ``[token_pos, "OP_NAME", layer]``.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .records import EditOp, EditRecord, EditScope, Lifetime

IndexEntry = int | slice


def _encode_index(index: tuple[IndexEntry, ...]) -> list:
    out = []
    for entry in index:
        if isinstance(entry, int):
            out.append(entry)
        else:
            out.append({
                "start": entry.start,
                "stop": entry.stop,
                "step": entry.step if entry.step is not None else 1,
            })
    return out


def _decode_index(entries: list) -> tuple[IndexEntry, ...]:
    out = []
    for entry in entries:
        if isinstance(entry, int):
            out.append(entry)
        else:
            step = entry.get("step", 1)
            out.append(slice(entry.get("start"), entry.get("stop"),
                             step if step != 1 else None))
    return tuple(out)


def _encode_value(value: float | tuple[float, ...]):
    if isinstance(value, tuple):
        return list(value)
    return value


def _decode_value(value) -> float | tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    return float(value)


def record_to_dict(record: EditRecord) -> dict:
    return {
        "tensor": record.tensor,
        "index": _encode_index(record.index),
        "op": record.op.name,
        "value": _encode_value(record.value),
        "scope": record.scope.name,
        "lifetime": record.lifetime.name,
        "label": record.label,
        "created_at": [record.created_at.token_pos,
                       record.created_at.op.name,
                       record.created_at.layer],
        "original_value": record.original_value,
        "original_block_b64": (base64.b64encode(record.original_block).decode()
                               if record.original_block is not None else None),
    }


def record_from_dict(data: dict) -> EditRecord:
    from tensortrace.exec.events import ExecPoint, OpType

    token_pos, op_name, layer = data["created_at"]
    point = ExecPoint(layer=int(layer), op=OpType[op_name],
                      token_pos=int(token_pos))
    block_b64 = data.get("original_block_b64")
    return EditRecord(
        tensor=data["tensor"],
        index=_decode_index(data["index"]),
        op=EditOp[data["op"]],
        value=_decode_value(data["value"]),
        scope=EditScope[data["scope"]],
        lifetime=Lifetime[data["lifetime"]],
        label=data.get("label", ""),
        created_at=point,
        original_value=data.get("original_value"),
        original_block=(base64.b64decode(block_b64)
                        if block_b64 else None),
    )


def script_to_dict(records: list[EditRecord]) -> dict:
    return {"tensortrace": "0.2", "edits": [record_to_dict(r) for r in records]}


def script_from_dict(data: dict) -> list[EditRecord]:
    return [record_from_dict(entry) for entry in data.get("edits", [])]


def save_script(path: str | Path, records: list[EditRecord]) -> None:
    """Write a JSON (or YAML for .yaml/.yml paths) edit script."""
    path = Path(path)
    data = script_to_dict(records)
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("PyYAML is required for YAML scripts") from exc
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    else:
        path.write_text(json.dumps(data, indent=2))


def load_script(path: str | Path) -> list[EditRecord]:
    """Load an edit script (JSON or YAML)."""
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("PyYAML is required for YAML scripts") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    return script_from_dict(data)
