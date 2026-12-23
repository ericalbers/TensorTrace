"""GGUF-compatible sidecar patch export (Part II section 15).

Session-scoped weight edits can be exported as a sidecar patch file that
llama.cpp-style tools can apply at load time, so an edit discovered
interactively in TensorTrace carries into production inference for
validation.

The patch is JSON and records, per edited element: the tensor, the
full-rank index, the operation, the override value, the *original*
dequantized value, the quantization type and block size, and the original
block bytes (base64) for exact revert. Receiving tools apply the same
override-after-dequantize semantics documented in section 10.1. The GGUF
file itself is never modified — all persistence is via the sidecar.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING

from .records import EditScope, Lifetime
from .script import record_to_dict

if TYPE_CHECKING:
    from tensortrace.edits.records import EditRecord
    from tensortrace.gguf import GGUFFile


def export_patch(records: list["EditRecord"], gguf: "GGUFFile",
                 path: str | Path) -> dict:
    """Write the session-scoped WEIGHT edits as a sidecar patch file."""
    weight_records = [r for r in records
                      if r.scope == EditScope.WEIGHT
                      and r.lifetime == Lifetime.SESSION]
    patch: dict = {
        "tensortrace": "0.2",
        "format": "tensortrace-sidecar-patch",
        "gguf": gguf.name,
        "architecture": getattr(gguf, "architecture", None),
        "semantics": "override-after-dequantize (Part II §10.1)",
        "edits": [],
    }
    for record in weight_records:
        entry = record_to_dict(record)
        info = gguf.tensor_infos.get(record.tensor)
        quantization = {"type": info.qtype.name if info is not None else None}
        if info is not None and info.is_quantized:
            quantization.update(block_size=info.block_size,
                                n_blocks=info.n_blocks)
        entry["quantization"] = quantization
        patch["edits"].append(entry)

    path = Path(path)
    path.write_text(json.dumps(patch, indent=2))
    return patch


def load_patch(path: str | Path) -> dict:
    """Read a sidecar patch file back (schema-preserving)."""
    return json.loads(Path(path).read_text())


def decode_patch_block(entry: dict) -> bytes | None:
    """Original block bytes of a patch entry, for exact revert."""
    b64 = entry.get("original_block_b64")
    return base64.b64decode(b64) if b64 else None
