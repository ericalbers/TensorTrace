"""Writing an edited copy of a model file.

Everything is copied byte for byte except the changed tensors. Those are
stored in their original format where this library can write it; it cannot
write the others (Q4_K, Q2_K, IQ4_XS, ...), so such tensors become Q8_0, which is
more precise and larger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from gguf import GGUFValueType, GGUFWriter, quants
from gguf.constants import GGML_QUANT_SIZES
from gguf.constants import GGMLQuantizationType as Q

from .reader import GGUFFile

_WRITABLE = (Q.F32, Q.F16, Q.Q8_0, Q.Q4_0)


@dataclass
class ExportReport:
    path: Path
    n_bytes: int
    changed: list[str] = field(default_factory=list)
    stored_as: dict[str, tuple[str, str]] = field(default_factory=dict)  # format before, after
    error: float = 0.0        # largest relative rounding error of a changed tensor

    def summary(self) -> str:
        text = (f"wrote {self.path} ({self.n_bytes / 1e6:.0f} MB): "
                f"{len(self.changed)} tensors changed")
        moved = {pair for pair in self.stored_as.values() if pair[0] != pair[1]}
        if moved:
            text += ", stored as " + ", ".join(f"{b} instead of {a}" for a, b in sorted(moved))
        return text + f"; read back, rounding error at most {self.error:.2%}"


def _format_for(original: Q, columns: int) -> Q:
    if original in _WRITABLE:
        return original
    return Q.Q8_0 if columns % GGML_QUANT_SIZES[Q.Q8_0][0] == 0 else Q.F16


def export_model(gguf: GGUFFile, path: str | Path, read: Callable[[str], np.ndarray],
                 changed: Iterable[str], note: str = "",
                 stop: Callable[[], bool] = lambda: False, name: str = "") -> ExportReport | None:
    """Write ``gguf`` to ``path`` with the ``changed`` tensors taken from ``read``.

    ``note`` is added to the model's description; ``name`` replaces its name.

    The result is read back and checked before it gets its name, so ``path``
    only ever holds a complete file. Returns ``None`` if ``stop()`` came true.
    """
    path = Path(path)
    if len(gguf.paths) > 1 or gguf.stacked:
        raise ValueError("saving an edited copy is not supported yet for models that are split "
                         "into several files or that keep two weights in one tensor, as Qwen 4 "
                         "does; the edits work here, and a patch file can hold them")
    if path.exists() and path.samefile(gguf.path):
        raise ValueError("choose another name: the original model is never overwritten")
    changed = set(changed)
    report = ExportReport(path, 0, sorted(changed))
    partial = path.with_name(path.name + ".part")
    reader = gguf._reader
    writer = GGUFWriter(partial, arch=gguf.architecture, endianess=reader.endianess)
    try:
        for key, item in reader.fields.items():
            if key.startswith("GGUF.") or key == "general.architecture":
                continue        # the writer adds these itself
            value = item.contents()
            if key == "general.alignment":
                writer.data_alignment = int(value)
            if key == "general.description" and note:
                value, note = f"{value}\n{note}", ""
            if key == "general.name" and name:
                value, name = name, ""
            writer.add_key_value(key, value, item.types[0],
                                 item.types[-1] if item.types[0] == GGUFValueType.ARRAY else None)
        if note:
            writer.add_description(note)
        if name:
            writer.add_name(name)
        for tensor in reader.tensors:
            shape, dtype = tensor.data.shape, tensor.data.dtype
            n_bytes, kind = tensor.data.nbytes, tensor.tensor_type
            if tensor.name in changed:
                shape = gguf.tensor_infos[tensor.name].shape
                new = _format_for(Q(kind), shape[-1])
                report.stored_as[tensor.name] = (Q(kind).name, new.name)
                kind = new
                if new in (Q.F32, Q.F16):
                    dtype = np.dtype(np.float32 if new == Q.F32 else np.float16)
                    n_bytes = int(np.prod(shape)) * dtype.itemsize
                else:
                    shape = quants.quant_shape_to_byte_shape(shape, new)
                    dtype, n_bytes = np.dtype(np.uint8), int(np.prod(shape))
            writer.add_tensor_info(tensor.name, shape, dtype, n_bytes, kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in reader.tensors:
            if stop():
                return None
            data = tensor.data
            if tensor.name in changed:
                data = quants.quantize(read(tensor.name),
                                       Q[report.stored_as[tensor.name][1]])
            writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        writer.close()
        _check(gguf, partial, read, changed, report)
        report.n_bytes = partial.stat().st_size
        partial.replace(path)
        return report
    finally:
        writer.close()
        partial.unlink(missing_ok=True)


def _check(gguf: GGUFFile, path: Path, read, changed: set[str], report: ExportReport) -> None:
    with GGUFFile(path) as copy:
        if list(copy.tensor_infos) != list(gguf.tensor_infos):
            raise OSError("the written file does not have the same tensors")
        for name in gguf.tensor_infos:
            if name not in changed:
                if not np.array_equal(copy.read_tensor_bytes(name),
                                      gguf.read_tensor_bytes(name)):
                    raise OSError(f"{name} was not copied correctly")
                continue
            wanted, stored = read(name), copy.tensor(name).dequantize()
            error = float(np.linalg.norm(stored - wanted)
                          / max(float(np.linalg.norm(wanted)), 1e-12))
            if not error < 0.2:
                raise OSError(f"{name} lost too much precision ({error:.0%})")
            report.error = max(report.error, error)
