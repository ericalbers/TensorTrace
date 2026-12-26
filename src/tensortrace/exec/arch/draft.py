"""What is known of a model before its family's own rules are applied."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile

    from ..roles import LayerRoles, Role


def lookup(gguf: "GGUFFile", key: str, arch: str, default: Any = None) -> Any:
    for prefix in (f"{arch}.", "llama.", "qwen2.", ""):
        value = gguf.get(prefix + key)
        if value is not None:
            return value
    return default


@dataclass
class Draft:
    """A family's ``rules`` may complete the layers and roles, and returns the
    fields of :class:`~tensortrace.exec.model.ModelDesc` that differ from the usual."""

    gguf: "GGUFFile"
    arch: str
    layers: list["LayerRoles"]
    roles: dict[str, tuple["Role", int]]
    unrecognized: list[str]
    hidden: int
    n_heads: int
    head_dim: int
    theta: float        # of the rotation
    stretch: float      # of the positions

    def lookup(self, key: str, default: Any = None) -> Any:
        return lookup(self.gguf, key, self.arch, default)
