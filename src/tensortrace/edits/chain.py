"""Chain tamping (Part II section 13): the chain tray and its application.

A **chain** is an ordered list of links — each one an operation on a tensor
element/slice. The tray collects links while the user explores (the Mark
tool), then applies them as a batch. Lifetime is dispatched uniformly by
scope (Part II §13): WEIGHT links become SESSION edits, ACTIVATION links
become TOKEN edits — weights persist for the session, activations only for
the token whose forward pass the chain is replayed into.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .records import EditOp, EditRecord, EditScope, Lifetime

IndexEntry = int | slice


@dataclass(frozen=True)
class ChainLink:
    """One link of a tamp chain (a single uniform operation)."""

    tensor: str
    index: tuple[IndexEntry, ...]
    op: EditOp
    value: float | tuple[float, ...]
    scope: EditScope = EditScope.WEIGHT
    label: str = ""

    def describe(self) -> str:
        index = ", ".join(
            str(e) if isinstance(e, int) else f"{e.start or ''}:{e.stop or ''}"
            for e in self.index)
        operand = self.value[0] if isinstance(self.value, tuple) else self.value
        return f"{self.tensor}[{index}] {self.op.name} {operand:g}"


@dataclass
class Chain:
    """Ordered chain of links with a name (the chain tray holds several)."""

    name: str
    links: list[ChainLink] = field(default_factory=list)

    def add(self, link: ChainLink) -> None:
        self.links.append(link)

    def remove(self, index: int) -> ChainLink:
        return self.links.pop(index)

    def clear(self) -> None:
        self.links.clear()

    def __len__(self) -> int:
        return len(self.links)

    def describe(self) -> str:
        if not self.links:
            return f"{self.name}: empty"
        return f"{self.name} ({len(self.links)} links): " + " → ".join(
            link.describe() for link in self.links)


def apply_chain(chain: Chain, created_at) -> list[EditRecord]:
    """Materialize a chain into patch-table records (uniform dispatch).

    WEIGHT links → SESSION lifetime; ACTIVATION links → TOKEN lifetime.
    Records keep the chain name in their label so the ledger can attribute
    them.
    """
    records: list[EditRecord] = []
    for link in chain.links:
        lifetime = (Lifetime.SESSION if link.scope == EditScope.WEIGHT
                    else Lifetime.TOKEN)
        records.append(EditRecord(
            tensor=link.tensor,
            index=link.index,
            op=link.op,
            value=link.value,
            scope=link.scope,
            lifetime=lifetime,
            label=f"{chain.name}: {link.describe()}",
            created_at=created_at,
        ))
    return records
