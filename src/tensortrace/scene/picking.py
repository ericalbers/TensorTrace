"""Point picking: sphere -> SphereHit (phase 6).

PyVista's native point picking reports a point id and actor; the renderer
keeps the actor -> (RowKind, layer) mapping and the scene graph resolves the
point id to a :class:`SphereHit` — the (tensor, index, value) triple the
inspector will display in phase 7. Picking is UI-side; the lookup itself is
pure and testable headless.
"""

from __future__ import annotations

from typing import Callable

from .scene_graph import SphereHit


class SpherePicker:
    """Wires PyVista point picking to scene-graph lookups."""

    def __init__(self, renderer, on_pick: Callable[[SphereHit], None] | None = None) -> None:
        self.renderer = renderer
        self.graph = renderer.graph
        if on_pick is None and getattr(renderer, "hud", None) is not None:
            hud = renderer.hud
            on_pick = lambda hit: hud.set_picked(hit)
        self.on_pick = on_pick
        self.last_hit: SphereHit | None = None

    def enable(self) -> None:
        self.renderer.plotter.enable_point_picking(
            callback=self._handle, show_message=False, left_clicking=True)

    def _handle(self, picker, event_id) -> None:
        actor = getattr(picker, "actor", None)
        point_id = getattr(picker, "point_id", -1)
        if actor is None:
            return
        key = self.renderer._actor_rows.get(id(actor))
        if key is None:
            return
        kind, layer = key
        hit = self.graph.lookup(kind, layer, point_id)
        if hit is None:
            return
        self.last_hit = hit
        if self.on_pick is not None:
            self.on_pick(hit)
