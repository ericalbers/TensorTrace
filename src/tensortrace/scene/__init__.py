"""3D scene package (implementation phases 6, 8).

Modules planned in ARCHITECTURE.md Appendix A.1:
  scene_graph.py   spheres, arcs, layer planes                              (done)
  render.py        PyVista rendering and camera                             (done)
  picking.py       pickable objects -> selection events                     (done)
  diff.py          diff view and branch comparison overlay (Part II section 14)  (phase 8)

The scene consumes :class:`~tensortrace.exec.events.StepEvent` and never
imports the executor.
"""

from .scene_graph import Arc, RowKind, SceneGraph, SphereHit, SphereRow
from .render import FlyControls, SceneRenderer, fly_move
from .picking import SpherePicker
from .hud import Hud

__all__ = [
    "Arc", "RowKind", "SceneGraph", "SphereHit", "SphereRow",
    "SceneRenderer", "SpherePicker", "FlyControls", "fly_move", "Hud",
]
