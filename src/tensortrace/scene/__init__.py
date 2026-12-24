"""3D scene package (implementation phases 6, 8, 9).

Modules planned in ARCHITECTURE.md Appendix A.1:
  scene_graph.py   spheres, arcs, layer planes                              (done)
  render.py        PyVista rendering and camera                             (done)
  picking.py       pickable objects -> selection events                     (done)
  diff.py          diff view and branch comparison overlay (Part II §13)    (done)
  hud.py           viewport HUD panels                                      (done)

The scene consumes :class:`~tensortrace.exec.events.StepEvent` and never
imports the executor.
"""

from .diff import BranchDiff, TokenDiff, compute_diff
from .hud import Hud
from .picking import MouseControls, SpherePicker
from .render import VIEWS, FlyControls, SceneRenderer, fly_move
from .scene_graph import Arc, RowKind, SceneGraph, SphereHit, SphereRow, head_color

__all__ = [
    "Arc", "head_color", "RowKind", "SceneGraph", "SphereHit", "SphereRow",
    "VIEWS", "SceneRenderer", "SpherePicker", "MouseControls", "FlyControls", "fly_move", "Hud",
    "BranchDiff", "TokenDiff", "compute_diff",
]
