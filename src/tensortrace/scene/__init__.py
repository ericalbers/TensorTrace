"""The 3-D scene (ARCHITECTURE.md Appendix A.1).

The scene consumes :class:`~tensortrace.exec.events.StepEvent` and never runs
the model. Only ``render`` needs PyVista.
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
