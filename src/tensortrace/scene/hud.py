"""Heads-up display: state, stats, and selection panels (phase 7 groundwork).

The HUD overlays the 3D viewport with text panels that follow a small design
system:

- **Panels** — translucent dark-slate backgrounds, thin muted borders,
  monospace type for aligned columns, one leading/trailing space of padding.
- **Hierarchy** — title in bright white-bold; section headers in a cool
  accent; keys dim gray; values bright; the current operation is tinted by
  its category (attention cyan, FFN amber, norms gray, output green, MoE
  magenta); selection values are tinted by sign (blue negative, red
  positive).
- **Layout** — title + execution state top-left; selection (what you click)
  top-right; controls hint bottom-left; live stats bottom-right. Nothing
  overlaps the scene's center of attention.

Every panel is a stack of one-line :class:`~pyvista.Text` actors with fixed
normalized positions, so updates are cheap ``set_text`` calls — the HUD never
rebuilds actors while stepping.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tensortrace.exec.events import OpType, StepEvent
from tensortrace.scene.scene_graph import SphereHit

if TYPE_CHECKING:
    from tensortrace.gguf import GGUFFile
    from tensortrace.scene.render import SceneRenderer

# ------------------------------------------------------------------ palette

PANEL_BG = (0.05, 0.06, 0.08)
PANEL_BG_ALPHA = 0.78
PANEL_BORDER = (0.28, 0.34, 0.45)
TITLE_FG = (0.96, 0.97, 1.0)
HEADER_FG = (0.55, 0.78, 0.94)
KEY_FG = (0.52, 0.55, 0.61)
VALUE_FG = (0.90, 0.91, 0.94)
DIM_FG = (0.45, 0.48, 0.54)
NEG_FG = (0.45, 0.62, 0.95)
POS_FG = (0.95, 0.45, 0.42)
OK_FG = (0.45, 0.80, 0.55)

# Op-category accents (attention / ffn / norm / output / router).
_OP_COLORS = {
    OpType.EMBED_LOOKUP: (0.65, 0.70, 0.78),
    OpType.ATTN_QKV_PROJ: (0.50, 0.78, 0.95),
    OpType.ATTN_SCORES: (0.50, 0.78, 0.95),
    OpType.ATTN_SOFTMAX: (0.50, 0.78, 0.95),
    OpType.ATTN_VALUE_AGG: (0.50, 0.78, 0.95),
    OpType.ATTN_OUT_PROJ: (0.50, 0.78, 0.95),
    OpType.FFN_GATE: (0.95, 0.78, 0.45),
    OpType.FFN_UP: (0.95, 0.78, 0.45),
    OpType.ACTIVATION: (0.95, 0.78, 0.45),
    OpType.FFN_DOWN: (0.95, 0.78, 0.45),
    OpType.LAYERNORM: (0.62, 0.66, 0.72),
    OpType.RESIDUAL_ADD: (0.62, 0.66, 0.72),
    OpType.LOGITS: (0.45, 0.80, 0.55),
    OpType.ROUTER: (0.85, 0.60, 0.90),
}


@dataclass
class _Row:
    actor: object
    x: float                      # normalized from the left
    y_top: float                  # normalized from the top
    text: str = ""
    color: tuple[float, float, float] = VALUE_FG


def _apply_panel_style(prop) -> None:
    prop.SetFontFamilyToCourier()
    prop.SetBackgroundColor(*PANEL_BG)
    prop.SetBackgroundOpacity(PANEL_BG_ALPHA)
    prop.SetFrame(1)
    prop.SetFrameColor(*PANEL_BORDER)
    prop.SetFrameWidth(1)


def progress_bar(done: int, total: int, width: int = 12) -> str:
    """ASCII progress bar, e.g. ``[####------]``."""
    total = max(1, total)
    filled = round(width * max(0, min(1, done / total)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def fmt_value(value: float) -> str:
    if not np.isfinite(value):
        return f"{value: .3e}"
    return f"{value:+.6f}"


def fmt_tensor_name(name: str, width: int = 34) -> str:
    if len(name) <= width:
        return name.ljust(width)
    keep = width - 1
    return name[: keep // 2] + "…" + name[-(keep - keep // 2):]


def fmt_shape(shape: tuple[int, ...]) -> str:
    if len(shape) == 1:
        return f"({shape[0]},)"  # numpy convention for 1-D shapes
    return "(" + ", ".join(str(d) for d in shape) + ")"


def fmt_quant(qtype, info) -> str:
    if qtype.name in ("F16", "F32", "BF16"):
        return f"{qtype.name} · full precision"
    return f"{qtype.name} · block {info.block_size} · {info.n_blocks} blocks"


def op_color(op: OpType) -> tuple[float, float, float]:
    return _OP_COLORS.get(op, VALUE_FG)


class Hud:
    """Viewport overlay showing execution state, stats, and the selection."""

    def __init__(
        self,
        renderer: "SceneRenderer",
        gguf: "GGUFFile | None" = None,
        *,
        font_size: int = 13,
        margin: float = 0.012,
    ) -> None:
        self.renderer = renderer
        self.plotter = renderer.plotter
        self.graph = renderer.graph
        self.gguf = gguf
        self.font_size = font_size
        self.margin = margin

        self.step_index = 0
        self.last_event: StepEvent | None = None
        self.token_count = 0
        self.selection: SphereHit | None = None
        self._last_refresh = time.monotonic()
        self._fps = 0.0
        self._elapsed = 0.0

        w, h = self.plotter.window_size
        if h < 10:  # window not realized yet (e.g. Qt shell before show())
            w, h = 1600, 1000
        self._line_h = (font_size + 4) / h
        self._char_w = (0.55 * font_size) / w
        self._rows: dict[str, _Row] = {}
        self._build_actors()

    # -------------------------------------------------------------- layout

    def _add_row(self, key: str, x: float, y_top: float, text: str = "",
                 color=VALUE_FG, bold: bool = False, size: int | None = None,
                 panel: bool = True) -> None:
        """Add one HUD text row.

        ``x`` is normalized from the left, ``y_top`` normalized from the top
        of the window. Raw ``vtkTextActor``s are used because pyvista's
        ``add_text`` positions misrender for the upper part of off-screen
        windows; pixel positions are recomputed on every refresh so the HUD
        follows window resizes.
        """
        import vtk

        actor = vtk.vtkTextActor()
        actor.SetInput(text or " ")
        actor.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        actor.SetPosition(0, 0)
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToCourier()
        prop.SetFontSize(size or self.font_size)
        prop.SetColor(*color)
        if bold:
            prop.SetBold(1)
        if panel:
            _apply_panel_style(prop)
        self.plotter.add_actor(actor)
        self._rows[key] = _Row(actor, x, y_top, text, color)

    def _right_x(self, n_chars: int) -> float:
        return max(0.40, 1.0 - self.margin - n_chars * self._char_w)

    def _build_actors(self) -> None:
        fs = self.font_size
        m = self.margin
        x_left = m
        y = m  # measured from the TOP of the window

        # -- title + execution state (top-left) ---------------------------
        model_name, arch = "model", ""
        if self.gguf is not None:
            model_name, arch = self.gguf.name, f" · {self.gguf.architecture}"
        self._add_row("title", x_left, y,
                      f"TENSORTRACE  {model_name}{arch}",
                      color=TITLE_FG, bold=True, size=fs + 2)
        y += self._line_h * 2.2
        self._add_row("state_header", x_left, y, "» FORWARD PASS", color=HEADER_FG, bold=True)
        y += self._line_h
        self._add_row("state_token", x_left, y, "token    - / -")
        y += self._line_h
        self._add_row("state_layer", x_left, y, "layer    -")
        y += self._line_h
        self._add_row("state_op", x_left, y, "op       -")
        y += self._line_h
        self._add_row("state_tensor", x_left, y, "tensor   -")

        # -- selection / inspector (top-right) -----------------------------
        sel_cols = 44
        x_right = self._right_x(sel_cols)
        y = m
        self._add_row("sel_header", x_right, y, "» SELECTION", color=HEADER_FG, bold=True)
        y += self._line_h
        for key in ("sel_hint", "sel_kind", "sel_quant", "sel_shape",
                    "sel_index", "sel_value", "sel_arc", "sel_pad"):
            self._add_row(key, x_right, y, " " * (sel_cols - 2))
            y += self._line_h

        # -- controls hint (bottom-left) -----------------------------------
        y = 1.0 - m - self._line_h * 1.4
        self._add_row("controls", x_left, y,
                      "W A S D move · E up / Q down · Shift fast · - / + speed · "
                      "left-drag look · click a sphere to inspect",
                      color=DIM_FG, panel=True)

        # -- stats (bottom-right) ------------------------------------------
        stats_cols = 34
        x_right = self._right_x(stats_cols)
        y = 1.0 - m - self._line_h * (1.4 + 7)
        self._add_row("stats_header", x_right, y, "» STATUS", color=HEADER_FG, bold=True)
        y += self._line_h
        for key in ("stats_step", "stats_token", "stats_scene",
                    "stats_kv", "stats_edits", "stats_fps", "stats_pad"):
            self._add_row(key, x_right, y, " " * (stats_cols - 2))
            y += self._line_h

        self.refresh()

    # ------------------------------------------------------------ input

    def on_event(self, ev: StepEvent) -> None:
        self.step_index += 1
        self.last_event = ev
        self.token_count = max(self.token_count, ev.point.token_pos + 1)

    def reset(self) -> None:
        """Start counting a new run."""
        self.step_index = 0
        self.last_event = None
        self.token_count = 0
        self.selection = None

    def set_picked(self, hit: SphereHit | None) -> None:
        self.selection = hit

    def clear_selection(self) -> None:
        self.selection = None

    # ------------------------------------------------------------ output

    def refresh(self) -> None:
        now = time.monotonic()
        dt = max(1e-6, now - self._last_refresh)
        self._last_refresh = now
        self._elapsed += dt
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt)

        w, h = self.plotter.window_size
        if h >= 10:
            for row in self._rows.values():
                row.actor.SetPosition(row.x * w, row.y_top * h)

        self._refresh_state()
        self._refresh_selection()
        self._refresh_stats()

    def _set(self, key: str, text: str, color=VALUE_FG) -> None:
        row = self._rows[key]
        if row.text != text:
            row.actor.SetInput(text)
            row.text = text
        if row.color != color:
            row.actor.GetTextProperty().SetColor(*color)
            row.color = color

    def _refresh_state(self) -> None:
        ev = self.last_event
        model = self.graph.model
        if ev is None:
            self._set("state_token", "token    waiting for first step", KEY_FG)
            self._set("state_layer", "layer    -", KEY_FG)
            self._set("state_op", "op       -", KEY_FG)
            self._set("state_tensor", "tensor   -", KEY_FG)
            return

        tok = f"token    {ev.point.token_pos}/{self.token_count - 1}"
        self._set("state_token", tok)
        n_layers = model.n_layers if model is not None else 0
        layer = ev.point.layer
        bar = progress_bar(layer + 1, n_layers + 1) if n_layers else ""
        self._set("state_layer", f"layer    {layer:>3}/{n_layers} {bar}".rstrip())
        self._set("state_op", f"op       {ev.point.op.name:<16}", op_color(ev.point.op))
        self._set("state_tensor", "tensor   " + fmt_tensor_name(ev.tensor, 36))

    def _refresh_selection(self) -> None:
        hit = self.selection
        if hit is None:
            self._set("sel_hint", " click a sphere to inspect it", KEY_FG)
            for key in ("sel_kind", "sel_quant", "sel_shape", "sel_index",
                        "sel_value", "sel_arc", "sel_pad"):
                self._set(key, " " * 42, KEY_FG)
            return

        kind = {"RESIDUAL": "residual channel", "FFN": "ffn activation",
                "HEAD": "attention head", "TOKEN": "token"}[hit.kind.name]
        self._set("sel_hint", f" {kind} · layer {hit.layer}", HEADER_FG)
        self._set("sel_kind", " tensor   " + fmt_tensor_name(hit.tensor, 34))

        quant = " -"
        shape = "-"
        if self.gguf is not None and hit.tensor in self.gguf.tensor_infos:
            info = self.gguf.tensor_infos[hit.tensor]
            quant = fmt_quant(info.qtype, info)
            shape = fmt_shape(info.shape)
        self._set("sel_quant", " quant    " + quant.ljust(38)[:38])
        self._set("sel_shape", " shape    " + shape)
        self._set("sel_index", " index    " + str(hit.index).ljust(34))
        color = POS_FG if hit.value >= 0 else NEG_FG
        self._set("sel_value", " value    " + fmt_value(hit.value), color)
        self._set("sel_arc", " ", KEY_FG)
        self._set("sel_pad", " ", KEY_FG)

    def _refresh_stats(self) -> None:
        self._set("stats_step", f" step     {self.step_index:>7d}")
        self._set("stats_token", f" tokens   {self.token_count:>7d}")
        arcs = len(self.graph.arcs)
        spheres = sum(len(r.centers) for r in self.graph.rows.values())
        self._set("stats_scene", f" spheres  {spheres:>7d} · arcs {arcs}")
        self._set("stats_kv", f" active   tok {self.graph.active_token}")
        edits = getattr(self.graph, "edit_count", 0)
        edits_color = POS_FG if edits else KEY_FG
        self._set("stats_edits", f" edits    {edits:>7d}", edits_color)
        fps_color = OK_FG if self._fps > 20 else (POS_FG if self._fps > 8 else DIM_FG)
        self._set("stats_fps", f" fps      {self._fps:6.1f}", fps_color)
        self._set("stats_pad", " ", KEY_FG)
