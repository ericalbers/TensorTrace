"""Scene graph construction: spheres, arcs, layer planes (phase 6).

The scene graph is **pure NumPy** — it owns the geometry math (sphere
centers, radii, RGBA colors, arc polylines, pick mapping) and knows nothing
about VTK. The renderer in :mod:`tensortrace.scene.render` maps this state
onto PyVista actors with in-place mesh updates, so stepping the model never
rebuilds geometry (only the arc actor is rebuilt, and only on attention
steps).

Scene layout (spec README section 2.3):

- One horizontal plane per layer, stacked along z.
- The **residual row** (subsampled hidden channels) sits at y = 0; its sphere
  color encodes the activation value (diverging colormap) and its radius the
  magnitude.
- The **head row** (one sphere per attention head, y > 0) encodes how much
  each head "reaches back" to earlier tokens (1 - self-attention weight).
- The **FFN row** (subsampled intermediate channels, y < 0) encodes the
  post-activation values.
- A **token strip** below the stack (one sphere per processed token).
- **Attention arcs** drawn in the current layer plane from each attended
  earlier token to the query token; width/opacity encode the weight, color
  encodes the head, and arcs fade with age.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from tensortrace.exec.events import OpType, StepEvent
from tensortrace.exec.model import ModelDesc

from tensortrace.edits import EditOp, EditRecord

Float32Array = NDArray[np.float32]
Colormap = Callable[[NDArray[np.float32]], NDArray[np.float32]]


def unit_sphere_points(theta_res: int = 8, phi_res: int = 8) -> Float32Array:
    """Points of a unit sphere centered at the origin (radius 1)."""
    theta = np.linspace(0.0, 2.0 * np.pi, theta_res, endpoint=False)
    phi = np.linspace(0.0, np.pi, phi_res)
    tt, pp = np.meshgrid(theta, phi)
    x = (np.sin(pp) * np.cos(tt)).reshape(-1)
    y = (np.sin(pp) * np.sin(tt)).reshape(-1)
    z = np.cos(pp).reshape(-1)
    return np.stack([x, y, z], axis=1).astype(np.float32)


class RowKind(Enum):
    RESIDUAL = auto()
    HEAD = auto()
    FFN = auto()
    TOKEN = auto()


@dataclass
class Arc:
    """One attention trail segment (key token -> query token, one head)."""

    layer: int
    key_token: int
    query_token: int
    weight: float
    head: int
    age: int = 0


@dataclass
class SphereRow:
    """Geometry state for one row of spheres (updates happen in place)."""

    kind: RowKind
    layer: int
    tensor: str
    centers: Float32Array           # (n, 3)
    source_indices: NDArray[np.int64]  # (n,) flat indices into the source tensor
    values: Float32Array = None     # (n,) current scalar values  (set in __post_init__)
    radii: Float32Array = None      # (n,)
    colors: NDArray[np.uint8] = None  # (n, 4) RGBA
    vmax: float = 1.0               # running |value| scale for color/radius

    def __post_init__(self) -> None:
        n = len(self.centers)
        self.values = np.zeros(n, dtype=np.float32)
        self.radii = np.full(n, 0.03, dtype=np.float32)
        self.colors = np.zeros((n, 4), dtype=np.uint8)
        self.colors[:, 3] = 255


@dataclass
class SphereHit:
    """What a picked sphere points at (routes to the inspector in phase 7)."""

    kind: RowKind
    layer: int
    tensor: str
    index: tuple[int, ...]          # index into the source tensor
    value: float
    point_id: int


def _subsample_indices(n: int, cap: int) -> NDArray[np.int64]:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, cap, dtype=np.int64))


def _default_cmap() -> Colormap:
    try:
        from matplotlib import colormaps
        return colormaps["RdBu_r"]
    except Exception:
        # Minimal blue->white->red fallback (returns RGBA in 0..1).
        def fallback(x: NDArray[np.float32]) -> NDArray[np.float32]:
            r = np.clip(x * 2.0 - 1.0, 0.0, 1.0)
            b = np.clip(1.0 - x * 2.0, 0.0, 1.0)
            g = np.clip(1.0 - np.abs(x - 0.5) * 2.0, 0.0, 1.0)
            return np.stack([r, g, b, np.ones_like(x)], axis=-1)
        return fallback


# Edit-op badge colors (Part II section 12 visual feedback): scale blue,
# zero red, clamp amber, set green, mask purple, freeze cyan, add orange.
EDIT_OP_COLORS: dict[EditOp, tuple[int, int, int]] = {
    EditOp.SET: (46, 160, 67),
    EditOp.ZERO: (240, 81, 74),
    EditOp.SCALE: (58, 139, 220),
    EditOp.ADD: (212, 117, 44),
    EditOp.CLAMP: (212, 167, 44),
    EditOp.MASK: (130, 80, 223),
    EditOp.FREEZE: (57, 197, 207),
}


class SceneGraph:
    """NumPy-side state of the 3D scene; consumes StepEvents."""

    def __init__(
        self,
        model: ModelDesc,
        *,
        max_per_row: int = 512,
        max_tokens: int = 512,
        layer_gap: float = 2.0,
        row_gap: float = 1.4,
        sphere_spacing: float = 0.09,
        token_spacing: float = 0.18,
        arc_threshold: float = 0.03,
        arc_fade: float = 0.85,
        cmap: Colormap | None = None,
    ) -> None:
        self.model = model
        self.max_per_row = max_per_row
        self.max_tokens = max_tokens
        self.layer_gap = layer_gap
        self.row_gap = row_gap
        self.sphere_spacing = sphere_spacing
        self.token_spacing = token_spacing
        self.arc_threshold = arc_threshold
        self.arc_fade = arc_fade
        self.cmap: Colormap = cmap if cmap is not None else _default_cmap()

        self.unit_sphere = unit_sphere_points()
        self.template_size = len(self.unit_sphere)

        self.rows: dict[tuple[RowKind, int], SphereRow] = {}
        self.arcs: list[Arc] = []
        self.arcs_dirty = True

        self.token_ids: list[int] = []
        self.active_token = -1
        self.column_x = 0.0
        self.column_dirty = True

        self.edit_flags: dict[tuple[RowKind, int], NDArray[np.int8]] = {}
        self.edit_originals: dict[tuple[RowKind, int], Float32Array] = {}
        self.tinted_layers: set[int] = set()
        self.edit_count = 0
        self.diff_values: dict[int, Float32Array] = {}
        self.diff_mode = False

        self._build_rows()

    # ------------------------------------------------------------ geometry

    def _centers_along_x(self, n: int, y: float, z: float) -> Float32Array:
        xs = (np.arange(n, dtype=np.float32) - (n - 1) / 2) * self.sphere_spacing
        return np.stack([xs, np.full(n, y, dtype=np.float32),
                         np.full(n, z, dtype=np.float32)], axis=1)

    def _build_rows(self) -> None:
        n_tok = min(self.max_tokens, max(1, self.model.context_length))
        token_row = SphereRow(
            RowKind.TOKEN, -1, "token_stream",
            self._centers_along_x(n_tok, 0.0, -self.layer_gap),
            np.arange(n_tok, dtype=np.int64))
        token_row.radii[:] = 0.06
        token_row.colors[:] = np.array([60, 60, 60, 255], dtype=np.uint8)
        self.rows[(RowKind.TOKEN, -1)] = token_row

        for layer in self.model.layers:
            z = layer.index * self.layer_gap

            residual_indices = _subsample_indices(self.model.hidden_dim, self.max_per_row)
            residual = SphereRow(
                RowKind.RESIDUAL, layer.index, layer.attn_o or layer.attn_norm,
                self._centers_along_x(len(residual_indices), 0.0, z),
                residual_indices)
            self.rows[(RowKind.RESIDUAL, layer.index)] = residual

            head = SphereRow(
                RowKind.HEAD, layer.index, layer.attn_q,
                self._centers_along_x(self.model.n_heads, self.row_gap, z),
                np.arange(self.model.n_heads, dtype=np.int64))
            head.radii[:] = 0.14
            self.rows[(RowKind.HEAD, layer.index)] = head

            ffn_indices = _subsample_indices(self.model.intermediate_dim, self.max_per_row)
            ffn = SphereRow(
                RowKind.FFN, layer.index,
                layer.ffn_gate or layer.ffn_up or layer.attn_norm,
                self._centers_along_x(len(ffn_indices), -self.row_gap, z),
                ffn_indices)
            self.rows[(RowKind.FFN, layer.index)] = ffn

    # -------------------------------------------------------- value updates

    def _set_row_values(self, row: SphereRow, values: Float32Array) -> None:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        out = self._sample(row, values)
        row.values = out
        row.vmax = max(row.vmax, float(np.max(np.abs(out))) + 1e-6)
        self._recolor(row)

    @staticmethod
    def _sample(row: SphereRow, values: Float32Array) -> Float32Array:
        """The value of each sphere's own source channel (rows are subsampled)."""
        out = np.zeros(len(row.centers), dtype=np.float32)
        present = row.source_indices < len(values)
        out[present] = values[row.source_indices[present]]
        return out

    def reset(self) -> None:
        """Forget the previous run's activity; geometry and edit badges stay."""
        for (kind, _), row in self.rows.items():
            row.values = np.zeros(len(row.centers), dtype=np.float32)
            row.vmax = 1.0
            if kind == RowKind.TOKEN:
                row.radii[:] = 0.06
                row.colors[:] = np.array([60, 60, 60, 255], dtype=np.uint8)
            else:
                self._recolor(row)
        self.arcs.clear()
        self.arcs_dirty = True
        self.token_ids.clear()
        self.active_token = -1
        self.column_x = 0.0
        self.column_dirty = True
        self.clear_diff()

    def _recolor(self, row: SphereRow) -> None:
        norm = np.clip(row.values / max(row.vmax, 1e-6), -1.0, 1.0) * 0.5 + 0.5
        rgba = self.cmap(norm.astype(np.float32))
        row.colors = (np.asarray(rgba, dtype=np.float64)[:, :4] * 255).astype(np.uint8)
        row.colors[:, 3] = 255
        mag = np.abs(row.values) / max(row.vmax, 1e-6)
        row.radii = (0.05 + 0.20 * mag).astype(np.float32)

    # ------------------------------------------------------------- edits

    def set_edits(self, records: list[EditRecord],
                  shapes: dict[str, tuple[int, ...]] | None = None) -> None:
        """Map active edit records onto the sphere rows.

        Edited spheres get an op-color badge, their original magnitude is
        kept for the ghost glyph, and the layers they touch are tinted
        (Part II section 12 visual feedback). ``shapes`` maps tensor names
        to shapes (from the GGUF index) so flat sphere indices can be
        unraveled into record coordinates.
        """
        for flags in self.edit_flags.values():
            flags[:] = 0
        for originals in self.edit_originals.values():
            originals[:] = 0.0
        self.tinted_layers.clear()
        self.edit_count = len(records)
        shapes = shapes or {}

        for record in records:
            self._tint_layer(record)
            for (kind, layer), row in self.rows.items():
                if row.tensor != record.tensor:
                    continue
                shape = shapes.get(row.tensor)
                if shape is None or len(shape) != len(record.index):
                    continue  # cannot map coordinates without the shape
                covered = self._covered_flat(record, row.source_indices, shape)
                if not covered.any():
                    continue
                key = (kind, layer)
                if key not in self.edit_flags:
                    self.edit_flags[key] = np.zeros(len(row.centers), dtype=np.int8)
                    self.edit_originals[key] = np.zeros(len(row.centers), dtype=np.float32)
                self.edit_flags[key][covered] = record.op.value
                if record.original_value is not None:
                    self.edit_originals[key][covered] = np.float32(record.original_value)

    def _covered_flat(self, record: EditRecord, source: NDArray[np.int64],
                      shape: tuple[int, ...]) -> NDArray[np.bool_]:
        """Flat source indices covered by a record's (full-rank) index."""
        if all(isinstance(entry, int) for entry in record.index):
            flat = int(np.ravel_multi_index(
                tuple(int(e) for e in record.index), shape))
            return source == flat
        coords = np.unravel_index(source, shape)
        covered = np.ones(len(source), dtype=bool)
        for dim, entry in enumerate(record.index):
            if isinstance(entry, int):
                covered &= coords[dim] == entry
            else:
                lo = entry.start if entry.start is not None else 0
                hi = entry.stop if entry.stop is not None else shape[dim]
                covered &= (coords[dim] >= lo) & (coords[dim] < hi)
        return covered

    def _tint_layer(self, record: EditRecord) -> None:
        import re
        match = re.search(r"blk\.(\d+)\.", record.tensor)
        if match:
            self.tinted_layers.add(int(match.group(1)))
        elif record.created_at.layer >= 0:
            self.tinted_layers.add(record.created_at.layer)

    def ghost_radii(self, row: SphereRow) -> Float32Array:
        """Radii of the original-value ghosts (0 for unedited spheres)."""
        originals = self.edit_originals.get((row.kind, row.layer))
        if originals is None:
            return np.zeros(len(row.centers), dtype=np.float32)
        edited = np.abs(originals) > 0
        out = np.zeros(len(row.centers), dtype=np.float32)
        if edited.any():
            mag = np.abs(originals) / max(row.vmax, 1e-6)
            out[edited] = (0.05 + 0.20 * mag[edited]).astype(np.float32)
        return out

    def on_event(self, ev: StepEvent) -> None:
        """Fold one StepEvent into the scene (the UI pulls at its own pace)."""
        layer = ev.point.layer
        op = ev.point.op
        if op == OpType.EMBED_LOOKUP and ev.values is not None:
            self.active_token = ev.point.token_pos
            self._ensure_token(self.active_token)
            self.column_x = self._token_x(self.active_token)
            self.column_dirty = True
        elif op == OpType.RESIDUAL_ADD and ev.values is not None:
            row = self.rows.get((RowKind.RESIDUAL, layer))
            if row is not None:
                self._set_row_values(row, ev.values)
        elif op in (OpType.FFN_GATE, OpType.FFN_UP, OpType.ACTIVATION) and ev.values is not None:
            row = self.rows.get((RowKind.FFN, layer))
            # Step Into yields partial row chunks; only full vectors fit the row
            if row is not None and ev.values.size > row.source_indices[-1]:
                self._set_row_values(row, ev.values)
        elif op == OpType.ATTN_SOFTMAX and ev.attention_weights is not None:
            w = ev.attention_weights                    # (n_heads, n_pos)
            n_pos = w.shape[1]
            if n_pos > 1:
                reach = 1.0 - w[:, -1]                  # how much it reaches back
            else:
                reach = w[:, 0]
            row = self.rows.get((RowKind.HEAD, layer))
            if row is not None:
                self._set_row_values(row, reach)
            self._add_arcs(layer, ev.point.token_pos, w)
        elif op == OpType.LOGITS:
            self._age_arcs()

    def _add_arcs(self, layer: int, query_token: int, weights: Float32Array) -> None:
        weights = np.asarray(weights, dtype=np.float32)
        n_heads, n_pos = weights.shape
        if n_pos < 2:
            return
        for key_token in range(n_pos - 1):
            for head in range(n_heads):
                w = float(weights[head, key_token])
                if w >= self.arc_threshold:
                    self.arcs.append(Arc(layer, key_token, query_token, w, head))
        self.arcs_dirty = True

    def _age_arcs(self) -> None:
        for arc in self.arcs:
            arc.age += 1
        self.arcs = [a for a in self.arcs if a.age < 40]
        self.arcs_dirty = True

    # ------------------------------------------------------------- tokens

    def _ensure_token(self, token_pos: int) -> None:
        while len(self.token_ids) <= token_pos:
            self.token_ids.append(0)
        row = self.rows[(RowKind.TOKEN, -1)]
        if token_pos < len(row.centers):
            row.values[token_pos] = 1.0
            row.radii[token_pos] = 0.16
            row.colors[token_pos] = np.array([255, 255, 255, 255], dtype=np.uint8)

    def _token_x(self, token_pos: int) -> float:
        n = len(self.rows[(RowKind.TOKEN, -1)].centers)
        return (token_pos - (n - 1) / 2) * self.token_spacing

    def mark_token(self, token_pos: int, token_id: int) -> None:
        if token_pos < len(self.token_ids):
            self.token_ids[token_pos] = token_id

    # ------------------------------------------------------------- output

    def glyph_points(self, row: SphereRow) -> Float32Array:
        """Full glyph mesh points for a row: centers + radii * unit sphere."""
        return (row.centers[:, None, :]
                + row.radii[:, None, None] * self.unit_sphere[None, :, :]).reshape(-1, 3)

    def set_diff(self, residual_diffs: dict[int, Float32Array]) -> None:
        """Diff heat overlay: residual rows colored by per-channel |Δ|."""
        self.diff_values = {layer: np.asarray(d, dtype=np.float32).reshape(-1)
                            for layer, d in residual_diffs.items() if d.any()}
        self.diff_mode = bool(self.diff_values)

    def clear_diff(self) -> None:
        self.diff_values.clear()
        self.diff_mode = False

    def glyph_colors(self, row: SphereRow) -> NDArray[np.uint8]:
        out = np.repeat(row.colors, self.template_size, axis=0)
        if self.diff_mode and row.kind == RowKind.RESIDUAL:
            diff = self.diff_values.get(row.layer)
            if diff is not None:
                heat = self._sample(row, diff)
                peak = max(float(heat.max()), 1e-12)
                t = (heat / peak) ** 0.5
                heat_rgb = np.column_stack([
                    (20 + 235 * t), (30 + 110 * t), (20 + 20 * t),
                ]).astype(np.uint8)
                out[:, :3] = np.repeat(heat_rgb, self.template_size, axis=0)
        flags = self.edit_flags.get((row.kind, row.layer))
        if flags is not None and flags.any():
            for op in EditOp:
                color = EDIT_OP_COLORS[op]
                mask = np.repeat(flags == op.value, self.template_size)
                out[mask, :3] = color
                out[mask, 3] = 255
        return out

    def arc_polylines(self) -> list[tuple[Float32Array, float, tuple[int, int, int]]]:
        """Arc geometry: (points (P,3), alpha, rgb color) per arc segment."""
        out: list[tuple[Float32Array, float, tuple[int, int, int]]] = []
        n_heads = max(1, self.model.n_heads)
        for arc in self.arcs:
            alpha = float(arc.weight) * (self.arc_fade ** arc.age)
            if alpha < 0.02:
                continue
            color = _hsv_to_rgb(arc.head / n_heads, 0.75, 1.0)
            x0 = self._token_x(arc.key_token)
            x1 = self._token_x(arc.query_token)
            z = arc.layer * self.layer_gap
            t = np.linspace(0.0, 1.0, 25)
            sag = 0.35 * abs(x1 - x0) * np.sin(np.pi * t)
            pts = np.stack([x0 + (x1 - x0) * t, sag, np.full_like(t, z)], axis=1)
            out.append((pts.astype(np.float32), alpha, color))
        return out

    def column_points(self) -> Float32Array:
        """Translucent residual-stream column for the active token."""
        z0 = -self.layer_gap
        z1 = self.model.n_layers * self.layer_gap
        return np.array([[self.column_x, 0.0, z0], [self.column_x, 0.0, z1]],
                        dtype=np.float32)

    # ------------------------------------------------------------- picking

    def lookup(self, kind: RowKind, layer: int, point_id: int) -> SphereHit | None:
        row = self.rows.get((kind, layer))
        if row is None or not (0 <= point_id < len(row.centers)):
            return None
        src = row.source_indices[point_id]
        if kind == RowKind.TOKEN:
            tensor, index = "token_stream", (int(point_id),)
        else:
            tensor, index = row.tensor, (int(src),)
        return SphereHit(kind, layer, tensor, index, float(row.values[point_id]), point_id)

    def __repr__(self) -> str:
        return (f"SceneGraph(layers={self.model.n_layers}, rows={len(self.rows)}, "
                f"arcs={len(self.arcs)}, tokens={len(self.token_ids)})")


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return int(r * 255), int(g * 255), int(b * 255)
