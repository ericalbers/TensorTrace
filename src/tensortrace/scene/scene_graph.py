"""Scene graph construction: spheres, arcs, layer planes (phase 6).

The scene graph is **pure NumPy** — it owns the geometry math (sphere
centers, radii, RGBA colors, arc polylines, pick mapping) and knows nothing
about VTK. The renderer in :mod:`tensortrace.scene.render` maps this state
onto PyVista actors with in-place mesh updates, so stepping the model never
rebuilds geometry (only the arc actor is rebuilt, and only on attention
steps).

Scene layout (spec README section 2.3):

- One horizontal plane per layer, stacked along z. Long rows wrap into lanes
  of ``lane_size`` spheres, so a plane is compact enough to read.
- A sphere of a subsampled row stands for a group of neighbouring channels and
  shows the strongest of them, so outliers are never skipped.
- The **residual row** (subsampled hidden channels) sits at y = 0; its sphere
  color encodes the activation value (diverging colormap) and its radius the
  magnitude.
- The **head row** (one sphere per attention head, y > 0) encodes how much
  each head "reaches back" to earlier tokens (1 - self-attention weight).
- The **FFN row** (subsampled intermediate channels, y < 0) encodes the
  post-activation values.
- A **token strip** below the stack (one sphere per processed token).
- **Attention arcs** drawn behind the head row of each layer, from each
  attended earlier token to the query token; opacity encodes the weight, color
  encodes the head, and arcs fade with age.
- **Flow lines** (when events carry them, see :mod:`tensortrace.exec.flow`)
  join the spheres whose weight x input products contributed most.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable

import numpy as np
from numpy.typing import NDArray

from tensortrace.exec.events import ATTENDED, OpType, StepEvent
from tensortrace.exec.ops import attention_shares
from tensortrace.exec.flow import FlowEdges
from tensortrace.exec.model import ModelDesc
from tensortrace.exec.trace import ATTENDS, READS, ObjectTrace

from tensortrace.edits import EditOp, EditRecord, EditScope

if TYPE_CHECKING:
    from tensortrace.analysis import LayerDiff

_IDLE_COLOR = np.array([46, 50, 60, 255], dtype=np.uint8)
_POSITIVE = (255, 150, 60)
_NEGATIVE = (80, 160, 255)
_CARRY = (170, 175, 190)
_ATTEND = (200, 140, 255)
_MAX_DRAWN_ARCS = 400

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

    @property
    def key(self) -> tuple[int, int, int, int]:
        """What identifies it: layer, head, reading token, token read."""
        return self.layer, self.head, self.query_token, self.key_token

    @property
    def name(self) -> str:
        return (f"layer {self.layer} head {self.head}: token {self.query_token + 1} "
                f"reads token {self.key_token + 1}")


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
    vmax: float = 1.0               # |value| scale for color/radius
    n_source: int = 0               # channels the row stands for
    full: Float32Array | None = None   # latest complete source vector
    pins: dict[int, int] = field(default_factory=dict)  # sphere -> forced channel
    held: dict[int, int] = field(default_factory=dict)  # the same, until deselected

    def __post_init__(self) -> None:
        n = len(self.centers)
        self.values = np.zeros(n, dtype=np.float32)
        self.radii = np.full(n, 0.03, dtype=np.float32)
        self.colors = np.zeros((n, 4), dtype=np.uint8)
        self.colors[:] = _IDLE_COLOR
        self.n_source = self.n_source or n


@dataclass
class Highlight:
    """Something worth looking at in the current token's pass."""

    title: str
    layer: int
    points: Float32Array            # (n, 3) positions to bring into view
    anchor: Float32Array            # (3,) where to put the label


@dataclass
class SphereHit:
    """What a picked sphere points at (routes to the inspector in phase 7)."""

    kind: RowKind
    layer: int
    tensor: str
    index: tuple[int, ...]          # index into the source tensor
    value: float
    point_id: int

    @property
    def name(self) -> str:
        """What to call it, e.g. "layer 3 neuron 1724"."""
        number = self.index[0]
        if self.kind == RowKind.TOKEN:
            return f"token {number + 1}"
        noun = {RowKind.RESIDUAL: "channel", RowKind.HEAD: "head",
                RowKind.FFN: "neuron"}[self.kind]
        return f"layer {self.layer} {noun} {number}"


def _subsample_indices(n: int, cap: int) -> NDArray[np.int64]:
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, cap, dtype=np.int64))


def _default_cmap() -> Colormap:
    """Diverging colors for a black background: dark at zero, blue negative,
    red to yellow positive. Input 0..1 with 0.5 meaning zero; RGBA out."""
    stops = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    colors = np.array([[0.65, 0.92, 1.0], [0.16, 0.45, 0.95], [0.15, 0.16, 0.20],
                       [0.92, 0.26, 0.14], [1.0, 0.88, 0.45]])

    def cmap(x: NDArray[np.float32]) -> NDArray[np.float32]:
        rgb = [np.interp(x, stops, colors[:, c]) for c in range(3)]
        return np.stack([*rgb, np.ones_like(x)], axis=-1)

    return cmap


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

# A lit-up word: what writes its vector (neurons, heads) and where it lies (channels).
WORD_COLORS = {RowKind.FFN: (255, 170, 50), RowKind.HEAD: (200, 140, 255),
               RowKind.RESIDUAL: (70, 150, 255)}
#: How bright the spheres that play no part in the word are (1: fully).
WORD_QUIET = 0.3

_FLOW_ROWS = {"residual": RowKind.RESIDUAL, "head": RowKind.HEAD, "ffn": RowKind.FFN}


def _linear_heads(roles, start: int, stop: int) -> tuple[int, int]:
    """The heads that use these blocks of rows of a matrix with all queries,
    then all keys, then all values."""
    shared = roles.kv_heads
    if start >= 2 * shared:
        return start - 2 * shared, stop - 2 * shared
    if stop <= shared or shared <= start < stop <= 2 * shared:
        if shared == roles.heads:
            return start % shared, (stop - 1) % shared + 1
    return 0, roles.heads


class SceneGraph:
    """NumPy-side state of the 3D scene; consumes StepEvents."""

    def __init__(
        self,
        model: ModelDesc,
        *,
        max_per_row: int = 512,
        max_tokens: int = 512,
        layer_gap: float = 1.6,
        row_gap: float = 1.8,
        sphere_spacing: float = 0.16,
        token_spacing: float = 0.8,
        lane_size: int = 128,
        lane_gap: float = 0.32,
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
        self.lane_size = lane_size
        self.lane_gap = lane_gap
        widest = min(max(model.hidden_dim, model.intermediate_dim), max_per_row, lane_size)
        self.plane_width = max(3.0, widest * sphere_spacing)
        self.token_y = 2.0 * row_gap   # tokens and their arcs sit behind the heads
        self.arc_threshold = arc_threshold
        self.arc_fade = arc_fade
        self.cmap: Colormap = cmap if cmap is not None else _default_cmap()

        self.unit_sphere = unit_sphere_points()
        self.template_size = len(self.unit_sphere)

        self.rows: dict[tuple[RowKind, int], SphereRow] = {}
        self.arcs: list[Arc] = []
        self.arcs_dirty = True
        self.show_arcs = True
        self.arc_head: int | None = None      # show only this head's arcs
        self.selected_arc: tuple[int, int, int, int] | None = None   # an Arc.key

        self.token_ids: list[int] = []
        self.active_token = -1
        self.column_x = 0.0
        self.column_dirty = True

        self.flows: dict[tuple[int, str], FlowEdges] = {}
        self.flows_dirty = True
        self.active_layer = -1
        # A token's lines and findings stay up until the next one computes.
        self._pass_token = -1           # the token they describe
        self._pass_over = False
        self._stream: Float32Array | None = None
        self._changes: list[tuple[float, int, str]] = []       # relative change, layer, part
        self._attention: list[tuple[float, int, int, int]] = []  # weight, layer, head, key
        self._spikes: list[tuple[float, int, int, float]] = []   # ratio, layer, neuron, value

        self._edit_records: list[EditRecord] = []
        self.selected: tuple[RowKind, int, int] | None = None   # kind, layer, index
        self.focus: ObjectTrace | None = None
        self.focus_lit: dict[tuple[RowKind, int], set[int]] = {}  # spheres not dimmed
        self.focus_dirty = False
        self.edit_flags: dict[tuple[RowKind, int], NDArray[np.int8]] = {}
        self.edit_originals: dict[tuple[RowKind, int], Float32Array] = {}
        self.tinted_layers: set[int] = set()
        self.edit_count = 0
        self.diff_values: dict[tuple[RowKind, int], Float32Array] = {}
        self.diff_scales: dict[tuple[RowKind, int], float] = {}
        self.diff_mode = False
        self.word_shown = False         # the difference is a word's vector
        self.chain: list[tuple[RowKind, int, int]] = []   # kind, layer, index
        self.chain_dirty = False

        self._build_rows()

    # ------------------------------------------------------------ geometry

    def _centers_along_x(self, n: int, y: float, z: float) -> Float32Array:
        cols = max(1, min(n, self.lane_size))
        i = np.arange(n)
        xs = (i % cols - (cols - 1) / 2) * self.sphere_spacing
        ys = y + (((n - 1) // cols) / 2 - i // cols) * self.lane_gap
        return np.stack([xs, ys, np.full(n, z)], axis=1).astype(np.float32)

    def _head_centers(self, n: int, z: float) -> Float32Array:
        spacing = min(0.7, self.plane_width / max(1, n))
        xs = (np.arange(n) - (n - 1) / 2) * spacing
        return np.stack([xs, np.full(n, self.row_gap), np.full(n, z)],
                        axis=1).astype(np.float32)

    def _build_rows(self) -> None:
        n_tok = min(self.max_tokens, max(1, self.model.context_length))
        token_row = SphereRow(
            RowKind.TOKEN, -1, "token_stream",
            np.array([[self._token_x(t), self._token_y(t), -self.layer_gap]
                      for t in range(n_tok)], dtype=np.float32),
            np.arange(n_tok, dtype=np.int64))
        token_row.radii[:] = 0.0   # tokens appear as they are processed
        self.rows[(RowKind.TOKEN, -1)] = token_row

        for layer in self.model.layers:
            z = layer.index * self.layer_gap

            residual_indices = _subsample_indices(self.model.hidden_dim, self.max_per_row)
            residual = SphereRow(
                RowKind.RESIDUAL, layer.index, layer.attn_o or layer.attn_norm,
                self._centers_along_x(len(residual_indices), 0.0, z),
                residual_indices, n_source=self.model.hidden_dim)
            self.rows[(RowKind.RESIDUAL, layer.index)] = residual

            head = SphereRow(
                RowKind.HEAD, layer.index, layer.query,
                self._head_centers(layer.heads, z),
                np.arange(layer.heads, dtype=np.int64))
            head.radii[:] = 0.14
            self.rows[(RowKind.HEAD, layer.index)] = head

            ffn_indices = _subsample_indices(self.model.intermediate_dim, self.max_per_row)
            ffn = SphereRow(
                RowKind.FFN, layer.index,
                (layer.blocks[0].gate if layer.blocks
                 else layer.ffn_gate or layer.ffn_up or layer.attn_norm),
                self._centers_along_x(len(ffn_indices), -self.row_gap, z),
                ffn_indices, n_source=self.model.intermediate_dim)
            self.rows[(RowKind.FFN, layer.index)] = ffn

    # -------------------------------------------------------- value updates

    def _set_row_values(self, row: SphereRow, values: Float32Array) -> None:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        row.full = values
        self._choose_channels(row)
        row.values = self._sample(row, values)
        # Scale to the 99th percentile: a few channels are hundreds of times
        # larger than the rest and would otherwise flatten everything else.
        row.vmax = max(float(np.percentile(np.abs(values), 99)), 1e-6)
        self._recolor(row)

    def _choose_channels(self, row: SphereRow) -> None:
        """Point each sphere of a subsampled row at its group's strongest channel."""
        n, total = len(row.centers), row.n_source
        if total <= n:
            return
        if (row.kind, row.layer) in self.diff_scales:   # the most changed instead
            strength = self.diff_values[(row.kind, row.layer)][:total]
        elif row.full is not None:
            strength = np.abs(row.full[:total])
        else:
            return
        groups = np.arange(total) * n // total
        order = np.lexsort((-strength, groups))
        chosen = order[np.searchsorted(groups, np.arange(n))].astype(np.int64)
        for sphere, channel in (*row.pins.items(), *row.held.items()):
            chosen[sphere] = channel
        row.source_indices = chosen
        self._flag_row(row)

    def sphere_of(self, row: SphereRow, channel: int) -> int:
        """The sphere that stands for a source channel."""
        n = len(row.centers)
        return channel if row.n_source <= n else int(channel) * n // row.n_source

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
            row.full = None
            row.pins.clear()
            row.radii[:] = 0.0 if kind == RowKind.TOKEN else 0.04
            row.colors[:] = _IDLE_COLOR
        self.arcs.clear()
        self.arcs_dirty = True
        self.token_ids.clear()
        self.active_token = -1
        self.active_layer = -1
        self.column_x = 0.0
        self.column_dirty = True
        self._begin_token(None)
        self.clear_diff()

    def _recolor(self, row: SphereRow) -> None:
        scaled = row.values / max(row.vmax, 1e-6)
        norm = np.clip(scaled, -1.0, 1.0) * 0.5 + 0.5
        rgba = self.cmap(norm.astype(np.float32))
        row.colors = (np.asarray(rgba, dtype=np.float64)[:, :4] * 255).astype(np.uint8)
        row.colors[:, 3] = 255
        # outliers beyond the color range still stand out by size
        mag = np.minimum(np.abs(scaled), 1.8)
        row.radii = (0.04 + 0.10 * mag).astype(np.float32)

    # ------------------------------------------------------------- edits

    def set_edits(self, records: list[EditRecord]) -> None:
        """Map active edit records onto the sphere rows.

        Edited spheres get an op-color badge, their original magnitude is
        kept for the ghost glyph, and the layers they touch are tinted
        (Part II section 12 visual feedback). A weight edit badges the
        neuron, channel or head whose weights it changes.
        """
        self.tinted_layers.clear()
        self.edit_count = len(records)
        self._edit_records = list(records)
        for record in records:
            self._tint_layer(record)
        self._hold_channels()

    def _flag_row(self, row: SphereRow) -> None:
        """Badge the row's spheres that currently show an edited element."""
        key = (row.kind, row.layer)
        if key in self.edit_flags:
            self.edit_flags[key][:] = 0
            self.edit_originals[key][:] = 0.0
        for record in self._edit_records:
            span = self._edited_span(record, row)
            if span is None:
                continue
            covered = (row.source_indices >= span[0]) & (row.source_indices < span[1])
            if not covered.any():
                continue
            if key not in self.edit_flags:
                self.edit_flags[key] = np.zeros(len(row.centers), dtype=np.int8)
                self.edit_originals[key] = np.zeros(len(row.centers), dtype=np.float32)
            self.edit_flags[key][covered] = record.op.value
            # a head's sphere shows its attention, not the output an edit scales
            if (record.scope == EditScope.ACTIVATION and row.kind != RowKind.HEAD
                    and record.original_value is not None):
                self.edit_originals[key][covered] = np.float32(record.original_value)

    def _edited_span(self, record: EditRecord, row: SphereRow) -> tuple[int, int] | None:
        """The ``[start, stop)`` source channels of ``row`` that a record edits."""
        if row.kind == RowKind.TOKEN or not record.index:
            return None
        entry, per = record.index[0], 1
        if record.scope == EditScope.ACTIVATION:
            stream = {RowKind.RESIDUAL: "residual", RowKind.HEAD: "head",
                      RowKind.FFN: "ffn"}[row.kind]
            streams = {f"act.blk.{row.layer}.{stream}"}
            if row.kind == RowKind.HEAD:
                streams.add(f"act.blk.{row.layer}.attention")
            if record.tensor not in streams and not (
                    record.tensor == "residual" == stream):
                return None
        else:
            # a weight matrix's rows are what it computes
            roles = self.model.layers[row.layer]
            computed = {RowKind.RESIDUAL: (roles.attn_o, roles.ffn_down),
                        RowKind.HEAD: (roles.query,),
                        RowKind.FFN: (roles.ffn_gate, roles.ffn_up)}[row.kind]
            if record.tensor not in computed:
                return None
            if row.kind == RowKind.HEAD:
                per = max(1, roles.head_dim * (2 if roles.gated else 1))
        if isinstance(entry, slice):
            start = entry.start or 0
            stop = entry.stop if entry.stop is not None else row.n_source * per
        else:
            start, stop = entry, entry + 1
        start, stop = start // per, -(-stop // per)
        if row.kind == RowKind.HEAD and record.scope != EditScope.ACTIVATION and roles.is_linear:
            return _linear_heads(roles, start, stop)
        return start, stop

    def _tint_layer(self, record: EditRecord) -> None:
        import re
        match = re.search(r"blk\.(\d+)\.", record.tensor)
        if match:
            self.tinted_layers.add(int(match.group(1)))
        elif record.created_at.layer >= 0:
            self.tinted_layers.add(record.created_at.layer)

    # ------------------------------------------------- selection and focus

    def select(self, kind: RowKind, layer: int, index: int) -> None:
        """Mark one object; its sphere keeps showing it while others change."""
        self.select_arc(None)
        self.selected = (kind, layer, index)
        self._hold_channels()

    def select_arc(self, arc: Arc | None) -> None:
        """Mark an attention arc: it stays drawn while others are dimmed."""
        key = None if arc is None else arc.key
        if key != self.selected_arc:
            self.selected_arc = key
            self.arcs_dirty = True
        if arc is not None and self.selected is not None:
            self.selected = None
            self._hold_channels()

    def deselect(self) -> None:
        self.select_arc(None)
        self.selected = None
        self._hold_channels()

    def hit_of(self, kind: RowKind, layer: int, index: int) -> SphereHit | None:
        """The object's current state, by channel, head, neuron or token number."""
        row = self.rows.get((kind, layer))
        if row is None:
            return None
        hit = self.lookup(kind, layer, self.sphere_of(row, index))
        if hit is None or hit.index == (index,) or not 0 <= index < row.n_source:
            return hit
        # its sphere shows a stronger channel of the same group at the moment
        known = row.full is not None and index < len(row.full)
        return replace(hit, index=(int(index),), value=float(row.full[index]) if known else 0.0)

    def set_focus(self, trace: ObjectTrace | None) -> None:
        """Show only this object and what flows in and out of it."""
        self.focus = trace
        self.focus_lit = {}
        if trace is not None:
            for kind, layer, index in self._focus_objects():
                row = self.rows[(kind, layer)]
                self.focus_lit.setdefault((kind, layer), set()).add(
                    self.sphere_of(row, index))
        self._hold_channels()
        self.flows_dirty = self.arcs_dirty = self.focus_dirty = True

    def _focus_objects(self) -> list[tuple[RowKind, int, int]]:
        """The focused object, then the spheres linked to it, strongest first."""
        trace = self.focus
        return [(_FLOW_ROWS[trace.kind], trace.layer, trace.index)] + [
            (_FLOW_ROWS[link.kind], link.layer, link.index)
            for link in (*trace.inputs, *trace.outputs) if link.kind in _FLOW_ROWS]

    def _hold_channels(self) -> None:
        """Pin the edited, selected and focused channels to their spheres."""
        held: dict[tuple[RowKind, int], dict[int, int]] = {key: {} for key in self.rows}

        def hold(kind: RowKind, layer: int, channel: int) -> None:
            row = self.rows[(kind, layer)]
            held[(kind, layer)].setdefault(self.sphere_of(row, channel), channel)

        if self.selected is not None:
            hold(*self.selected)
        if self.focus is not None:
            hold(*self._focus_objects()[0])
        for record in self._edit_records:
            for key, row in self.rows.items():
                span = self._edited_span(record, row)
                if span is not None and span[1] - span[0] == 1:
                    hold(*key, span[0])
        if self.focus is not None:
            for item in self._focus_objects()[1:]:
                hold(*item)
        for item in self.chain:
            hold(*item)
        for key, row in self.rows.items():
            if held[key] != row.held:
                row.held = held[key]
                self._refresh_channels(row)
            self._flag_row(row)

    def _refresh_channels(self, row: SphereRow) -> None:
        """Re-pick a subsampled row's channels after its pins changed."""
        if row.n_source <= len(row.centers):
            return
        if row.full is None:   # nothing computed yet: just relabel the spheres
            self._choose_channels(row)
            for sphere, channel in row.held.items():
                row.source_indices[sphere] = channel
            return
        self._choose_channels(row)
        row.values = self._sample(row, row.full)
        self._recolor(row)

    def position_of(self, kind: str, layer: int, index: int) -> Float32Array | None:
        """Where an end of a traced link is drawn (``None``: nowhere)."""
        if kind == "token":   # above the strip, where its attention arcs land
            return np.array([self._token_x(index), self._token_y(index),
                             layer * self.layer_gap], dtype=np.float32)
        if kind not in _FLOW_ROWS:
            return None
        row = self.rows[(_FLOW_ROWS[kind], layer)]
        return row.centers[self.sphere_of(row, index)]

    def focus_segments(self) -> tuple[Float32Array, NDArray[np.uint8]]:
        """The focused object's lines, in the format of :meth:`flow_segments`."""
        trace = self.focus
        center = self.position_of(trace.kind, trace.layer, trace.index)
        strongest: dict[str, float] = {}
        for link in (*trace.inputs, *trace.outputs):
            strongest[link.how] = max(strongest.get(link.how, 1e-12), abs(link.amount))
        points, colors = [], []
        for link in (*trace.inputs, *trace.outputs):
            end = self.position_of(link.kind, link.layer, link.index)
            if end is None:
                continue
            points += [end, center]
            if link.how == ATTENDS:
                color = _ATTEND
            elif link.how == READS or link.kind == trace.kind:
                color = _CARRY
            else:
                color = _POSITIVE if link.amount >= 0 else _NEGATIVE
            share = abs(link.amount) / strongest[link.how]
            colors.append((*color, int(255 * (0.35 + 0.65 * np.sqrt(share)))))
        return (np.array(points, dtype=np.float32).reshape(-1, 3),
                np.array(colors, dtype=np.uint8).reshape(-1, 4))

    def ghost_radii(self, row: SphereRow) -> Float32Array:
        """Radii of the original-value ghosts (0 for unedited spheres)."""
        originals = self.edit_originals.get((row.kind, row.layer))
        if originals is None:
            return np.zeros(len(row.centers), dtype=np.float32)
        edited = np.abs(originals) > 0
        out = np.zeros(len(row.centers), dtype=np.float32)
        if edited.any():
            mag = np.minimum(np.abs(originals) / max(row.vmax, 1e-6), 1.8)
            out[edited] = (0.06 + 0.10 * mag[edited]).astype(np.float32)
        return out

    def on_event(self, ev: StepEvent) -> None:
        """Fold one StepEvent into the scene (the UI pulls at its own pace)."""
        layer = ev.point.layer
        op = ev.point.op
        if self._pass_over and layer >= 0:
            self._begin_token(self._stream)
        if layer != self.active_layer:
            self.active_layer = layer
            self.flows_dirty = True   # the active layer's lines are brighter
        for edges in ev.flow:
            self._add_flow(edges)
        if op == OpType.EMBED_LOOKUP and ev.values is not None:
            self._pass_over = True
            self._stream = ev.values
            self.active_token = ev.point.token_pos
            self._ensure_token(self.active_token)
            self.column_x = self._token_x(self.active_token)
            self.column_dirty = True
        elif op == OpType.RESIDUAL_ADD and ev.values is not None:
            row = self.rows.get((RowKind.RESIDUAL, layer))
            if row is not None:
                self._set_row_values(row, ev.values)
                self._note_change(ev)
        elif op in (OpType.FFN_GATE, OpType.FFN_UP, OpType.ACTIVATION) and ev.values is not None:
            row = self.rows.get((RowKind.FFN, layer))
            # Step Into yields partial row chunks; only full vectors fit the row
            if row is not None and ev.values.size >= row.n_source:
                self._set_row_values(row, ev.values)
                if op == OpType.ACTIVATION:
                    top = int(np.argmax(np.abs(row.full[:row.n_source])))
                    value = float(row.full[top])
                    self._spikes.append((abs(value) / row.vmax, layer, top, value))
        elif op in ATTENDED and ev.attention_weights is not None:
            w = attention_shares(ev.attention_weights)  # (n_heads, n_pos)
            n_pos = w.shape[1]
            if n_pos > 1:
                reach = 1.0 - w[:, -1]                  # how much it reaches back
            else:
                reach = w[:, 0]
            row = self.rows.get((RowKind.HEAD, layer))
            if row is not None:
                self._set_row_values(row, reach)
                row.vmax = 1.0          # a share of attention: 0..1
                self._recolor(row)
            if n_pos > 2:
                # Nearly every head parks attention on the first token, and on
                # the token itself; look at the ones in between.
                between = w[:, 1:-1]
                head, key = np.unravel_index(int(np.argmax(between)), between.shape)
                self._attention.append((float(between[head, key]), layer,
                                        int(head), int(key) + 1))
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
            row.radii[:token_pos + 1] = 0.2
            row.colors[:token_pos] = np.array([120, 128, 145, 255], dtype=np.uint8)
            row.colors[token_pos] = np.array([255, 255, 255, 255], dtype=np.uint8)

    def _token_x(self, token_pos: int) -> float:
        """Tokens run left to right across the plane, wrapping at its edge."""
        return (token_pos % self._tokens_per_line) * self.token_spacing - self.plane_width / 2

    def _token_y(self, token_pos: int) -> float:
        return self.token_y + (token_pos // self._tokens_per_line) * 0.3

    @property
    def _tokens_per_line(self) -> int:
        return max(1, int(self.plane_width / self.token_spacing) + 1)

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
        self.diff_values = {(RowKind.RESIDUAL, layer): np.asarray(d, np.float32).reshape(-1)
                            for layer, d in residual_diffs.items() if d.any()}
        self.diff_scales = {}
        self.diff_mode = bool(self.diff_values)
        self._show_word(False)

    def set_changes(self, changes: dict[int, LayerDiff]) -> None:
        """Show every row by how much it differs from a reference pass.

        Colors are relative to a large value of the same layer, so layers can
        be compared. Rows without a difference to show go dark.
        """
        self._show_word(False)
        self.diff_values, self.diff_scales = {}, {}
        for layer, diff in changes.items():
            for kind, values, scale in zip(
                    (RowKind.RESIDUAL, RowKind.FFN, RowKind.HEAD),
                    (diff.stream, diff.neurons, diff.heads), diff.scales):
                if values is not None:
                    self.diff_values[(kind, layer)] = values
                    self.diff_scales[(kind, layer)] = scale
        self.flows_dirty = self.flows_dirty or not self.diff_mode  # they are hidden now
        self.diff_mode = True
        self._refresh_all_channels()

    def set_word(self, activity: dict[int, LayerDiff]) -> None:
        """Show what makes up a word's vector. It is not about the run, so the
        run's arcs are hidden along with its flow lines."""
        self.set_changes(activity)
        self._show_word(True)

    def _show_word(self, on: bool) -> None:
        self.arcs_dirty = self.arcs_dirty or on != self.word_shown
        self.word_shown = on

    def clear_diff(self) -> None:
        self._show_word(False)
        had_changes = self.showing_changes
        self.flows_dirty = self.flows_dirty or had_changes
        self.diff_values, self.diff_scales = {}, {}
        self.diff_mode = False
        if had_changes:
            self._refresh_all_channels()

    def _refresh_all_channels(self) -> None:
        for row in self.rows.values():
            if row.full is not None or (row.kind, row.layer) in self.diff_scales:
                self._refresh_channels(row)

    @property
    def showing_changes(self) -> bool:
        return self.diff_mode and (bool(self.diff_scales) or not self.diff_values)

    def _heat(self, row: SphereRow) -> Float32Array | None:
        """How different each sphere is, 0..1 (``None``: not in a diff view)."""
        if not self.diff_mode or row.kind == RowKind.TOKEN:
            return None
        key = (row.kind, row.layer)
        diff = self.diff_values.get(key)
        if diff is None:
            return np.zeros(len(row.centers), np.float32) if self.showing_changes else None
        heat = self._sample(row, diff)
        if key in self.diff_scales:
            heat = np.minimum(heat / self.diff_scales[key], 1.0)
            return heat ** 0.5 if self.word_shown else heat  # keep middling parts visible
        return (heat / max(float(heat.max()), 1e-12)) ** 0.5

    def shown_radii(self, row: SphereRow) -> Float32Array:
        """Sphere sizes as drawn: by difference while changes are shown."""
        heat = self._heat(row) if self.showing_changes else None
        if heat is None:
            return row.radii
        if self.word_shown:
            return (0.04 + 0.08 * heat + 0.12 * heat ** 6).astype(np.float32)
        return (0.03 + 0.15 * heat).astype(np.float32)

    def set_chain(self, objects: list[tuple[RowKind, int, int]]) -> None:
        """Draw a line through these objects, in order from the output down."""
        if objects != self.chain:
            self.chain = list(objects)
            self.chain_dirty = True
            self._hold_channels()

    def chain_points(self) -> Float32Array:
        """From above the last layer through every object of the chain."""
        top = [0.0, 0.0, (self.model.n_layers + 0.5) * self.layer_gap]
        return np.array([top] + [
            self.rows[(kind, layer)].centers[
                self.sphere_of(self.rows[(kind, layer)], index)]
            for kind, layer, index in self.chain], dtype=np.float32)

    def glyph_colors(self, row: SphereRow) -> NDArray[np.uint8]:
        out = np.repeat(row.colors, self.template_size, axis=0)
        t = self._heat(row)
        if t is not None:
            heat_rgb = np.column_stack([
                (20 + 235 * t), (30 + 110 * t), (20 + 20 * t),
            ]).astype(np.uint8)
            if self.word_shown:
                shade = WORD_QUIET + (1.0 - WORD_QUIET) * t[:, None]
                glow = 0.3 * t[:, None] ** 6        # only the strongest turn paler
                heat_rgb = (shade * np.array(WORD_COLORS[row.kind]) * (1.0 - glow)
                            + 255 * glow).astype(np.uint8)
            out[:, :3] = np.repeat(heat_rgb, self.template_size, axis=0)
        lit = self.focus_lit.get((row.kind, row.layer))
        if lit is not None:
            dim = np.ones(len(row.centers), dtype=bool)
            dim[list(lit)] = False
            dim = np.repeat(dim, self.template_size)
            # a lit-up word stays readable around the object flown to
            out[dim, :3] = out[dim, :3] * (0.7 if self.word_shown else 1 / 3)
        flags = self.edit_flags.get((row.kind, row.layer))
        if flags is not None and flags.any():
            for op in EditOp:
                color = EDIT_OP_COLORS[op]
                mask = np.repeat(flags == op.value, self.template_size)
                out[mask, :3] = color
                out[mask, 3] = 255
        return out

    def drawn_arcs(self, layer: int | None = None) -> list[tuple[Arc, float]]:
        """The arcs to show, strongest first, with their opacity.

        With ``layer``, only the latest token's arcs in that layer.
        """
        if not self.show_arcs or self.word_shown:
            return []
        shown = []
        for arc in self.arcs:
            if layer is not None and (arc.layer != layer
                                      or arc.query_token != self._pass_token):
                continue
            strength = float(arc.weight) * self.arc_fade ** arc.age
            if arc.key == self.selected_arc:
                shown.append((arc, 2.0))        # always there, and first
            elif strength >= 0.02 and self.arc_head in (None, arc.head):
                shown.append((arc, strength))
        shown.sort(key=lambda pair: -pair[1])
        dim = 0.35 if any(alpha > 1.0 for _, alpha in shown) else 1.0
        return [(arc, 1.0 if alpha > 1.0 else dim * alpha)
                for arc, alpha in shown[:_MAX_DRAWN_ARCS]]

    def arc_points(self, arc: Arc) -> Float32Array:
        """Its curve, ``(25, 3)``. The heads between two tokens fan out."""
        x0, x1 = self._token_x(arc.key_token), self._token_x(arc.query_token)
        y0, y1 = self._token_y(arc.key_token), self._token_y(arc.query_token)
        t = np.linspace(0.0, 1.0, 25)
        bow = np.sin(np.pi * t)
        across = (arc.head + 0.5) / max(1, self.model.most_heads)  # 0..1 over the heads
        height = (0.2 + 0.4 * across) * abs(x1 - x0)
        lean = (across - 0.5) * 0.7 * self.layer_gap
        return np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + height * bow,
                         arc.layer * self.layer_gap + lean * bow],
                        axis=1).astype(np.float32)

    def arc_polylines(self, layer: int | None = None
                      ) -> list[tuple[Float32Array, float, tuple[int, int, int]]]:
        """Arc geometry: (points (P,3), alpha, rgb color) per drawn arc."""
        return [(self.arc_points(arc), alpha, head_color(arc.head))
                for arc, alpha in self.drawn_arcs(layer)]

    def column_points(self) -> Float32Array:
        """Translucent residual-stream column for the active token."""
        z0 = -self.layer_gap
        z1 = self.model.n_layers * self.layer_gap
        y = self._token_y(max(0, self.active_token))
        return np.array([[self.column_x, y, z0], [self.column_x, y, z1]],
                        dtype=np.float32)

    # --------------------------------------------------------------- flow

    def _begin_token(self, embedding: Float32Array | None) -> None:
        self._stream = embedding
        self._pass_token = self.active_token
        self._pass_over = False
        self._changes.clear()
        self._attention.clear()
        self._spikes.clear()
        self.flows.clear()
        self.flows_dirty = True
        for row in self.rows.values():
            row.pins.clear()

    def _note_change(self, ev: StepEvent) -> None:
        """How much an attention or FFN block changed the residual stream."""
        if self._stream is not None and ev.point.layer < len(self.model.layers):
            before = float(np.linalg.norm(self._stream))
            part = ("attention" if ev.tensor == self.model.layers[ev.point.layer].attn_o
                    else "feed-forward")
            change = float(np.linalg.norm(ev.values - self._stream)) / max(before, 1e-6)
            if ev.point.layer > 0:   # layer 0 always dwarfs the small embedding
                self._changes.append((change, ev.point.layer, part))
        self._stream = ev.values

    def _flow_row(self, kind: str, layer: int) -> SphereRow | None:
        return self.rows.get((_FLOW_ROWS[kind], layer))

    def _add_flow(self, edges: FlowEdges) -> None:
        self.flows[(edges.layer, edges.stage)] = edges
        self.flows_dirty = True
        # The spheres at both ends must show the channels the lines are about.
        for kind, layer, ids in ((edges.src_kind, edges.src_layer, edges.src),
                                 (edges.dst_kind, edges.layer, edges.dst)):
            row = self._flow_row(kind, layer)
            if row is None or row.n_source <= len(row.centers):
                continue
            for channel in ids:
                row.pins.setdefault(self.sphere_of(row, int(channel)), int(channel))
            if row.full is not None:
                self._choose_channels(row)
                row.values = self._sample(row, row.full)
                self._recolor(row)

    def _flow_ends(self, edges: FlowEdges) -> tuple[Float32Array, Float32Array]:
        ends = []
        for kind, layer, ids in ((edges.src_kind, edges.src_layer, edges.src),
                                 (edges.dst_kind, edges.layer, edges.dst)):
            row = self._flow_row(kind, layer)
            ends.append(row.centers[[self.sphere_of(row, int(i)) for i in ids]])
        return ends[0], ends[1]

    def flow_segments(self, layer: int | None = None
                      ) -> tuple[Float32Array, NDArray[np.uint8]]:
        """Flow lines as ``(points (2n, 3), rgba (n, 4))``, start before end.

        Orange adds to its target, blue subtracts, gray is carried unchanged.
        Opacity is the contribution relative to its stage's strongest.
        """
        points, colors = [], []
        for edges in self.flows.values():
            if not len(edges.weight) or (layer is not None and edges.layer != layer):
                continue
            start, end = self._flow_ends(edges)
            points.append(np.stack([start, end], axis=1).reshape(-1, 3))
            strength = np.abs(edges.weight) / max(float(np.abs(edges.weight).max()), 1e-12)
            rgba = np.zeros((len(strength), 4), dtype=np.uint8)
            rgba[:, :3] = (_CARRY if edges.stage == "carry" else
                           np.where(edges.weight[:, None] >= 0, _POSITIVE, _NEGATIVE))
            bright = 1.0 if edges.layer == self.active_layer else 0.45
            rgba[:, 3] = (255 * bright * (0.25 + 0.75 * np.sqrt(strength))).astype(np.uint8)
            colors.append(rgba)
        if not points:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.uint8)
        return np.vstack(points).astype(np.float32), np.vstack(colors)

    def layer_corners(self, layer: int) -> Float32Array:
        """Corners of a layer's plane, in outline order."""
        x = self.plane_width / 2 + 0.3
        y0, y1 = -self.row_gap - 0.7, self.token_y + 0.9
        z = layer * self.layer_gap
        return np.array([[-x, y0, z], [x, y0, z], [x, y1, z], [-x, y1, z]],
                        dtype=np.float32)

    def highlights(self, per_kind: int = 3) -> list[Highlight]:
        """The current token's most notable moments, best of each kind first."""
        def strongest(items):
            return sorted(items, reverse=True)[:per_kind]

        kinds: list[list[Highlight]] = [[], [], []]
        for weight, layer, head, key in strongest(self._attention):
            query = max(0, self._pass_token)
            sphere = self.rows[(RowKind.HEAD, layer)].centers[head]
            kinds[0].append(Highlight(
                f"Layer {layer}, head {head}: {weight:.0%} of its attention goes from "
                f"token {query + 1} back to token {key + 1}",
                layer, self.layer_corners(layer), sphere))
        for ratio, layer, neuron, value in strongest(self._spikes):
            row = self.rows[(RowKind.FFN, layer)]
            sphere = row.centers[self.sphere_of(row, neuron)]
            points = [sphere[None]]
            for stage in ("ffn_in", "ffn_out"):
                edges = self.flows.get((layer, stage))
                if edges is not None:
                    start, end = self._flow_ends(edges)
                    mine = (edges.dst if stage == "ffn_in" else edges.src) == neuron
                    points += [start[mine], end[mine]]
            kinds[1].append(Highlight(
                f"Layer {layer}, neuron {neuron}: fires at {value:+.1f}, {ratio:.0f}x the "
                "layer's 99th percentile", layer, np.vstack(points), sphere))
        for change, layer, part in strongest(self._changes):
            corners = self.layer_corners(layer)
            kinds[2].append(Highlight(
                f"Layer {layer}: {part} changed the residual stream by {change:.0%}",
                layer, corners, corners[3]))
        return [kind[i] for i in range(per_kind) for kind in kinds if i < len(kind)]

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


def head_color(head: int) -> tuple[int, int, int]:
    """The color of an attention head; neighbors get very different ones."""
    return _hsv_to_rgb(head * 0.618034 % 1.0, 0.75 if head % 2 else 0.5, 1.0)


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return int(r * 255), int(g * 255), int(b * 255)
