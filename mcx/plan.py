"""3, 6, 7, 8. Where to put the frames.

Everything here is in stage µm (sample coordinates aligned with the stage axes). A frame taken at stage s covers
s + [lo, hi] (Optics.frame_box_um). "Position" below = the low edge of the footprint along an axis.

Silent stitching rule: each frame has a buffer band of width b at each edge; nothing that must stay whole
(crosses with their numbers, crystals, optionally dirt) may lie in a buffer band, padded by the stage error e.
Then every seam (which runs inside the overlap, away from the buffers) passes through empty substrate.

Along one axis this is a shortest path: candidate positions on the motor grid whose two edge bands are free,
steps between overlap o_min (o_dense where the overlap touches an object) and o_max; fewest frames first,
then the widest clearance (the closest any band comes to an object).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def q_motor(v, step=5.0):
    return np.round(np.asarray(v, float) / step) * step


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "crystal"
    id: int = -1

    def pad(self, d):
        return Box(self.x0 - d, self.y0 - d, self.x1 + d, self.y1 + d, self.kind, self.id)

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0


def merge(iv):
    iv = sorted((a, b) for a, b in iv if b > a)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def project(boxes, axis, span=None):
    """Intervals along axis (0: x, 1: y) of the boxes that meet the perpendicular span (lo, hi)."""
    out = []
    for b in boxes:
        lo, hi = (b.x0, b.x1) if axis == 0 else (b.y0, b.y1)
        plo, phi = (b.y0, b.y1) if axis == 0 else (b.x0, b.x1)
        if span is None or (phi > span[0] and plo < span[1]):
            out.append((lo, hi))
    return merge(out)


def _hits(iv, a, b):
    """Does [a, b] meet any interval? and the distance from [a, b] to the nearest one."""
    d = np.inf
    for lo, hi in iv:
        if hi > a and lo < b:
            return True, 0.0
        d = min(d, a - hi if hi <= a else lo - b)
    return False, d


@dataclass
class AxisPlan:
    pos: np.ndarray                 # low edges of the footprints, µm, in order
    extent: float
    overlaps: np.ndarray            # per neighbour pair, fraction of the extent
    clearance: np.ndarray           # per frame, µm from its buffer bands to the nearest object
    conflicts: list = field(default_factory=list)   # frames whose buffer could not be kept clear
    level: str = "strict"

    def __repr__(self):
        o = self.overlaps
        return (f"<AxisPlan {len(self.pos)} frames, overlap {o.min():.0%}..{o.max():.0%} (mean {o.mean():.0%}), "
                f"min clearance {self.clearance.min():.1f} µm, {self.level}, conflicts {self.conflicts}>" if len(o) else
                f"<AxisPlan {len(self.pos)} frame(s)>")


def plan_axis(lo, hi, extent, buffer, forbid, dense=(), o_min=0.10, o_dense=0.35, o_max=0.60, step=5.0):
    """Frames along one axis covering [lo, hi]. forbid: intervals (already padded by the stage error) that no
    buffer band may touch; dense: intervals that raise the overlap of any pair whose overlap meets them."""
    xs = np.unique(q_motor(np.arange(lo - extent + buffer, hi + step, step), step))
    ok, clr = [], []
    for x in xs:
        h1, d1 = _hits(forbid, x, x + buffer)
        h2, d2 = _hits(forbid, x + extent - buffer, x + extent)
        ok.append(not (h1 or h2))
        clr.append(min(d1, d2))
    ok, clr = np.array(ok), np.array(clr)
    clr = np.where(np.isinf(clr), extent, clr)
    smax = extent * (1 - o_min)
    smin = extent * (1 - o_max)
    n = len(xs)
    start = [i for i in range(n) if ok[i] and xs[i] <= lo < xs[i] + extent]
    if not start:
        return None
    # layered search: best bottleneck clearance with k frames
    best = {i: (clr[i], -1) for i in start}
    layers = [best]
    for _ in range(int((hi - lo) / max(smin, step)) + 3):
        done = [i for i in layers[-1] if xs[i] + extent >= hi]
        if done:
            i = max(done, key=lambda j: layers[-1][j][0])
            path = [i]
            for L in range(len(layers) - 1, 0, -1):
                path.append(layers[L][path[-1]][1])
            path = path[::-1]
            pos = xs[path]
            ov = 1 - np.diff(pos) / extent
            return AxisPlan(pos, extent, ov, clr[path])
        nxt = {}
        for i, (bott, _) in layers[-1].items():
            j0 = np.searchsorted(xs, xs[i] + smin - 1e-9)
            j1 = np.searchsorted(xs, xs[i] + smax + 1e-9)
            for j in range(j0, j1):
                if not ok[j]:
                    continue
                s = xs[j] - xs[i]
                ov_a, ov_b = xs[j], xs[i] + extent
                if dense and _hits(dense, ov_a, ov_b)[0] and s > extent * (1 - o_dense) + 1e-9:
                    continue
                v = min(bott, clr[j])
                if j not in nxt or v > nxt[j][0]:
                    nxt[j] = (v, i)
        if not nxt:
            return None
        layers.append(nxt)
    return None


def plan_axis_robust(lo, hi, extent, buffer, levels, dense=(), **kw):
    """levels: [(name, forbid intervals)] from strictest to loosest; the first that has a plan is used.
    With none, a plain uniform plan at o_min and every frame flagged."""
    for name, forbid in levels:
        p = plan_axis(lo, hi, extent, buffer, forbid, dense, **kw)
        if p is not None:
            p.level = name
            if name != levels[0][0]:
                strict = levels[0][1]
                p.conflicts = [k for k, x in enumerate(p.pos) if _hits(strict, x, x + buffer)[0] or _hits(strict, x + extent - buffer, x + extent)[0]]
            return p
    o = kw.get("o_min", 0.1)
    step = kw.get("step", 5.0)
    n = int(np.ceil((hi - lo - extent) / (extent * (1 - o)))) + 1 if hi - lo > extent else 1
    pos = q_motor(lo + np.arange(n) * extent * (1 - o), step)
    return AxisPlan(pos, extent, 1 - np.diff(pos) / extent, np.zeros(n), list(range(n)), "none")


# ------------------------------------------------------------------ objects -> forbidden sets

def keep_whole(boxes, err, kinds=("cross", "crystal")):
    """Boxes padded by the stage error (and the draft map's own error) for the kinds that must stay whole."""
    return [b.pad(err) for b in boxes if b.kind in kinds]


def cross_boxes(design, lat_to_stage, area, err=0.0):
    """Keep-out boxes (cross + numbers) of every cross in area (x0, y0, x1, y1 stage µm).
    lat_to_stage(X, Y) -> stage µm of cross (X, Y); the box is taken symmetric (orientation-free)."""
    lo, hi = design.keepout
    r = max(abs(v) for v in (*lo, *hi)) + err
    out = []
    for X in range(1, design.n + 1):
        for Y in range(1, design.n + 1):
            c = lat_to_stage(X, Y)
            if area[0] - r <= c[0] <= area[2] + r and area[1] - r <= c[1] <= area[3] + r:
                out.append(Box(c[0] - r, c[1] - r, c[0] + r, c[1] + r, "cross", X * 1000 + Y))
    return out


# ------------------------------------------------------------------ 2-D plans

@dataclass
class GridPlan:
    xs: list                         # per row: x positions (global grid: the same list for every row)
    ys: np.ndarray
    ext: tuple
    plans_x: list
    plan_y: AxisPlan
    kind: str = "global"

    def frames(self, order="snake"):
        """[(row, col, x_low, y_low)] in shooting order; snake / raster / columns."""
        out = []
        if order == "columns":
            xs = self.xs[0]
            for c, x in enumerate(xs):
                rows = range(len(self.ys)) if c % 2 == 0 else range(len(self.ys) - 1, -1, -1)
                out += [(r, c, x, self.ys[r]) for r in rows]
            return out
        for r, y in enumerate(self.ys):
            cols = list(enumerate(self.xs[r]))
            if order == "snake" and r % 2:
                cols = cols[::-1]
            out += [(r, c, x, y) for c, x in cols]
        return out

    @property
    def n(self):
        return sum(len(x) for x in self.xs)


def _levels(boxes, err, axis, span):
    strict = project(keep_whole(boxes, err, ("cross", "crystal", "residue", "dirt")), axis, span)
    main = project(keep_whole(boxes, err, ("cross", "crystal")), axis, span)
    crys = project(keep_whole(boxes, err, ("crystal",)), axis, span)
    return [("all objects", strict), ("crosses+crystals", main), ("crystals", crys)]


def plan_grid(area, boxes, ext, buffer, err, o_min=0.10, o_dense=0.35, o_max=0.60, step=5.0, per_row=True):
    """area (x0, y0, x1, y1) stage µm; ext (ex, ey) footprint size. Rows along y from the projection of all
    objects; inside each row the x positions from the objects in that row's strip (per_row) or from all objects
    (one global set of columns: the picture with full-length lines)."""
    ex, ey = ext
    dense_y = project([b for b in boxes if b.kind == "crystal"], 1)
    py = plan_axis_robust(area[1], area[3], ey, buffer, _levels(boxes, err, 1, None), dense_y,
                          o_min=o_min, o_dense=o_dense, o_max=o_max, step=step)
    xs, plans = [], []
    for y in (py.pos if per_row else py.pos[:1]):
        span = (y, y + ey) if per_row else None
        dense_x = project([b for b in boxes if b.kind == "crystal"], 0, span)
        px = plan_axis_robust(area[0], area[2], ex, buffer, _levels(boxes, err, 0, span), dense_x,
                              o_min=o_min, o_dense=o_dense, o_max=o_max, step=step)
        xs.append(px.pos)
        plans.append(px)
    if not per_row:
        xs = xs * len(py.pos)
        plans = plans * len(py.pos)
    return GridPlan(xs, py.pos, ext, plans, py, "rows" if per_row else "global")


def uniform_axis(lo, n, extent, overlap, step=5.0):
    return q_motor(lo + np.arange(n) * extent * (1 - overlap), step)


# ------------------------------------------------------------------ paths for the experiments

def path_line(x0, y0, n, step_um, axis=0, sign=+1):
    """n frames along x (axis 0) or y (axis 1)."""
    k = np.arange(n) * step_um * sign
    pts = np.c_[x0 + (k if axis == 0 else 0 * k), y0 + (k if axis == 1 else 0 * k)]
    return [(i, 0, *q_motor(p)) for i, p in enumerate(pts)]


def path_L(x0, y0, n, m, sx, sy, first="x"):
    """Г: n frames along x then m along y from the last (first='x'), or y first then x. Corner frame shared."""
    pts = [(x0, y0)]
    a, b = (0, 1) if first == "x" else (1, 0)
    for k in range(1, n):
        p = list(pts[-1]); p[a] += (sx if a == 0 else sy); pts.append(tuple(p))
    for k in range(m):
        p = list(pts[-1]); p[b] += (sx if b == 0 else sy); pts.append(tuple(p))
    return [(i, 0, *q_motor(p)) for i, p in enumerate(pts)]


def path_P(x0, y0, n, m, sx, sy):
    """П: down a column (n frames along y), m steps along x, back up a column (n frames)."""
    pts = [(x0, y0 + k * sy) for k in range(n)]
    for k in range(1, m + 1):
        pts.append((x0 + k * sx, y0 + (n - 1) * sy))
    xe = x0 + m * sx
    pts += [(xe, y0 + k * sy) for k in range(n - 2, -1, -1)]
    return [(i, 0, *q_motor(p)) for i, p in enumerate(pts)]


def safe_shift(obj: Box, frame: Box, buffer, err):
    """How far the frame may move (dx, dy ranges, µm) and still hold obj whole inside its safe core
    (buffer from each edge, err for the stage). None on an axis: obj too big for the core along it."""
    out = []
    for o0, o1, f0, f1 in ((obj.x0, obj.x1, frame.x0, frame.x1), (obj.y0, obj.y1, frame.y0, frame.y1)):
        lo = (o1 + err + buffer) - f1          # frame must move at least this much (its high edge past the object)
        hi = (o0 - err - buffer) - f0          # and at most this much
        out.append((lo, hi) if lo <= hi else None)
    return out


def feasibility(design, frame_um, buffer, err, o_min=0.1, o_max=0.6, length_um=None, step=5.0):
    """Along one axis of a cross lattice, with nothing but crosses: can frames be placed so that no cross (with its
    numbers) ever touches a buffer band? -> AxisPlan (None: impossible at any overlap in [o_min, o_max])."""
    lo_k, hi_k = design.keepout
    r = max(abs(v) for v in (*lo_k, *hi_k)) + err
    L = length_um or 6 * design.pitch + frame_um
    forbid = merge([(k * design.pitch - r, k * design.pitch + r) for k in range(-2, int(L / design.pitch) + 3)])
    return plan_axis(0.0, L, frame_um, buffer, forbid, (), o_min=o_min, o_dense=o_min, o_max=o_max, step=step)
