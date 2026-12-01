"""Figures for the notebook; every figure can be saved next to the session (results/<run>/)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

from .detect import KIND_COLOURS


def _show(ax, img, title=None, **kw):
    ax.imshow(np.clip(img, 0, 1), cmap="gray" if img.ndim == 2 else None, **kw)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def draw_entities(ax, ents, dx=0.0, dy=0.0, labels=True, lw=1.2):
    for e in ents:
        c = KIND_COLOURS.get(e.label or e.kind, (1, 1, 1))
        if e.poly:
            p = np.asarray(e.poly) + [dx, dy]
            ax.add_patch(Polygon(p, closed=True, fill=False, ec=c, lw=lw))
        else:
            x0, y0, x1, y1 = e.bbox
            ax.add_patch(Rectangle((x0 + dx, y0 + dy), x1 - x0, y1 - y0, fill=False, ec=c, lw=lw))
        if e.kind == "cross":
            ax.plot(e.centroid[0] + dx, e.centroid[1] + dy, "+", color=c, ms=10, mew=1.5)
        if labels:
            ax.text(e.bbox[0] + dx, e.bbox[1] + dy - 3, f"{e.id}:{e.label or e.kind}", color=c, fontsize=6)


def link_entities(entsA, entsB, t, tol_px=30.0):
    """B's entities moved by t into A; nearest of the same kind within tol -> [(a, b, distance px)]."""
    out = []
    for b in entsB:
        q = np.asarray(b.centroid) + t
        best = None
        for a in entsA:
            if a.kind != b.kind:
                continue
            d = np.linalg.norm(np.asarray(a.centroid) - q)
            if d < tol_px and (best is None or d < best[2]):
                best = (a, b, d)
        if best:
            out.append(best)
    return out


def pair_figure(A, B, res, entsA=(), entsB=(), max_lines=300, title=""):
    """A | B side by side (B to the right or below, as they lie), objects outlined by kind, keypoint matches
    (blue: inliers, red: rejected) and the objects found in both (green lines)."""
    side = abs(res.t[0]) >= abs(res.t[1]) if res.ok else True
    H, W = A.shape[:2]
    gap = 20
    if side:
        canvas = np.ones((max(H, B.shape[0]), W + gap + B.shape[1]) + A.shape[2:], np.float32)
        canvas[:H, :W] = A; canvas[:B.shape[0], W + gap:] = B
        off = np.array([W + gap, 0])
    else:
        canvas = np.ones((H + gap + B.shape[0], max(W, B.shape[1])) + A.shape[2:], np.float32)
        canvas[:H, :W] = A; canvas[H + gap:, :B.shape[1]] = B
        off = np.array([0, H + gap])
    fig, ax = plt.subplots(figsize=(14, 7 if side else 10))
    _show(ax, canvas, title or res.summary())
    if res.kpA is not None:
        idx = np.arange(len(res.kpA))
        rng = np.random.default_rng(0)
        for mask, col, a in ((res.inl, "#2f6bff", 0.6), (~res.inl, "#ff3030", 0.25)):
            ii = idx[mask]
            if len(ii) > max_lines:
                ii = rng.choice(ii, max_lines, replace=False)
            for i in ii:
                pa, pb = res.kpA[i], res.kpB[i] + off
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], "-", color=col, lw=0.4, alpha=a)
    draw_entities(ax, entsA)
    draw_entities(ax, entsB, *off)
    if res.ok:
        for a, b, d in link_entities(entsA, entsB, res.t):
            pa, pb = np.asarray(a.centroid), np.asarray(b.centroid) + off
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], "-", color="#00d040", lw=1.4)
        # the overlap as the result places it
        ax.add_patch(Rectangle((max(0, res.t[0]), max(0, res.t[1])), W - abs(res.t[0]), H - abs(res.t[1]), fill=False, ec="yellow", ls="--", lw=1))
    fig.tight_layout()
    return fig


def entities_figure(img, ents, title=""):
    fig, ax = plt.subplots(figsize=(11, 8))
    _show(ax, img, title)
    draw_entities(ax, ents)
    return fig


def plan_figure(gp, boxes, area, frames_order=None, title=""):
    """The overlap map: every frame's footprint, the grid lines, objects (green) and crosses (blue)."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ex, ey = gp.ext
    for b in boxes:
        c = KIND_COLOURS.get(b.kind, (0.5, 0.5, 0.5))
        ax.add_patch(Rectangle((b.x0, b.y0), b.w, b.h, fc=c, ec=c, alpha=0.6, lw=1.5))
    for r, y in enumerate(gp.ys):
        for x in gp.xs[r]:
            ax.add_patch(Rectangle((x, y), ex, ey, fill=False, ec="#e02020", lw=0.6, alpha=0.7))
    ax.add_patch(Rectangle(area[:2], area[2] - area[0], area[3] - area[1], fill=False, ec="k", lw=1.5, ls="--"))
    if frames_order is not None:
        c = np.array([(x + ex / 2, y + ey / 2) for _, _, x, y in frames_order])
        ax.plot(c[:, 0], c[:, 1], "-", color="#808080", lw=0.6)
        ax.plot(c[0, 0], c[0, 1], "o", color="k")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.invert_yaxis()
    ax.set_xlabel("x, µm"); ax.set_ylabel("y, µm")
    ax.set_title(title or f"{gp.n} frames, {gp.kind}")
    return fig


def mosaic_figure(mos, P, shape, lo, scale, owner=None, crosses=None, title=""):
    fig, ax = plt.subplots(figsize=(14, 7))
    _show(ax, mos, title)
    H, W = shape
    for i, p in enumerate(P):
        o = (p - lo) * scale
        ax.add_patch(Rectangle(o, W * scale, H * scale, fill=False, ec="#ffcc00", lw=0.5, alpha=0.6))
        ax.text(o[0] + 4, o[1] + 12, str(i), color="#ffcc00", fontsize=7)
    if owner is not None:
        edge = (np.diff(owner, axis=1, prepend=owner[:, :1]) != 0) | (np.diff(owner, axis=0, prepend=owner[:1]) != 0)
        ys, xs = np.nonzero(edge)
        ax.plot(xs, ys, ",", color="#ff00ff", alpha=0.5)
    if crosses is not None:
        for m, spread, frs in crosses:
            q = (m - lo) * scale
            ax.plot(q[0], q[1], "+", color="#2f6bff", ms=10)
    return fig
