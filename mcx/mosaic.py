"""Frames -> poses -> one picture.

Poses.   P_i (px, canvas = sample seen in the camera's orientation). The stage predicts P0_i = M (s_i - s_0).
         Every registered pair gives P_j - P_i = t_ij. All frames are solved at once by least squares with a weak
         pull to the stage (sigma_stage), so a pair that failed is bridged by the stage, and nothing accumulates
         along a chain more than the pairs themselves allow. Optional anchors: a cross (X, Y) seen in frame i at
         q is at T + A (X, Y) (one lattice for the whole map, unknown T and A) -> the crosses hold the map straight.
Truth.   The crosses: a cross seen in two frames must land on one canvas point (its spread is the seam error,
         measured, not simulated), and all crosses must sit on one square lattice of pitch L.
Picture. Each canvas pixel blends the frames by how deep inside each it is (soft-max of the distance to the frame
         edge, width tau): seams fall midway between frames, a few px wide; objects can be pinned to the one
         frame that holds them whole. Per-frame, per-channel gains from the overlaps remove brightness steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

from .register import register, overlap_boxes, PairResult


@dataclass
class Edge:
    i: int
    j: int
    res: PairResult
    w: float = 1.0

    @property
    def t(self):
        return self.res.t


def predict(stage_xy, M, ref=None):
    s = np.asarray(stage_xy, float)
    ref = s[0] if ref is None else np.asarray(ref, float)
    return (s - ref) @ np.asarray(M).T


def neighbours(P0, shape, min_frac=0.03, sequential_only=False):
    """Pairs (i<j) whose predicted footprints overlap by at least min_frac of a frame."""
    H, W = shape
    n = len(P0)
    if sequential_only:
        return [(i, i + 1) for i in range(n - 1)]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.abs(P0[j] - P0[i])
            if d[0] < W and d[1] < H and (W - d[0]) * (H - d[1]) >= min_frac * W * H:
                out.append((i, j))
    return out


def measure(imgs, pairs, P0, method, xfm=None, window=None, min_ncc=0.3, sigma_pair_px=0.1):
    """Register every pair; failed or low-NCC pairs are kept (flagged) for the report but get weight 0.
    A good pair weighs 1/sigma_pair^2 (px): against it the stage prior (solve's sigma_stage) is weak, so a
    small error of M (angle, scale) cannot bend a long chain."""
    edges = []
    for i, j in pairs:
        r = register(imgs[i], imgs[j], method, xfm, t0=P0[j] - P0[i], window=window)
        w = 1.0 / sigma_pair_px ** 2 if (r.ok and r.ncc >= min_ncc) else 0.0
        edges.append(Edge(i, j, r, w))
    return edges


@dataclass
class Solution:
    P: np.ndarray
    resid: dict = field(default_factory=dict)        # (i, j) -> residual px of that pair after the solve
    dropped: list = field(default_factory=list)
    lattice: tuple | None = None                     # (A 2x2, T 2) when anchors were used
    rms_px: float = float("nan")

    def report(self):
        r = np.array([np.linalg.norm(v) for v in self.resid.values()]) if self.resid else np.zeros(0)
        s = f"{len(self.P)} frames, {len(self.resid)} pairs, residual rms {np.sqrt((r**2).mean()) if len(r) else 0:.3f} px, max {r.max() if len(r) else 0:.3f} px"
        return s + (f", dropped {self.dropped}" if self.dropped else "")


def solve(n, edges, P0, sigma_stage_px=50.0, anchors=None, robust_px=0.75, iters=4):
    """edges: Edge list; P0 (n,2) stage prediction; anchors: [(i, q (2,), (X, Y))].
    Linear least squares, then pairs off by more than max(robust_px, 3 MAD) are dropped and it is solved again."""
    active = [e for e in edges if e.w > 0 and e.t is not None]
    dropped = []
    for _ in range(iters):
        nA = 6 if anchors else 0
        rows, cols, vals, rhs = [], [], [], []
        k = 0
        for e in active:
            sw = np.sqrt(e.w)
            for ax in range(2):
                rows += [k, k]; cols += [2 * e.j + ax, 2 * e.i + ax]; vals += [sw, -sw]; rhs.append(sw * e.t[ax]); k += 1
        ws = 1.0 / sigma_stage_px
        for i in range(n):
            for ax in range(2):
                rows.append(k); cols.append(2 * i + ax); vals.append(ws); rhs.append(ws * P0[i][ax]); k += 1
        if anchors:
            b = 2 * n                                       # unknowns: Tx, Ty, A00, A01, A10, A11
            for i, q, XY in anchors:
                X, Y = XY
                # P_i + q - T - A (X, Y) = 0
                rows += [k] * 4; cols += [2 * i, b, b + 2, b + 3]; vals += [1, -1, -X, -Y]; rhs.append(-q[0]); k += 1
                rows += [k] * 4; cols += [2 * i + 1, b + 1, b + 4, b + 5]; vals += [1, -1, -X, -Y]; rhs.append(-q[1]); k += 1
        Asp = sparse.csr_matrix((vals, (rows, cols)), shape=(k, 2 * n + nA))
        x = lsqr(Asp, np.array(rhs), atol=1e-12, btol=1e-12, iter_lim=20000)[0]
        P = x[:2 * n].reshape(n, 2)
        res = {(e.i, e.j): P[e.j] - P[e.i] - e.t for e in active}
        mag = np.array([np.linalg.norm(v) for v in res.values()]) if res else np.zeros(0)
        if len(mag) < 3:
            break
        lim = max(robust_px, 3 * 1.4826 * np.median(np.abs(mag - np.median(mag))) + np.median(mag))
        bad = [e for e, m in zip(active, mag) if m > lim]
        if not bad:
            break
        dropped += [(e.i, e.j) for e in bad]
        active = [e for e in active if e not in bad]
    lat = (x[2 * n + 2:].reshape(2, 2), x[2 * n:2 * n + 2]) if anchors else None
    mag = np.array([np.linalg.norm(v) for v in res.values()]) if res else np.zeros(0)
    return Solution(P, res, dropped, lat, float(np.sqrt((mag ** 2).mean())) if len(mag) else float("nan"))


# ------------------------------------------------------------------ photometric

def gains(imgs, P, pairs):
    """Per frame, per channel multiplicative gain g_i with g_i m_i ~ g_j m_j over each overlap (log least squares,
    mean gain 1)."""
    n = len(imgs)
    ch = imgs[0].shape[2] if imgs[0].ndim == 3 else 1
    out = np.ones((n, ch))
    for c in range(ch):
        rows, cols, vals, rhs = [], [], [], []
        k = 0
        for i, j in pairs:
            bx = overlap_boxes(imgs[i].shape, imgs[j].shape, P[j] - P[i])
            if bx is None:
                continue
            (a0, a1, a2, a3), (b0, b1, b2, b3) = bx
            ai = imgs[i][a0:a1, a2:a3] if ch == 1 else imgs[i][a0:a1, a2:a3, c]
            bj = imgs[j][b0:b1, b2:b3] if ch == 1 else imgs[j][b0:b1, b2:b3, c]
            mi, mj = np.median(ai), np.median(bj)
            if mi <= 0 or mj <= 0:
                continue
            rows += [k, k]; cols += [i, j]; vals += [1, -1]; rhs.append(np.log(mj) - np.log(mi)); k += 1
        rows += list([k] * n); cols += list(range(n)); vals += [1.0] * n; rhs.append(0.0); k += 1
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(k, n))
        out[:, c] = np.exp(lsqr(A, np.array(rhs))[0])
    return out


# ------------------------------------------------------------------ rendering

def _inner_dist(h, w):
    y = np.minimum(np.arange(h), h - 1 - np.arange(h))[:, None].astype(np.float32)
    x = np.minimum(np.arange(w), w - 1 - np.arange(w))[None, :].astype(np.float32)
    return np.minimum(y, x) + 1.0


def render(imgs, P, scale=None, tau_px=4.0, gain=None, pin=None, max_mpx=60.0, region=None):
    """imgs: frames (H,W[,3]) float; P (n,2) px. pin: {frame index: mask (H,W) bool} pixels that must come
    from that frame only (objects kept whole). region (x0, y0, x1, y1) canvas px to render only a part.
    -> (mosaic, origin (px of canvas (0,0) in P coordinates), scale, owner map (index of the dominant frame))."""
    n = len(imgs)
    H, W = imgs[0].shape[:2]
    lo = P.min(0)
    hi = P.max(0) + [W, H]
    if region is not None:
        lo, hi = np.maximum(lo, region[:2]), np.minimum(hi, region[2:])
    if scale is None:
        scale = min(1.0, np.sqrt(max_mpx * 1e6 / max(1.0, np.prod(hi - lo))))
    cw, chh = int(np.ceil((hi[0] - lo[0]) * scale)), int(np.ceil((hi[1] - lo[1]) * scale))
    ch = imgs[0].shape[2] if imgs[0].ndim == 3 else 1
    best = np.full((chh, cw), -np.inf, np.float32)
    placed = []
    for i in range(n):
        o = (P[i] - lo) * scale
        x0, y0 = int(np.floor(o[0])), int(np.floor(o[1]))
        fr = o - [x0, y0]
        h, w = int(np.ceil(H * scale)) + 1, int(np.ceil(W * scale)) + 1
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(cw, x0 + w), min(chh, y0 + h)
        if X1 <= X0 or Y1 <= Y0:
            placed.append(None)
            continue
        m = np.float32([[scale, 0, fr[0]], [0, scale, fr[1]]])
        img = imgs[i] * (gain[i] if gain is not None else 1.0)
        warped = cv2.warpAffine(img.astype(np.float32), m, (w, h), flags=cv2.INTER_CUBIC if scale >= 1 else cv2.INTER_AREA, borderValue=0)
        valid = cv2.warpAffine(np.ones((H, W), np.float32), m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 0.999
        d = _inner_dist(h, w) * valid - (~valid) * 1e6
        sl = (slice(Y0, Y1), slice(X0, X1))
        ss = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))
        best[sl] = np.maximum(best[sl], d[ss])
        pm = None
        if pin and i in pin:
            pm = cv2.warpAffine(pin[i].astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR) > 0.5
        placed.append((sl, ss, warped, d, pm))
    acc = np.zeros((chh, cw, ch), np.float32)
    wsum = np.zeros((chh, cw), np.float32)
    owner = np.full((chh, cw), -1, np.int32)
    wbest = np.zeros((chh, cw), np.float32)
    pinned = np.zeros((chh, cw), bool)
    for i, pl in enumerate(placed):
        if pl is not None and pl[4] is not None:
            sl, ss, _, _, pm = pl
            pinned[sl] |= pm[ss]
    for i, pl in enumerate(placed):
        if pl is None:
            continue
        sl, ss, warped, d, pm = pl
        wgt = np.exp(np.clip((d[ss] - best[sl]) / tau_px, -50, 0)).astype(np.float32) * (d[ss] > -1)
        if pm is not None:
            wgt = np.where(pm[ss], 1e6, wgt)
        notmine = ~pm[ss] if pm is not None else np.ones(wgt.shape, bool)
        wgt = np.where(pinned[sl] & notmine, 0.0, wgt)
        im = warped[ss] if ch > 1 else warped[ss][..., None]
        acc[sl] += im * wgt[..., None]
        wsum[sl] += wgt
        upd = wgt > wbest[sl]
        owner[sl] = np.where(upd, i, owner[sl])
        wbest[sl] = np.maximum(wbest[sl], wgt)
    out = acc / np.maximum(wsum, 1e-12)[..., None]
    return (out if ch > 1 else out[..., 0]), lo, scale, owner


# ------------------------------------------------------------------ two frames: optimal seam

def dp_seam(cost):
    """Minimal top-to-bottom path through cost (h, w), one column per row, steps of at most one column."""
    h, w = cost.shape
    acc = cost.astype(np.float64).copy()
    back = np.zeros((h, w), np.int8)
    for y in range(1, h):
        prev = acc[y - 1]
        cand = np.stack([np.r_[np.inf, prev[:-1]], prev, np.r_[prev[1:], np.inf]])
        k = np.argmin(cand, 0)
        acc[y] += cand[k, np.arange(w)]
        back[y] = k - 1
    path = np.zeros(h, int)
    path[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] + back[y, path[y]]
    return path


def stitch_pair(A, B, t, maskA=None, maskB=None, feather=6, obj_weight=50.0):
    """Two frames, B at t from A -> (picture, seam polyline in picture px, overlap box in picture px).
    The seam is the cheapest path through the overlap: |A - B| plus obj_weight where either frame has an
    object (masks), so it goes round objects through substrate. Feathered over +-feather px."""
    H, W = A.shape[:2]
    ti = np.round(t).astype(int)
    fr = np.asarray(t) - ti
    Bs = cv2.warpAffine(B.astype(np.float32), np.float32([[1, 0, fr[0]], [0, 1, fr[1]]]), (B.shape[1], B.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    lo = np.minimum([0, 0], ti)
    hi = np.maximum([W, H], ti + [B.shape[1], B.shape[0]])
    cw, chh = hi - lo
    ch = A.shape[2] if A.ndim == 3 else 1
    ca = np.zeros((chh, cw, ch), np.float32); va = np.zeros((chh, cw), bool)
    cb = np.zeros((chh, cw, ch), np.float32); vb = np.zeros((chh, cw), bool)
    oa, ob = -lo, ti - lo
    ca[oa[1]:oa[1] + H, oa[0]:oa[0] + W] = A.reshape(H, W, ch); va[oa[1]:oa[1] + H, oa[0]:oa[0] + W] = True
    hb, wb = B.shape[:2]
    cb[ob[1]:ob[1] + hb, ob[0]:ob[0] + wb] = Bs.reshape(hb, wb, ch); vb[ob[1]:ob[1] + hb, ob[0]:ob[0] + wb] = True
    both = va & vb
    ys, xs = np.nonzero(both)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    horizontal = abs(t[0]) * H >= abs(t[1]) * W            # neighbours side by side -> a vertical seam
    diff = np.abs(ca - cb).mean(2)[y0:y1, x0:x1]
    cost = diff / (diff.mean() + 1e-9)
    for m, o in ((maskA, oa), (maskB, ob)):
        if m is not None:
            mm = np.zeros((chh, cw), bool)
            mm[o[1]:o[1] + m.shape[0], o[0]:o[0] + m.shape[1]] = m
            cost = cost + obj_weight * mm[y0:y1, x0:x1]
    c = cost if horizontal else cost.T
    path = dp_seam(c)
    # side: which frame is on the low side of the seam
    a_low = (oa[0] <= ob[0]) if horizontal else (oa[1] <= ob[1])
    L = c.shape[1]
    idx = np.arange(L)[None, :]
    sd = (idx - path[:, None]).astype(np.float32)                  # <0: low side
    wB_local = np.clip(0.5 + sd / (2 * feather), 0, 1) if a_low else np.clip(0.5 - sd / (2 * feather), 0, 1)
    wB_local = wB_local if horizontal else wB_local.T
    wB = np.where(vb & ~va, 1.0, 0.0).astype(np.float32)
    wB[y0:y1, x0:x1] = np.where(both[y0:y1, x0:x1], wB_local, wB[y0:y1, x0:x1])
    out = ca * (1 - wB[..., None]) + cb * wB[..., None]
    seam = np.c_[path + x0, np.arange(len(path)) + y0] if horizontal else np.c_[np.arange(len(path)) + x0, path + y0]
    out = out if ch > 1 else out[..., 0]
    return out, seam, (x0, y0, x1, y1), oa, ob


# ------------------------------------------------------------------ truth from the crosses

def cross_consistency(cross_obs, P, match_px=20.0):
    """cross_obs: [(frame i, (u, v))] crosses found in single frames. Mapped to the canvas by the poses; the same
    cross seen in several frames is grouped. -> groups [(mean canvas point, spread vectors, frames)], rms px of
    the spread (= the seam/registration error measured by the crosses themselves)."""
    pts = np.array([P[i] + np.asarray(q) for i, q in cross_obs]) if cross_obs else np.zeros((0, 2))
    fr = [i for i, _ in cross_obs]
    used = np.zeros(len(pts), bool)
    groups, dev = [], []
    for k in range(len(pts)):
        if used[k]:
            continue
        g = np.flatnonzero((np.linalg.norm(pts - pts[k], axis=1) < match_px) & ~used)
        used[g] = True
        m = pts[g].mean(0)
        if len(g) > 1:
            dev += list(pts[g] - m)
        groups.append((m, pts[g] - m, [fr[i] for i in g]))
    dev = np.array(dev).reshape(-1, 2)
    dof = sum(len(g[2]) - 1 for g in groups if len(g[2]) > 1)
    rms = float(np.sqrt((dev ** 2).sum() / dof)) if dof else float("nan")
    return groups, rms


def seam_cuts(ents_per_frame, P, owner, lo, scale, kinds=("cross", "crystal"), min_frac=0.02):
    """Does a seam cut an object? Each object (from the frame it was found in) is drawn onto the canvas; if the
    owner map (which frame dominates each pixel) has two or more frames inside it, a seam runs through it.
    The same object seen in several frames is counted once. -> list of dicts (frame, id, kind, owners, cut)."""
    Hc, Wc = owner.shape
    out, seen = [], []
    for i, ents in enumerate(ents_per_frame):
        for e in ents:
            if e.kind not in kinds:
                continue
            x0, y0, x1, y1 = e.bbox
            poly = np.asarray(e.poly, float) if e.poly else np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            c = (poly + P[i] - lo) * scale
            ctr = c.mean(0)
            if any(np.linalg.norm(ctr - s) < max(3.0, 2.0 * scale / 0.05) for s in seen):
                continue
            seen.append(ctr)
            bx0, by0 = np.floor(c.min(0)).astype(int)
            bx1, by1 = np.ceil(c.max(0)).astype(int) + 1
            if bx1 <= 0 or by1 <= 0 or bx0 >= Wc or by0 >= Hc:
                continue
            bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, Wc), min(by1, Hc)
            m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
            cv2.fillPoly(m, [np.round((c - [bx0, by0]) * 8).astype(np.int32)], 1, shift=3)
            ow = owner[by0:by1, bx0:bx1][m > 0]
            ow = ow[ow >= 0]
            if len(ow) == 0:
                continue
            u, n = np.unique(ow, return_counts=True)
            fr = {int(a): round(float(b) / len(ow), 3) for a, b in zip(u, n)}
            out.append(dict(frame=i, id=e.id, kind=e.kind, owners=fr, cut=sum(v >= min_frac for v in fr.values()) > 1))
    return out


def pins(ents_per_frame, P, shape, kinds=("cross", "crystal"), grow_px=6, min_margin_px=2, axes=(0, 1)):
    """Objects kept whole: each object (the same one seen in several frames is grouped by its box on the canvas)
    is pinned to the frame where it lies deepest, if it lies whole in any frame (margin to the frame edge
    >= min_margin_px). -> ({frame: mask (H, W) bool} for render(pin=...), objects whole in no frame)."""
    H, W = shape
    obs = []
    for i, ents in enumerate(ents_per_frame):
        for e in ents:
            if e.kind not in kinds:
                continue
            x0, y0, x1, y1 = e.bbox
            mg = min([min(x0, W - x1)] * (0 in axes) + [min(y0, H - y1)] * (1 in axes))
            obs.append((np.array([x0, y0, x1, y1]) + np.r_[P[i], P[i]], i, e, mg))
    used = np.zeros(len(obs), bool)
    out, broken = {}, []
    for k in range(len(obs)):
        if used[k]:
            continue
        g = []
        for j in range(k, len(obs)):
            a, b = obs[k][0], obs[j][0]
            if not used[j] and min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                g.append(j)
                used[j] = True
        best = max(g, key=lambda j: obs[j][3])
        box, i, e, margin = obs[best]
        if margin < min_margin_px:
            broken.append((i, e))
            continue
        m = out.setdefault(i, np.zeros((H, W), np.uint8))
        x0, y0, x1, y1 = e.bbox
        poly = np.asarray(e.poly, float) if e.poly else np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        cv2.fillPoly(m, [np.round(poly * 8).astype(np.int32)], 1, shift=3)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
    return {i: cv2.dilate(m, k) > 0 for i, m in out.items()}, broken
