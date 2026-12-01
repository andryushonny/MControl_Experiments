"""Lithography crosses: the drawings, finding crosses on a picture to a fraction of a pixel, the lattice through them.

Designs (numbers from the drawings themselves, litho/*.zst = every outline of the DWG flattened to polylines):
  Optical 30 x 30, pitch 200 µm: cross arms +-5 µm, 2 µm wide (thick), numbers 6 x 10 µm down-left of the cross.
  E-beam  56 x 56, pitch  90 µm: cross arms +-5 µm, 0.2 µm wide (thin),  small numbers within ~8 µm.
Cross (X, Y), numbered from 1, sits at origin + ((X-1) px, (Y-1) py) in drawing µm (y up).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LITHO = Path(__file__).resolve().parents[1] / "litho"


@dataclass(frozen=True)
class Design:
    key: str
    name: str
    origin: tuple
    pitch: float
    n: int
    arm_um: float          # half length of an arm
    width_um: float        # arm width
    centre_off: tuple = (0.0, 0.0)   # cross centre relative to its lattice point (e-beam crosses: +0.1, +0.1)

    def at(self, X, Y):
        return np.array([self.origin[0] + (X - 1) * self.pitch + self.centre_off[0],
                         self.origin[1] + (Y - 1) * self.pitch + self.centre_off[1]])

    @property
    def keepout(self):
        """Box round a cross that holds the cross and its numbers, relative to the cross (drawing µm, y up)."""
        return _keepout(self.key)


DESIGNS = {
    "opt": Design("opt", "Optical 30 x 30, 200 um (opt_7x7)", (-3372.4, -3364.48), 200.0, 30, 5.0, 2.0),
    "el": Design("el", "E-beam 56 x 56, 90 um (el_lit_mark)", (-2528.144, -2436.398), 90.0, 56, 5.0, 0.2, (0.1, 0.1)),
}


@lru_cache(maxsize=4)
def drawing(key):
    """All closed/open polylines of a drawing: list of (layer, closed, pts (N,2) µm)."""
    import zstandard
    raw = (LITHO / f"{key}.zst").read_bytes()
    text = zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 30).decode()
    out, lay = [], ""
    for line in text.splitlines():
        if line.startswith("L "):
            lay = line[2:].strip()
            continue
        v = line.split()
        if len(v) < 6:
            continue
        out.append((lay, v[0] == "1", np.asarray(v[2:], float).reshape(-1, 2)))
    return out


@lru_cache(maxsize=4)
def _keepout(key):
    d = DESIGNS[key]
    polys = drawing(key)
    c = d.at(10, 10)
    lo, hi = np.array([-d.arm_um, -d.arm_um]), np.array([d.arm_um, d.arm_um])
    for _, _, p in polys:
        m = p.mean(0) - c
        if np.abs(m).max() < d.pitch / 4:
            lo, hi = np.minimum(lo, p.min(0) - c), np.maximum(hi, p.max(0) - c)
    return tuple(lo.tolist()), tuple(hi.tolist())


def render(key, x0, y0, x1, y1, um_per_px, flip_y=True):
    """The drawing in [x0,x1] x [y0,y1] (drawing µm) as a 0/1 uint8 image, row 0 at y1 (image y down)."""
    W = int(np.ceil((x1 - x0) / um_per_px))
    H = int(np.ceil((y1 - y0) / um_per_px))
    img = np.zeros((H, W), np.uint8)
    for _, closed, p in drawing(key):
        if p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1:
            continue
        u = (p[:, 0] - x0) / um_per_px
        v = ((y1 - p[:, 1]) if flip_y else (p[:, 1] - y0)) / um_per_px
        q = np.round(np.c_[u, v] * 8).astype(np.int32)
        if closed:
            cv2.fillPoly(img, [q], 1, lineType=cv2.LINE_AA, shift=3)
        else:
            cv2.polylines(img, [q], False, 1, 1, cv2.LINE_AA, shift=3)
    return img


# ------------------------------------------------------------------ cross detection

def cross_template(arm_px, width_px, pad=None):
    """Anti-aliased cross, 1 on the arms, 0 around: (img, centre)."""
    pad = pad if pad is not None else max(3, int(arm_px * 0.4))
    n = int(np.ceil(2 * arm_px)) + 2 * pad + 1
    c = (n - 1) / 2
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) - c
    hw = width_px / 2
    h = np.clip(hw + 0.5 - np.abs(y), 0, 1) * np.clip(arm_px + 0.5 - np.abs(x), 0, 1)
    v = np.clip(hw + 0.5 - np.abs(x), 0, 1) * np.clip(arm_px + 0.5 - np.abs(y), 0, 1)
    return np.maximum(h, v), c


@dataclass
class Cross:
    u: float
    v: float
    score: float
    polarity: int            # +1 brighter than the substrate, -1 darker
    kind: str = "?"          # thick (optical) / thin (e-beam)
    index: tuple | None = None   # (X, Y) once the lattice is known


def find_crosses(grey, um_per_px, designs=("opt", "el"), thr=0.5, max_n=200, refine=True, arm_work_px=14.0, verify=0.5):
    """Matched filter (normalised cross-correlation) with each design's cross at the frame's scale, both
    polarities, on a copy reduced so an arm is ~arm_work_px long (fast); peaks above thr, an arm apart; each
    candidate verified on the full picture (four arms present, the four corners between them empty) and its
    centre refined to a fraction of a pixel. Returns crosses sorted by score."""
    g = grey.astype(np.float32)
    found = []
    for key in designs:
        d = DESIGNS[key]
        arm, wid = d.arm_um / um_per_px, d.width_um / um_per_px
        if arm < 4:
            continue
        f = min(1.0, arm_work_px / arm)
        hp = g - smooth_bg(g, 2.0 * arm)                          # illumination out, the 10 µm cross stays
        small = cv2.resize(hp, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else hp
        tpl, c = cross_template(arm * f, max(wid * f, 0.7))
        r = cv2.matchTemplate(small, tpl, cv2.TM_CCOEFF_NORMED)
        for pol in (1, -1):
            hpp = hp if pol > 0 else -hp
            for (y, x, sc) in _nms_peaks(pol * r, thr, int(arm * f), max_n):
                u, v = (x + c) / f, (y + c) / f
                q = Cross(u, v, sc, pol, "thick" if key == "opt" else "thin")
                if refine:
                    rr = refine_cross(hpp, u, v, arm, max(wid, 0.7))
                    if rr is None:
                        continue
                    q.u, q.v = rr
                ok, ratio = cross_check(hpp, q.u, q.v, arm, max(wid, 0.7))
                q.score = float(min(sc, ratio))
                if ok and ratio >= verify:
                    found.append(q)
    found.sort(key=lambda q: -q.score)
    keep = []
    for q in found:
        if all(np.hypot(q.u - k.u, q.v - k.v) > 3.0 / um_per_px for k in keep):
            keep.append(q)
    return keep


def smooth_bg(g, sigma):
    """Gaussian blur of a large sigma, done on a reduced copy (fast), back at full size."""
    k = max(1, int(sigma / 4))
    if k == 1:
        return cv2.GaussianBlur(g, (0, 0), sigma)
    small = cv2.resize(g, (max(1, g.shape[1] // k), max(1, g.shape[0] // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)


def cross_check(img, u, v, arm, width):
    """img: the cross positive. Mean over each of the 4 arms (outer 60 %) and over each of the 4 corner squares
    between them (same distance). A cross: every arm well above every corner.
    -> (ok, ratio = (min arm - max corner) / (mean arm - mean corner))."""
    H, W = img.shape
    L = int(arm)
    hw = max(1, int(round(width / 2)))
    a0 = int(0.4 * L)
    ui, vi = int(round(u)), int(round(v))
    if ui - L - 1 < 0 or vi - L - 1 < 0 or ui + L + 1 >= W or vi + L + 1 >= H:
        return False, 0.0
    arms = [img[vi - hw:vi + hw + 1, ui + a0:ui + L].mean(), img[vi - hw:vi + hw + 1, ui - L:ui - a0 + 1].mean(),
            img[vi + a0:vi + L, ui - hw:ui + hw + 1].mean(), img[vi - L:vi - a0 + 1, ui - hw:ui + hw + 1].mean()]
    g = max(hw + 2, int(0.25 * L))
    s = max(2, int(0.35 * L))
    corners = [img[vi + sy * g:vi + sy * (g + s):sy, ui + sx * g:ui + sx * (g + s):sx].mean()
               for sy in (1, -1) for sx in (1, -1)]
    span = np.mean(arms) - np.mean(corners)
    if span <= 0:
        return False, 0.0
    ratio = float((min(arms) - max(corners)) / span)
    return ratio > 0, ratio


def _nms_peaks(r, thr, dist, max_n):
    k = 2 * dist + 1
    mx = cv2.dilate(r, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((r >= mx) & (r >= thr))
    s = r[ys, xs]
    o = np.argsort(-s)[:max_n]
    return [(int(ys[i]), int(xs[i]), float(s[i])) for i in o]


def refine_cross(img, u, v, arm_px, width_px, inner=0.3, iters=2):
    """Sub-pixel centre: each arm's centre line from the background-subtracted centroid of the profile across
    it, averaged along the outer part of the arm (the other arm is not in the way). img: the cross positive."""
    H, W = img.shape
    L = int(arm_px)
    hw = int(np.ceil(1.5 * width_px)) + 3
    a = np.arange(-L, L + 1)
    sel = np.abs(a) > inner * L + width_px
    x = np.arange(-hw, hw + 1, dtype=float)

    edge = np.r_[0:3, len(x) - 3:len(x)]

    def centroid(prof):
        k, c0 = np.polyfit(x[edge], prof[edge], 1)          # background as a line through both edges
        p = np.clip(prof - (k * x + c0), 0, None)
        return float((p * x).sum() / p.sum()) if p.sum() > 0 else 0.0

    for _ in range(iters):
        ui, vi = int(round(u)), int(round(v))
        if ui - L - hw < 0 or vi - L - hw < 0 or ui + L + hw >= W or vi + L + hw >= H:
            return None
        hor = img[vi - hw:vi + hw + 1, ui + a[sel]].astype(np.float64)     # rows across the horizontal arm
        ver = img[vi + a[sel], ui - hw:ui + hw + 1].astype(np.float64)     # columns across the vertical arm
        dy, dx = centroid(hor.mean(1)), centroid(ver.mean(0))
        if abs(dx) > hw or abs(dy) > hw:
            return None
        u, v = ui + dx, vi + dy
    return u, v


# ------------------------------------------------------------------ the lattice

@dataclass
class Lattice:
    """p_px = T + A @ (X, Y): A (2x2) px per lattice step, T px of cross (0, 0) (i.e. X=0,Y=0 extrapolated).
    With the design's pitch L: px per real µm along the lattice = |A col| / L."""
    A: np.ndarray
    T: np.ndarray
    rms_px: float = float("nan")
    n: int = 0
    resid: np.ndarray = field(default=None, repr=False)

    def at(self, X, Y):
        return self.T + self.A @ np.array([X, Y], float)

    def index(self, p):
        return np.linalg.solve(self.A, np.asarray(p, float) - self.T)

    def um_per_px(self, pitch):
        return pitch / np.sqrt(abs(np.linalg.det(self.A)))

    def angle_deg(self):
        return float(np.degrees(np.arctan2(self.A[1, 0], self.A[0, 0])))

    def mirrored(self):
        return bool(np.linalg.det(self.A) < 0)

    def describe(self, pitch=None):
        s = f"lattice: {self.n} crosses, rms {self.rms_px:.3f} px, angle {self.angle_deg():+.4f}°, {'mirrored' if self.mirrored() else 'direct'}"
        if pitch:
            s += f", {self.um_per_px(pitch):.5f} µm/px, |a|/|b| = {np.linalg.norm(self.A[:, 0]) / np.linalg.norm(self.A[:, 1]):.5f}"
        return s


def fit_lattice(pts, idx, square=False):
    """Least squares p = T + A (X, Y) over crosses with known indices. square=True: A = s R (one scale, a turn,
    maybe a mirror) as the drawing's crosses are square."""
    P, I = np.asarray(pts, float), np.asarray(idx, float)
    n = len(P)
    if square:
        mir = 1.0
        if n >= 3:
            Af = fit_lattice(P, I).A
            mir = -1.0 if np.linalg.det(Af) < 0 else 1.0
        # p = T + [[a, -b*m], [b, a*m]] I  ->  linear in (a, b, Tx, Ty)
        X, Y = I[:, 0], I[:, 1]
        G = np.zeros((2 * n, 4))
        G[0::2] = np.c_[X, -mir * Y, np.ones(n), np.zeros(n)]
        G[1::2] = np.c_[Y * mir, X, np.zeros(n), np.ones(n)]
        sol = np.linalg.lstsq(G, P.ravel(), rcond=None)[0]
        a, b = sol[0], sol[1]
        A = np.array([[a, -b * mir], [b, a * mir]])
        T = sol[2:]
    else:
        G = np.c_[I, np.ones(n)]
        sol = np.linalg.lstsq(G, P, rcond=None)[0]
        A, T = sol[:2].T, sol[2]
    r = P - (T + I @ A.T)
    return Lattice(A, T, float(np.sqrt((r ** 2).sum(1).mean())) if n > 2 else 0.0, n, r)


def fit_lattice_robust(pts, idx, square=True, k=3.0, floor_px=1.0):
    """fit_lattice, then crosses off by more than max(k MAD, floor) dropped and refitted (false crosses, numbers
    taken for crosses). -> (Lattice, kept mask)."""
    P, I = np.asarray(pts, float), np.asarray(idx, float)
    keep = np.ones(len(P), bool)
    for _ in range(5):
        L = fit_lattice(P[keep], I[keep], square)
        r = np.linalg.norm(P - (L.T + I @ L.A.T), axis=1)
        lim = max(floor_px, k * 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + np.median(r[keep]))
        new = r <= lim
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return fit_lattice(P[keep], I[keep], square), keep


def lattice_from_two(p1, i1, p2, i2, mirrored=False):
    """Two signed crosses -> a square lattice (turn + one scale; mirror given)."""
    p1, p2, i1, i2 = (np.asarray(v, float) for v in (p1, p2, i1, i2))
    dI, dP = i2 - i1, p2 - p1
    m = -1.0 if mirrored else 1.0
    # dP = [[a, -b m], [b, a m]] dI
    G = np.array([[dI[0], -m * dI[1]], [m * dI[1], dI[0]]])
    a, b = np.linalg.solve(G, dP)
    A = np.array([[a, -b * m], [b, a * m]])
    return Lattice(A, p1 - A @ i1, 0.0, 2)


def assign(crosses_px, lat: Lattice, tol=0.25):
    """Index every found cross by the lattice; keep those within tol of a lattice step from a node."""
    out = []
    for p in crosses_px:
        f = lat.index(p)
        r = np.round(f)
        if np.all(np.abs(f - r) < tol):
            out.append((np.asarray(p, float), r.astype(int)))
    return out


def lattice_auto(pts, pitch_px_guess, tol=0.2):
    """No signed crosses: the basis from neighbour vectors one pitch long (a: the one nearest +u, b: the one
    across it nearest +v); indices relative to the first cross (absolute numbers need a signed cross)."""
    P = np.asarray(pts, float)
    if len(P) < 3:
        return None
    v = (P[None] - P[:, None]).reshape(-1, 2)
    L = np.linalg.norm(v, axis=1)
    k = (L > 0.7 * pitch_px_guess) & (L < 1.3 * pitch_px_guess)
    v, L = v[k], L[k]
    if len(v) < 2:
        return None
    a = v[np.argmax(v[:, 0] / L)]
    cr = (a[0] * v[:, 1] - a[1] * v[:, 0]) / (np.linalg.norm(a) * L)
    across = np.abs(cr) > 0.7
    if not across.any():
        return None
    w = v[across]
    b = w[np.argmax(w[:, 1] / np.linalg.norm(w, axis=1))]
    lat = Lattice(np.c_[a, b], P[0])
    idx = [lat.index(p) for p in P]
    keep = [(p, np.round(i)) for p, i in zip(P, idx) if np.all(np.abs(i - np.round(i)) < tol)]
    if len(keep) < 3:
        return None
    return fit_lattice([q[0] for q in keep], [q[1] for q in keep])


def similarity(src, dst, mirror=False):
    """Least-squares dst = c R src + t (Umeyama), R a turn (mirror=False) or a reflection (mirror=True).
    -> (c, R, t, rms)."""
    S, D_ = np.asarray(src, float), np.asarray(dst, float)
    ms, md = S.mean(0), D_.mean(0)
    X, Y = S - ms, D_ - md
    U, sv, Vt = np.linalg.svd(Y.T @ X)
    s = np.sign(np.linalg.det(U @ Vt)) * (-1.0 if mirror else 1.0)
    R = U @ np.diag([1.0, s]) @ Vt
    c = (sv[0] + s * sv[1]) / max((X ** 2).sum(), 1e-12)
    t = md - c * R @ ms
    r = D_ - (c * S @ R.T + t)
    return c, R, t, float(np.sqrt((r ** 2).sum(1).mean()))


def drawing_likeness(key, draw_to_canvas, canvas_grey, crosses_draw, half_um=22.0, um_px=1.0):
    """How well the drawing (crosses with their asymmetric numbers) matches the picture round the given crosses
    when placed by draw_to_canvas (2x3 affine, drawing µm -> canvas px): mean |NCC| over the crosses."""
    import cv2
    out = []
    H, W = canvas_grey.shape
    A = np.asarray(draw_to_canvas, float)
    for c in crosses_draw:
        x0, y0, x1, y1 = c[0] - half_um, c[1] - half_um, c[0] + half_um, c[1] + half_um
        patch = render(key, x0, y0, x1, y1, um_px).astype(np.float32)
        # patch px (u, v) -> drawing (x0 + u um_px, y1 - v um_px) -> canvas
        P = np.array([[um_px, 0, x0], [0, -um_px, y1]])
        M = A[:, :2] @ P[:, :2]
        b = A[:, :2] @ P[:, 2] + A[:, 2]
        aff = np.c_[M, b].astype(np.float32)
        cc = A[:, :2] @ np.asarray(c, float) + A[:, 2]
        r = int(np.ceil(half_um * np.abs(A[:, :2]).sum(1).max()))
        cx, cy = int(round(cc[0])), int(round(cc[1]))
        if cx - r < 0 or cy - r < 0 or cx + r >= W or cy + r >= H:
            continue
        sh = np.float32([[1, 0, -(cx - r)], [0, 1, -(cy - r)]])
        aff2 = np.vstack([aff, [0, 0, 1]])
        aff2 = (np.vstack([sh, [0, 0, 1]]) @ aff2)[:2].astype(np.float32)
        warped = cv2.warpAffine(patch, aff2, (2 * r + 1, 2 * r + 1), flags=cv2.INTER_LINEAR)
        g = canvas_grey[cy - r:cy + r + 1, cx - r:cx + r + 1]
        a, b_ = warped - warped.mean(), g - g.mean()
        d = np.sqrt((a * a).sum() * (b_ * b_).sum())
        if d > 0:
            out.append(abs(float((a * b_).sum() / d)))
    return float(np.mean(out)) if out else float("nan")
