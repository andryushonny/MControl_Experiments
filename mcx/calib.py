"""0. Prepare: the per-objective optics and how each part of it is measured.

Optics.correct(rgb) = undistort( wb * (rgb - dark) / flat )

Orientation + scale.   P_B - P_A = M (s_B - s_A):  M (2x2, px per stage µm) holds the camera's turn, mirror and
                       the stage's µm -> px. Measured from snaps at known stage moves.
Scale (mandatory).     The crosses' pitch L is the ruler (exact by lithography): lattice basis in px / L = px per
                       real µm. The stage's own µm are then corrected by comparing M with it.
Distortion.            r_d = r_u (1 + k1 rho^2 + k2 rho^4),  rho = r_u / R  (R: half diagonal), about the centre.
                       Measured from one pure translation: inside the overlap every patch must move by the same t;
                       what varies with position is distortion.
Flat field.            per-channel median of frames at different places (objects move, vignetting stays), smoothed.
White balance.         gains that make the substrate (the image's median colour) neutral.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .register import phase_corr, local_shifts


@dataclass
class Optics:
    objective: str = "?"
    shape: tuple = (0, 0)                     # H, W of the frames (full resolution)
    M: list = field(default_factory=lambda: [[1.0, 0.0], [0.0, 1.0]])   # px per stage µm
    um_per_px: float = 1.0                    # real µm per px (from the crosses when known)
    scale_source: str = "nominal"             # nominal | stage | crosses
    stage_scale: float = 1.0                  # real µm per stage µm (crosses vs stage)
    k: tuple = (0.0, 0.0)                     # k1, k2
    center: tuple | None = None               # x, y px (None: frame centre)
    wb: tuple = (1.0, 1.0, 1.0)
    flat_file: str | None = None
    dark_file: str | None = None
    exposure_ms: float | None = None
    gain: float | None = None
    light: int | None = None
    z_plane: tuple | None = None              # z = a x + b y + c  (µm), from focus points
    notes: dict = field(default_factory=dict)
    _flat: np.ndarray = field(default=None, repr=False)
    _dark: np.ndarray = field(default=None, repr=False)
    _maps: tuple = field(default=None, repr=False)

    # --- storage
    def save(self, path):
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        d["M"] = np.asarray(self.M).tolist()
        Path(path).write_text(json.dumps(d, indent=1, default=float))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        o = cls(**d)
        base = Path(path).parent
        if o.flat_file and (base / o.flat_file).exists():
            o._flat = np.load(base / o.flat_file)
        if o.dark_file and (base / o.dark_file).exists():
            o._dark = np.load(base / o.dark_file)
        return o

    def set_flat(self, flat, folder, name="flat.npy"):
        np.save(Path(folder) / name, flat.astype(np.float32))
        self.flat_file, self._flat = name, flat.astype(np.float32)

    def set_dark(self, dark, folder, name="dark.npy"):
        np.save(Path(folder) / name, dark.astype(np.float32))
        self.dark_file, self._dark = name, dark.astype(np.float32)

    # --- geometry
    @property
    def Mi(self):
        return np.linalg.inv(np.asarray(self.M))

    def stage_to_px(self, ds_um):
        """stage displacement (µm, ...x2) -> displacement of the frame origin on the canvas (px)."""
        return np.asarray(ds_um) @ np.asarray(self.M).T

    def px_to_stage(self, dp_px):
        return np.asarray(dp_px) @ self.Mi.T

    def frame_box_um(self):
        """The frame's footprint relative to the stage reading, in stage µm: (lo, hi) per axis."""
        H, W = self.shape
        c = self.px_to_stage(np.array([[0, 0], [W, 0], [0, H], [W, H]], float))
        return c.min(0), c.max(0)

    def frame_um(self):
        lo, hi = self.frame_box_um()
        return hi - lo

    # --- correction
    def correct(self, rgb):
        img = rgb
        if self._dark is not None:
            img = img - self._dark
        if self._flat is not None:
            img = img / np.maximum(self._flat, 1e-3)
        img = img * np.asarray(self.wb, np.float32)
        if any(abs(v) > 0 for v in self.k):
            mx, my = self._remap(img.shape[:2])
            img = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        return img.astype(np.float32)

    def _remap(self, hw):
        if self._maps is None or self._maps[0].shape != hw:
            H, W = hw
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d = distort(np.stack([xx.ravel(), yy.ravel()], 1), self.k, self._ctr(hw)).reshape(H, W, 2)
            self._maps = (d[..., 0].astype(np.float32), d[..., 1].astype(np.float32))
        return self._maps

    def _ctr(self, hw=None):
        H, W = hw or self.shape
        return np.array(self.center if self.center is not None else ((W - 1) / 2, (H - 1) / 2), float)

    def undistort_points(self, p):
        return undistort(np.asarray(p, float), self.k, self._ctr())

    def describe(self):
        M = np.asarray(self.M)
        sx, sy = np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])
        ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
        fw, fh = self.frame_um()
        return (f"{self.objective}: {self.um_per_px:.4f} µm/px ({self.scale_source}), frame {fw:.1f} x {fh:.1f} µm, "
                f"M: |x| {sx:.4f} |y| {sy:.4f} px/µm, angle {ang:+.3f}°, det {'<0 mirrored' if np.linalg.det(M) < 0 else '>0'}, "
                f"stage scale {self.stage_scale:.5f}, k=({self.k[0]:+.2e},{self.k[1]:+.2e}), wb={np.round(self.wb, 3).tolist()}")


# ------------------------------------------------------------------ distortion model

def _rho2(p, c, R):
    d = (p - c) / R
    return (d * d).sum(1, keepdims=True)


def distort(p_u, k, c):
    """undistorted -> distorted pixel coords (the model)."""
    R = np.linalg.norm(c) if np.all(c > 0) else 1.0
    r2 = _rho2(p_u, c, R)
    return c + (p_u - c) * (1 + k[0] * r2 + k[1] * r2 * r2)


def undistort(p_d, k, c, iters=6):
    R = np.linalg.norm(c) if np.all(c > 0) else 1.0
    p = p_d.copy()
    for _ in range(iters):
        r2 = _rho2(p, c, R)
        p = c + (p_d - c) / (1 + k[0] * r2 + k[1] * r2 * r2)
    return p


def fit_distortion(pairs, shape, k2=True):
    """pairs: list of (pa, pb) point arrays from local_shifts on pure translations (one t per pair).
    Solves k1 (k2) and every pair's t: undistort(pa) - undistort(pb) = t.  -> (k, rms_px, per-pair t)."""
    H, W = shape
    c = np.array([(W - 1) / 2, (H - 1) / 2])
    n = len(pairs)

    def res(v):
        k = (v[0], v[1] if k2 else 0.0)
        out = []
        for i, (pa, pb) in enumerate(pairs):
            t = v[2 + 2 * i:4 + 2 * i]
            out.append((undistort(pa, k, c) - undistort(pb, k, c) - t).ravel())
        return np.concatenate(out)

    v0 = np.zeros(2 + 2 * n)
    for i, (pa, pb) in enumerate(pairs):
        v0[2 + 2 * i:4 + 2 * i] = np.median(pa - pb, 0)
    r0 = np.sqrt(np.mean(res(v0) ** 2))
    sol = least_squares(res, v0, loss="soft_l1", f_scale=0.5)
    r = res(sol.x)
    return (sol.x[0], sol.x[1] if k2 else 0.0), float(np.sqrt(np.mean(r ** 2))), float(r0), sol.x[2:].reshape(-1, 2)


def distortion_from_frames(frames_grey, ts, patch=96):
    """frames_grey: list of (A, B), ts: their measured translations -> fit_distortion input."""
    pairs = []
    for (A, B), t in zip(frames_grey, ts):
        pa, pb, q = local_shifts(A, B, t, patch=patch, stride=patch // 2, min_ncc=0.5)
        if len(pa) >= 6:
            pairs.append((pa, pb))
    return pairs


# ------------------------------------------------------------------ orientation and scale from stage moves

def orientation_from_moves(ds_um, t_px):
    """ds_um (N,2) stage moves, t_px (N,2) measured frame shifts. Least squares t = M ds.
    -> M, residuals (px) — their spread is the stage's repeatability in px."""
    S, T = np.asarray(ds_um, float), np.asarray(t_px, float)
    X, *_ = np.linalg.lstsq(S, T, rcond=None)
    M = X.T
    return M, T - S @ M.T


def measure_moves(frames_grey, ds_um, M_guess=None, window=None):
    """Each frame i>0 registered to frame 0. ds_um: stage(i) - stage(0). Without M_guess a full-frame search."""
    A = frames_grey[0]
    out = []
    for B, ds in zip(frames_grey[1:], ds_um[1:]):
        t0 = None if M_guess is None else np.asarray(M_guess) @ np.asarray(ds)
        out.append(phase_corr(A, B, t0=t0, window=window))
    return out


# ------------------------------------------------------------------ flat field, white balance

def flat_from_stack(rgbs, sigma_frac=0.02):
    """rgbs: frames (H,W,3, 0..1) of a clean area at different places. Per-channel median, smoothed, mean 1."""
    st = np.median(np.stack(rgbs, 0), axis=0)
    H, W = st.shape[:2]
    s = max(3, int(sigma_frac * max(H, W)))
    flat = np.dstack([cv2.GaussianBlur(st[..., c], (0, 0), s) for c in range(st.shape[2])])
    return (flat / flat.reshape(-1, flat.shape[2]).mean(0)).astype(np.float32)


def wb_gains(rgb, q=(25, 75)):
    """Gains making the substrate neutral: the median colour of the pixels between the q-percentiles of
    brightness (objects and dust excluded), normalised to green."""
    lum = rgb.mean(2)
    lo, hi = np.percentile(lum, q)
    m = (lum >= lo) & (lum <= hi)
    med = np.median(rgb[m], axis=0)
    return tuple((med[1] / np.maximum(med, 1e-6)).tolist())


def exposure_stats(raw):
    """For the exposure loop: 99.9th percentile / full scale, fraction of saturated pixels."""
    full = float(np.iinfo(raw.dtype).max)
    return float(np.percentile(raw, 99.9) / full), float((raw >= full).mean())


# ------------------------------------------------------------------ focus

def sharpness(grey, frac=0.25):
    """Tenengrad (mean squared Sobel) over the most detailed `frac` of 64-px blocks: sparse objects dominate."""
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    g = gx * gx + gy * gy
    H, W = g.shape
    b = 64
    blocks = g[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).mean((1, 3)).ravel()
    k = max(1, int(len(blocks) * frac))
    return float(np.sort(blocks)[-k:].mean())


def focus_peak(z, s):
    """Sub-step peak of a focus curve: a parabola through the top 3 points (in log, i.e. a Gaussian)."""
    z, s = np.asarray(z, float), np.asarray(s, float)
    i = int(np.argmax(s))
    if i == 0 or i == len(s) - 1:
        return float(z[i])
    a, b, c = np.log(s[i - 1:i + 2])
    den = a - 2 * b + c
    return float(z[i] + (0.5 * (a - c) / den if den < 0 else 0.0) * (z[i + 1] - z[i]))


def fit_plane(pts):
    """focus points (x, y, z) -> (a, b, c) of z = a x + b y + c."""
    p = np.asarray(pts, float)
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    return tuple(np.linalg.lstsq(A, p[:, 2], rcond=None)[0].tolist())
