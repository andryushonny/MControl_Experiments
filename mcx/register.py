"""Registration of two overlapping frames: how far B's origin lies from A's origin, in pixels.

Convention everywhere:  t = (tx, ty)  with  A(q + t) = B(q),  i.e.  P_B - P_A = t  (x right, y down).
A pair is measured three ways:
  * phase correlation, the MIST way (PCIAM): several peaks of the phase-correlation matrix, each read four ways
    (the FFT wraps), each candidate scored by NCC of the overlap, the stage prior as a window;
  * XFeat + LighterGlue: keypoint matches, a 1-point RANSAC for the translation (the stage only translates);
  * hybrid: XFeat finds the right peak (robust to repeated patterns and big errors), phase correlation refines it
    over the whole overlap (sub-pixel, uses every pixel, not only the keypoints).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

_HANN = {}


def hann(h, w, alpha=1.0):
    """Tukey window (alpha = tapered fraction; 1 = Hann)."""
    if (h, w, alpha) not in _HANN:
        from scipy.signal.windows import tukey
        _HANN[(h, w, alpha)] = np.outer(tukey(h, alpha), tukey(w, alpha)).astype(np.float32)
    return _HANN[(h, w, alpha)]


@dataclass
class PairResult:
    t: np.ndarray | None              # (tx, ty) px, B origin in A; None: failed
    method: str
    ncc: float = float("nan")         # NCC of the overlap at t
    score: float = float("nan")       # PC: peak height over the surface's spread; XFeat: inlier count
    n_matches: int = 0
    n_inliers: int = 0
    ms: float = 0.0
    prior: np.ndarray | None = None   # t predicted by the stage
    kpA: np.ndarray | None = field(default=None, repr=False)   # matches (N,2) in A / B pixels
    kpB: np.ndarray | None = field(default=None, repr=False)
    inl: np.ndarray | None = field(default=None, repr=False)
    rot_deg: float = float("nan")     # similarity fit of the inliers: should be 0
    scale: float = float("nan")       # and 1
    note: str = ""

    @property
    def ok(self):
        return self.t is not None

    def summary(self):
        if not self.ok:
            return f"{self.method:8s} FAILED {self.note}"
        d = "" if self.prior is None else f" vs stage {np.round(self.t - self.prior, 2)}"
        return (f"{self.method:8s} t=({self.t[0]:9.2f},{self.t[1]:9.2f}) px  NCC={self.ncc:.3f}  score={self.score:.1f}"
                f"  inl={self.n_inliers}/{self.n_matches}  {self.ms:6.1f} ms{d}")


# ------------------------------------------------------------------ overlap geometry

def overlap_boxes(shape_a, shape_b, t):
    """Integer t -> (A box, B box) as (y0, y1, x0, x1) of the common area, or None."""
    ha, wa = shape_a[:2]
    hb, wb = shape_b[:2]
    tx, ty = int(round(t[0])), int(round(t[1]))
    x0, x1 = max(0, tx), min(wa, tx + wb)
    y0, y1 = max(0, ty), min(ha, ty + hb)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return (y0, y1, x0, x1), (y0 - ty, y1 - ty, x0 - tx, x1 - tx)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def overlap_ncc(A, B, t):
    bx = overlap_boxes(A.shape, B.shape, t)
    if bx is None:
        return -1.0
    (a0, a1, a2, a3), (b0, b1, b2, b3) = bx
    return ncc(A[a0:a1, a2:a3], B[b0:b1, b2:b3])


def shift_image(img, t):
    """Sub-pixel shift: out(q) = img(q - t)."""
    import cv2
    m = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ phase correlation

def xpower(a, b, alpha=1.0):
    """Normalised cross-power spectrum of the windowed images (alpha: Tukey taper, 1 = Hann)."""
    a = (a - a.mean()) * hann(*a.shape, alpha)
    b = (b - b.mean()) * hann(*b.shape, alpha)
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    return F / (np.abs(F) + 1e-12)


def pcm(a, b):
    """Phase-correlation surface; its peak lies at t (mod size) for A(q + t) = B(q)."""
    return np.fft.ifft2(xpower(a, b)).real


def _upsampled_dft(data, size, up, offsets):
    for n, ax_off in zip(data.shape[::-1], offsets[::-1]):
        k = (np.arange(size) - ax_off)[:, None] * np.fft.fftfreq(n, up)
        data = np.tensordot(np.exp(-2j * np.pi * k), data, axes=(1, -1))
    return data


def upsample_peak(R, shift_yx, up=50, region=1.5):
    """Sub-pixel peak by a matrix DFT of the cross-power spectrum round the integer peak
    (Guizar-Sicairos et al. 2008), accurate to ~1/up px."""
    size = int(np.ceil(region * up))
    c = np.trunc(size / 2.0)
    shift = np.asarray(shift_yx, float)
    cc = _upsampled_dft(R.conj(), size, up, c - shift * up).conj()
    m = np.unravel_index(np.argmax(np.abs(cc)), cc.shape)
    return shift + (np.array(m, float) - c) / up


def _peaks(r, k, excl=3):
    r = r.copy()
    h, w = r.shape
    out = []
    for _ in range(k):
        i = int(np.argmax(r))
        y, x = divmod(i, w)
        out.append((y, x, float(r[y, x])))
        r[max(0, y - excl):y + excl + 1, max(0, x - excl):x + excl + 1] = -np.inf
        # the surface wraps: clear the wrapped neighbourhood too
        if y < excl: r[h - excl + y:, max(0, x - excl):x + excl + 1] = -np.inf
        if x < excl: r[max(0, y - excl):y + excl + 1, w - excl + x:] = -np.inf
    return out


def _sub1(c_m, c_0, c_p):
    """Gaussian (log-parabola) peak offset from three samples."""
    a, b, c = (np.log(max(v, 1e-9)) for v in (c_m, c_0, c_p))
    den = a - 2 * b + c
    return 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _subpix(r, y, x):
    h, w = r.shape
    rr = r - r.min()
    dy = _sub1(rr[(y - 1) % h, x], rr[y, x], rr[(y + 1) % h, x])
    dx = _sub1(rr[y, (x - 1) % w], rr[y, x], rr[y, (x + 1) % w])
    return dx, dy


def _crops(A, B, t0, margin):
    """Same-size crops of A and B around their predicted overlap, B's crop offset by round(t0)."""
    ti = np.round(t0).astype(int)
    ha, wa = A.shape
    hb, wb = B.shape
    x0, x1 = max(0, ti[0]) - margin, min(wa, ti[0] + wb) + margin
    y0, y1 = max(0, ti[1]) - margin, min(ha, ti[1] + hb) + margin
    x0, y0 = max(x0, 0, ti[0]), max(y0, 0, ti[1])
    x1, y1 = min(x1, wa, ti[0] + wb), min(y1, ha, ti[1] + hb)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return A[y0:y1, x0:x1], B[y0 - ti[1]:y1 - ti[1], x0 - ti[0]:x1 - ti[0]], ti


def phase_corr(A, B, t0=None, window=None, n_peaks=8, min_overlap=0.02, method="PC"):
    """MIST-style PCIAM. t0: stage prediction (px); window: |t - t0| allowed per axis (px), None: anything.
    With t0 the PC runs on the predicted overlap only (faster, and the substrate outside does not dilute it)."""
    t_start = time.perf_counter()
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    if t0 is not None:
        c = _crops(A, B, t0, int(window or 0))
        if c is None:
            return PairResult(None, method, prior=t0, note="no overlap predicted")
        a, b, base = c
        lim = window
    else:
        a, b, base, lim = A, B, np.zeros(2, int), None
    R = xpower(a, b, 1.0 if t0 is not None else 0.1)   # whole frames: the overlap is at their edges, keep it
    r = np.fft.ifft2(R).real
    h, w = r.shape
    spread = float(r.std()) + 1e-12
    best = None
    for (py, px, v) in _peaks(r, n_peaks):
        for tx in (px, px - w):
            for ty in (py, py - h):
                if lim is not None and (abs(tx) > lim or abs(ty) > lim):
                    continue
                full = base + np.array([tx, ty])
                bx = overlap_boxes(A.shape, B.shape, full)
                if bx is None:
                    continue
                (a0, a1, a2, a3), _ = bx
                if (a1 - a0) * (a3 - a2) < min_overlap * A.size:
                    continue
                q = overlap_ncc(A, B, full)
                if best is None or q > best[0]:
                    best = (q, tx, ty, py, px, v)
    if best is None:
        return PairResult(None, method, prior=t0, ms=(time.perf_counter() - t_start) * 1e3, note="no candidate in window")
    q, tx, ty, py, px, v = best
    ti, q = climb_ncc(A, B, base + np.array([tx, ty], float), q, lim=None if lim is None else (base, lim))
    t = refine_subpixel(A, B, ti)
    return PairResult(t, method, ncc=q, score=v / spread, prior=t0, ms=(time.perf_counter() - t_start) * 1e3)


def climb_ncc(A, B, t, q=None, lim=None, max_steps=20):
    """Integer hill climb on the overlap NCC from t (8 neighbours) — the phase-correlation peak can sit a few
    px off the true one when the overlap is thin; Lucas-Kanade then only has to cover a fraction of a pixel."""
    t = np.round(np.asarray(t, float))
    q = overlap_ncc(A, B, t) if q is None else q
    for _ in range(max_steps):
        best = (q, t)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                tt = t + [dx, dy]
                if lim is not None and np.any(np.abs(tt - lim[0]) > lim[1] + 1):
                    continue
                qq = overlap_ncc(A, B, tt)
                if qq > best[0]:
                    best = (qq, tt)
        if best[1] is t:
            break
        q, t = best
    return t, q


def refine_subpixel(A, B, t, iters=20, blur=0.8, tol=1e-3, max_move=2.0):
    """Sub-pixel t by Gauss-Newton (Lucas-Kanade) on the whole overlap: minimise
    sum (A(q + t) - g B(q) - o)^2 over t, gain g and offset o. Phase correlation whitens the spectrum, so its
    sub-pixel peak is pulled by noise and interpolation (0.1-0.5 px); this uses every pixel at its true weight.
    If it wanders more than max_move px from the start (nothing to lock on), the start is returned."""
    import cv2
    t_in = np.asarray(t, float).copy()
    t = t_in.copy()
    Ab = cv2.GaussianBlur(A, (0, 0), blur) if blur else A
    Bb = cv2.GaussianBlur(B, (0, 0), blur) if blur else B
    g, o = 1.0, 0.0
    ti = None
    for _ in range(iters):
        if ti is None or np.abs(t - ti).max() > 1.0:     # (re)cut the overlap round the current t
            ti = np.round(t)
            bx = overlap_boxes(A.shape, B.shape, ti)
            m = 3                                        # keep away from the overlap border (B is resampled)
            if bx is None or bx[0][1] - bx[0][0] <= 2 * m + 4 or bx[0][3] - bx[0][2] <= 2 * m + 4:
                return t_in
            (a0, a1, a2, a3), (b0, b1, b2, b3) = bx
            a = Ab[a0 + m:a1 - m, a2 + m:a3 - m].astype(np.float64)
            yy, xx = np.mgrid[b0 + m:b1 - m, b2 + m:b3 - m].astype(np.float32)
        d = t - ti                                      # A(q + t) = B(q)  ->  a(p) = B(p - t) for p in A
        bq = cv2.remap(Bb, xx - np.float32(d[0]), yy - np.float32(d[1]), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float64)
        gy, gx = np.gradient(bq)
        r = a - (g * bq + o)
        # d/dt of g*B(p - t) = -g*grad B
        J = np.stack([-g * gx.ravel(), -g * gy.ravel(), bq.ravel(), np.ones(bq.size)], 1)
        delta = np.linalg.solve(J.T @ J + 1e-9 * np.eye(4), J.T @ r.ravel())
        t[:2] += delta[:2]
        g += delta[2]
        o += delta[3]
        if np.abs(t - t_in).max() > max_move or not np.all(np.isfinite(t)):
            return t_in
        if np.abs(delta[:2]).max() < tol:
            break
    return t


def refine_ncc(A, B, t, radius=2, step=0.25):
    """Polish t by maximising the overlap NCC over a small sub-pixel grid (shifting B); slow, exact."""
    best = (overlap_ncc(A, B, t), t)
    bx = overlap_boxes(A.shape, B.shape, t)
    if bx is None:
        return t, best[0]
    (a0, a1, a2, a3), (b0, b1, b2, b3) = bx
    pad = int(np.ceil(radius)) + 2
    a = A[a0 + pad:a1 - pad, a2 + pad:a3 - pad]
    ti = np.round(t)
    for dy in np.arange(-radius, radius + 1e-9, step):
        for dx in np.arange(-radius, radius + 1e-9, step):
            tt = t + np.array([dx, dy])
            fr = tt - ti                                    # B moved by the fractional part
            sb = shift_image(B, -fr)                        # sb(q) = B(q + fr)
            b = sb[b0 + pad:b1 - pad, b2 + pad:b3 - pad]
            q = ncc(a, b)
            if q > best[0]:
                best = (q, tt)
    return best[1], best[0]


# ------------------------------------------------------------------ local shifts (distortion, seam quality)

def local_shifts(A, B, t, patch=128, stride=128, min_ncc=0.6, window=6):
    """Inside the overlap at t, each patch of A registered to B on its own.
    Returns pa (N,2) patch centres in A, pb (N,2) the same points in B, q (N,) NCC.
    With no distortion pb = pa - t everywhere; the pattern of (pa - pb - t) is the distortion."""
    bx = overlap_boxes(A.shape, B.shape, t)
    if bx is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    (a0, a1, a2, a3), _ = bx
    pa, pb, qs = [], [], []
    for y in range(a0, a1 - patch + 1, stride):
        for x in range(a2, a3 - patch + 1, stride):
            a = A[y:y + patch, x:x + patch]
            if a.std() < 1e-3:
                continue
            ctr = np.array([x + patch / 2, y + patch / 2])
            bq = ctr - t                                   # where that point should be in B
            x0, y0 = int(round(bq[0] - patch / 2)), int(round(bq[1] - patch / 2))
            if x0 < 0 or y0 < 0 or x0 + patch > B.shape[1] or y0 + patch > B.shape[0]:
                continue
            b = B[y0:y0 + patch, x0:x0 + patch]
            res = phase_corr(a, b, t0=np.zeros(2), window=window, n_peaks=3, min_overlap=0.3)
            if res.ok and res.ncc >= min_ncc:
                # a(q + r) = b(q): point ctr in A is (ctr - x)  in patch a -> in b at (ctr - x) - r
                pb.append(np.array([x0, y0]) + (ctr - np.array([x, y])) - res.t)
                pa.append(ctr)
                qs.append(res.ncc)
    return np.array(pa).reshape(-1, 2), np.array(pb).reshape(-1, 2), np.array(qs)


# ------------------------------------------------------------------ XFeat + LighterGlue

def translation_ransac(d, thr=1.5, max_cand=600, seed=0):
    """d (N,2) = kpA - kpB per match. 1-point RANSAC for a pure translation. -> (t, inlier mask)."""
    n = len(d)
    if n == 0:
        return None, np.zeros(0, bool)
    rng = np.random.default_rng(seed)
    cand = d if n <= max_cand else d[rng.choice(n, max_cand, replace=False)]
    cnt = (np.linalg.norm(d[None, :, :] - cand[:, None, :], axis=2) < thr).sum(1)
    t = cand[int(np.argmax(cnt))]
    for _ in range(3):
        inl = np.linalg.norm(d - t, axis=1) < thr
        t = np.median(d[inl], axis=0)
    inl = np.linalg.norm(d - t, axis=1) < thr
    return d[inl].mean(0), inl


class XFeatMatcher:
    """XFeat keypoints + LighterGlue matcher (verlab/accelerated_features), on CUDA when there is one.
    The repo is cloned once into third_party/ (weights are inside it); after that everything works offline."""

    def __init__(self, top_k=4096, detection_threshold=0.02, min_conf=0.1, matcher="lighterglue", repo=None):
        import sys
        from . import xfeat_repo
        path = xfeat_repo.ensure(repo)
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        import torch
        from modules.xfeat import XFeat
        self.torch = torch
        self.xf = XFeat(weights=str(path / "weights" / "xfeat.pt"), top_k=top_k, detection_threshold=detection_threshold)
        self.dev = self.xf.dev
        self.min_conf = min_conf
        self.matcher = matcher
        self.top_k = top_k

    def __repr__(self):
        return f"<XFeat+{self.matcher} on {self.dev}, top_k={self.top_k}>"

    def _features(self, img):
        x = np.clip(img, 0, 1).astype(np.float32)
        x = self.torch.from_numpy(x[None, None] if x.ndim == 2 else x.transpose(2, 0, 1)[None]).to(self.dev)
        f = self.xf.detectAndCompute(x)[0]
        f["image_size"] = (img.shape[1], img.shape[0])
        return f

    def match(self, A, B, t0=None, window=None, thr=1.5, method="XFeat"):
        """A, B: grey (or RGB) 0..1. With t0 only the predicted overlap (+window) of each frame is described."""
        t_start = time.perf_counter()
        offA, offB = np.zeros(2), np.zeros(2)
        a, b = A, B
        if t0 is not None:
            ti = np.round(t0).astype(int)
            ha, wa = A.shape[:2]
            hb, wb = B.shape[:2]
            x0, x1 = max(0, ti[0]), min(wa, ti[0] + wb)          # predicted overlap, A's pixels
            y0, y1 = max(0, ti[1]), min(ha, ti[1] + hb)
            if x1 - x0 < 8 or y1 - y0 < 8:
                return PairResult(None, method, prior=t0, note="no overlap predicted")
            m = int(window or 0) + 32
            ax0, ax1, ay0, ay1 = max(0, x0 - m), min(wa, x1 + m), max(0, y0 - m), min(ha, y1 + m)
            bx0, bx1 = max(0, x0 - ti[0] - m), min(wb, x1 - ti[0] + m)
            by0, by1 = max(0, y0 - ti[1] - m), min(hb, y1 - ti[1] + m)
            a, b = A[ay0:ay1, ax0:ax1], B[by0:by1, bx0:bx1]
            offA, offB = np.array([ax0, ay0]), np.array([bx0, by0])
        fa, fb = self._features(a), self._features(b)
        if len(fa["keypoints"]) < 3 or len(fb["keypoints"]) < 3:
            return PairResult(None, method, prior=t0, ms=(time.perf_counter() - t_start) * 1e3, note="too few keypoints")
        if self.matcher == "lighterglue":
            ka, kb, _ = self.xf.match_lighterglue(fa, fb, min_conf=self.min_conf)
        else:
            i0, i1 = self.xf.match(fa["descriptors"], fb["descriptors"], min_cossim=0.82)
            ka, kb = fa["keypoints"][i0].cpu().numpy(), fb["keypoints"][i1].cpu().numpy()
        ka, kb = ka + offA, kb + offB
        d = ka - kb
        keep = np.ones(len(d), bool) if t0 is None or window is None else np.all(np.abs(d - t0) <= window + thr, axis=1)
        t, inl_k = translation_ransac(d[keep], thr)
        inl = np.zeros(len(d), bool)
        inl[np.flatnonzero(keep)[inl_k]] = True
        ms = (time.perf_counter() - t_start) * 1e3
        if t is None or inl.sum() < 4:
            return PairResult(None, method, prior=t0, n_matches=len(d), n_inliers=int(inl.sum()), kpA=ka, kpB=kb, inl=inl, ms=ms, note="too few inliers")
        rot, sc = _similarity(kb[inl], ka[inl])
        return PairResult(t, method, ncc=overlap_ncc(_grey(A), _grey(B), t), score=float(inl.sum()), n_matches=len(d),
                          n_inliers=int(inl.sum()), ms=ms, prior=t0, kpA=ka, kpB=kb, inl=inl, rot_deg=rot, scale=sc)


def _grey(x):
    return x if x.ndim == 2 else (0.25 * x[..., 0] + 0.5 * x[..., 1] + 0.25 * x[..., 2])


def _similarity(src, dst):
    import cv2
    if len(src) < 3:
        return float("nan"), float("nan")
    m, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    if m is None:
        return float("nan"), float("nan")
    return float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))), float(np.hypot(m[0, 0], m[1, 0]))


# ------------------------------------------------------------------ hybrid

def hybrid(A, B, xfm: XFeatMatcher | None, t0=None, window=None, tol=3.0):
    """XFeat picks the translation (robust), phase correlation refines it inside +-tol px over the whole overlap.
    Falls back to whichever of the two worked; if both did and disagree by more than tol, the higher NCC wins."""
    t_start = time.perf_counter()
    gA, gB = _grey(A), _grey(B)
    rx = xfm.match(A, B, t0, window) if xfm is not None else PairResult(None, "XFeat", note="no XFeat")
    if rx.ok:
        rp = phase_corr(gA, gB, t0=rx.t, window=tol, method="PC|XF")
        if rp.ok and np.all(np.abs(rp.t - rx.t) <= tol):
            out = PairResult(rp.t, "hybrid", ncc=rp.ncc, score=rp.score, n_matches=rx.n_matches, n_inliers=rx.n_inliers,
                             prior=t0, kpA=rx.kpA, kpB=rx.kpB, inl=rx.inl, rot_deg=rx.rot_deg, scale=rx.scale, note="XF->PC")
        else:
            out = PairResult(rx.t, "hybrid", ncc=rx.ncc, score=rx.score, n_matches=rx.n_matches, n_inliers=rx.n_inliers,
                             prior=t0, kpA=rx.kpA, kpB=rx.kpB, inl=rx.inl, rot_deg=rx.rot_deg, scale=rx.scale, note="XF only")
    else:
        rp = phase_corr(gA, gB, t0=t0, window=window)
        out = PairResult(rp.t, "hybrid", ncc=rp.ncc, score=rp.score, prior=t0, note="PC only (" + rx.note + ")")
    out.ms = (time.perf_counter() - t_start) * 1e3
    return out


def register(A, B, method, xfm=None, t0=None, window=None):
    """One entry point: method in {'PC', 'XFeat', 'hybrid'}."""
    if method == "PC":
        return phase_corr(_grey(A), _grey(B), t0, window)
    if method == "XFeat":
        return xfm.match(A, B, t0, window)
    if method == "hybrid":
        return hybrid(A, B, xfm, t0, window)
    raise ValueError(method)
