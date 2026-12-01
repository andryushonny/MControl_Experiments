"""Code checks (sign conventions, geometry), not experiments: made-up pictures with known shifts."""
import numpy as np
import cv2
import pytest

from mcx import register, lattice, plan, mosaic, calib, detect
from mcx.io import demosaic


def scene(h=900, w=1400, seed=0):
    """Drawing crosses + blobs + faint texture, grey 0..1."""
    rng = np.random.default_rng(seed)
    d = lattice.DESIGNS["el"]
    c = d.at(20, 20)
    img = lattice.render("el", c[0] - 10, c[1] - 10, c[0] - 10 + w * 0.1, c[1] - 10 + h * 0.1, 0.1).astype(np.float32)[:h, :w]
    img = 0.5 + 0.3 * img
    for _ in range(40):
        cv2.ellipse(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), (int(rng.integers(5, 40)), int(rng.integers(5, 30))),
                    float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.3, 0.8)), -1)
    img += cv2.GaussianBlur(rng.normal(0, 0.05, img.shape).astype(np.float32), (0, 0), 2)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def cut(S, x, y, h=500, w=700):
    """frame whose origin is at (x, y) of the scene, sub-pixel."""
    m = np.float32([[1, 0, -x], [0, 1, -y]])
    return cv2.warpAffine(S, m, (w, h), flags=cv2.INTER_CUBIC) + np.random.default_rng(int(x * 7 + y)).normal(0, 0.003, (h, w)).astype(np.float32)


def test_phase_corr_sign_and_subpixel():
    S = scene()
    A, B = cut(S, 10, 20), cut(S, 10 + 490.37, 20 + 3.71)
    r = register.phase_corr(A, B, t0=np.array([500.0, 0.0]), window=40)
    assert r.ok and np.allclose(r.t, [490.37, 3.71], atol=0.15), r.summary()
    r2 = register.phase_corr(A, B)
    assert r2.ok and np.allclose(r2.t, [490.37, 3.71], atol=0.15), r2.summary()


def test_translation_ransac():
    rng = np.random.default_rng(1)
    d = np.r_[rng.normal([100, -3], 0.3, (200, 2)), rng.uniform(-300, 300, (150, 2))]
    t, inl = register.translation_ransac(d)
    assert np.allclose(t, [100, -3], atol=0.1) and inl[:200].mean() > 0.95


def test_demosaic_layouts():
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 100, 30
    for pat, (r, b) in {"rg": ((0, 0), (1, 1)), "bg": ((1, 1), (0, 0)), "gr": ((0, 1), (1, 0)), "gb": ((1, 0), (0, 1))}.items():
        raw = np.full((8, 8), 100, np.uint8)
        raw[r[0]::2, r[1]::2] = 200
        raw[b[0]::2, b[1]::2] = 30
        out = demosaic(raw, f"bayer_{pat}8") * 255
        assert np.allclose(out[3, 3], [200, 100, 30], atol=2), (pat, out[3, 3])


def test_crosses_on_the_drawing():
    um = 0.1
    d = lattice.DESIGNS["opt"]
    c = d.at(5, 5)
    img = lattice.render("opt", c[0] - 30, c[1] - 30, c[0] + 230, c[1] + 30, um).astype(np.float32)
    img = cv2.GaussianBlur(0.4 + 0.4 * img, (0, 0), 1.5) + np.random.default_rng(0).normal(0, 0.01, img.shape).astype(np.float32)
    cr = lattice.find_crosses(img, um, ("opt",), thr=0.5)
    pts = sorted([(q.u, q.v) for q in cr if q.kind == "thick"])
    assert len(pts) == 2
    # cross (5,5) at 30 µm from the left, 30 µm from the top; (6,5) 200 µm to the right
    assert np.allclose(pts[0], (300, 300), atol=0.1), pts
    assert np.allclose(pts[1][0] - pts[0][0], 2000, atol=0.1)


def test_lattice_two_and_fit():
    A = np.array([[100.0, -2.0], [2.0, 100.0]])
    T = np.array([50.0, 60.0])
    idx = [(i, j) for i in range(4) for j in range(3)]
    pts = [T + A @ np.array(k) for k in idx]
    L2 = lattice.lattice_from_two(pts[0], idx[0], pts[-1], idx[-1])
    assert np.allclose(L2.A, A, atol=1e-6)
    L = lattice.fit_lattice(pts, idx, square=True)
    assert L.rms_px < 1e-6 and abs(L.um_per_px(200) - 200 / np.hypot(100, 2)) < 1e-9


def test_plan_axis_keeps_buffers_clear():
    forbid = plan.merge([(k * 90 - 12, k * 90 + 12) for k in range(-2, 40)])
    p = plan.plan_axis(0, 2000, 111.0, 6.0, forbid, (), o_min=0.1, o_max=0.6)
    assert p is not None
    for x in p.pos:
        assert not plan._hits(forbid, x, x + 6)[0] and not plan._hits(forbid, x + 105, x + 111)[0]
    assert p.pos[0] <= 0 and p.pos[-1] + 111 >= 2000 and np.all(p.overlaps >= 0.1 - 1e-9)


def test_solve_and_render_line():
    S = scene(900, 3000)
    xs = [0, 600.4, 1199.2, 1801.7]
    imgs = [cut(S, x, 30 + 0.5 * k, 500, 700) for k, x in enumerate(xs)]
    P0 = np.array([[k * 600.0, 0] for k in range(4)])
    edges = mosaic.measure(imgs, mosaic.neighbours(P0, (500, 700)), P0, "PC", window=20)
    sol = mosaic.solve(4, edges, P0, 1000.0)
    true = np.array([[x, 30 + 0.5 * k] for k, x in enumerate(xs)])
    true -= true[0]
    assert np.allclose(sol.P - sol.P[0], true, atol=0.2), sol.P
    mos, lo, sc, owner = mosaic.render(imgs, sol.P - sol.P[0], scale=1.0)
    ref = S[30:530, 0:2500]
    k = min(mos.shape[1], 2400)
    assert np.abs(mos[5:495, 10:k] - ref[5:495, 10:k]).mean() < 0.01


def test_stitch_pair_seam():
    S = scene()
    A, B = cut(S, 0, 0), cut(S, 500.0, 2.0)
    out, seam, box, oa, ob = mosaic.stitch_pair(A, B, np.array([500.0, 2.0]))
    assert out.shape == (502, 1200) and len(seam) > 0


def test_distortion_fit():
    S = scene(1200, 1800)
    k = (0.02, -0.005)
    H, W = 500, 700
    c = np.array([(W - 1) / 2, (H - 1) / 2])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # distorted frame: pixel q shows the scene at undistort(q)
    und = calib.undistort(np.c_[xx.ravel(), yy.ravel()], k, c).reshape(H, W, 2).astype(np.float32)
    def dcut(x, y):
        return cv2.remap(S, und[..., 0] + x, und[..., 1] + y, cv2.INTER_CUBIC)
    pairs = []
    for (dx, dy) in ((350, 0), (0, 250), (300, 200)):
        A, B = dcut(100, 100), dcut(100 + dx, 100 + dy)
        pa, pb, q = register.local_shifts(A, B, np.array([dx, dy], float), patch=64, stride=32, min_ncc=0.5)
        pairs.append((pa, pb))
    kk, rms, rms0, ts = calib.fit_distortion(pairs, (H, W))
    assert abs(kk[0] - k[0]) < 0.005 and rms < rms0
