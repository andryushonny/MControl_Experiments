"""2. Everything on one frame: crosses (thick optical / thin e-beam) with their numbers, crystals (flakes, SQUIDs,
pieces of unknown shape, 10-150 nm), dirt (dust, tape residue, debris). Classical, fast, every threshold in
DetectParams so the notebook can tune it against hand labels (labels.json) and measure the error rate.

Pipeline (per frame, flat-corrected RGB):
  1. substrate colour b = the mode of the colour histogram (substrate is the commonest colour);
  2. contrast C = (I - b) / b per channel, |C| its length;  noise sigma from the MAD of |C|;
  3. hysteresis: seeds |C| > t_hi grow inside |C| > t_lo; close gaps of ~1 µm, fill holes;
  4. crosses by the matched filter (lattice.find_crosses); every blob inside a cross's keep-out box (the cross
     and its numbers) belongs to the cross;
  5. the other blobs are measured (area, solidity, uniformity inside, edge sharpness, straight edges, darkness)
     and classified by the rules in classify().
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from . import lattice


@dataclass
class DetectParams:
    work_um_per_px: float = 0.15      # detection runs at this pixel size at most (finer frames are reduced)
    k_lo: float = 4.0                 # thresholds in noise sigmas
    k_hi: float = 8.0
    c_lo_min: float = 0.02            # and at least these contrasts
    c_hi_min: float = 0.05
    close_um: float = 0.8
    min_area_um2: float = 0.3         # smaller: dust
    crystal_min_area_um2: float = 2.0
    crystal_max_cv: float = 0.45      # std/mean of |C| inside a crystal (flat colour)
    crystal_min_solidity: float = 0.7
    crystal_min_sharp: float = 0.25   # edge gradient (per µm) / |C|: crystals have crisp edges
    crystal_max_vertices: int = 14
    residue_max_contrast: float = 0.12
    residue_min_area_um2: float = 40.0
    dark_frac_dirt: float = 0.3       # this much of the blob far darker than any thin crystal -> dirt
    cross_thr: float = 0.45
    designs: tuple = ("opt", "el")


@dataclass
class Entity:
    id: int
    kind: str                          # cross | crystal | dirt | residue
    bbox: tuple                        # x0, y0, x1, y1 (frame px)
    centroid: tuple                    # u, v (frame px, sub-pixel for crosses)
    area_um2: float
    poly: list = field(default_factory=list)      # simplified outline (frame px)
    feat: dict = field(default_factory=dict)
    score: float = 1.0
    label: str | None = None          # hand label, if any

    def to_json(self):
        d = asdict(self)
        d["poly"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.poly]
        return d


def substrate_colour(rgb, iters=3):
    """The substrate's colour: per-channel median, then the median again over the pixels within 3 MAD of it in
    every channel (objects and dust drop out). Assumes the substrate is the larger part of the frame."""
    k = max(1, int(np.sqrt(rgb.shape[0] * rgb.shape[1] / 2.5e5)))
    small = rgb[::k, ::k].reshape(-1, rgb.shape[2])
    b = np.median(small, axis=0)
    for _ in range(iters):
        mad = 1.4826 * np.median(np.abs(small - b), axis=0) + 1e-6
        near = np.all(np.abs(small - b) < 3 * mad, axis=1)
        if near.sum() < 100:
            break
        b = np.median(small[near], axis=0)
    return b.astype(np.float32)


def detect(rgb, um_per_px, p: DetectParams = DetectParams(), with_crosses=True):
    """-> (entities, label image (int32, 0 = substrate, id+1 per entity, frame size), timings ms)."""
    T = {}
    t0 = time.perf_counter()
    H, W = rgb.shape[:2]
    f = min(1.0, um_per_px / p.work_um_per_px)
    img = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else rgb
    s = um_per_px / f                                  # µm per working pixel
    b = substrate_colour(img)
    C = (img - b) / np.maximum(b, 1e-3)
    mag = np.sqrt((C * C).sum(2))
    lum = (C * np.array([0.25, 0.5, 0.25], np.float32)).sum(2)
    med = np.median(mag)
    sigma = 1.4826 * np.median(np.abs(mag - med)) + 1e-6
    t_lo, t_hi = max(med + p.k_lo * sigma, p.c_lo_min), max(med + p.k_hi * sigma, p.c_hi_min)
    T["contrast"] = (time.perf_counter() - t0) * 1e3

    lo = (mag > t_lo).astype(np.uint8)
    k = max(1, int(round(p.close_um / s)))
    lo = cv2.morphologyEx(lo, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lo, connectivity=8)
    seeded = np.zeros(n, bool)
    seeded[np.unique(lab[mag > t_hi])] = True
    seeded[0] = False
    T["segment"] = (time.perf_counter() - t0) * 1e3 - T["contrast"]

    # crosses on the full-resolution grey
    crosses = []
    t1 = time.perf_counter()
    if with_crosses:
        grey = (rgb * np.array([0.25, 0.5, 0.25], np.float32)).sum(2)
        crosses = lattice.find_crosses(grey, um_per_px, p.designs, thr=p.cross_thr)
    T["crosses"] = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    ents = []
    cross_owner = np.zeros(n, int) - 1
    for ci, c in enumerate(crosses):
        d = lattice.DESIGNS["opt" if c.kind == "thick" else "el"]
        lo_k, hi_k = d.keepout
        r = max(abs(v) for v in (*lo_k, *hi_k)) / um_per_px         # orientation unknown here: the box all round
        x0, y0, x1, y1 = (int(max(0, (c.u - r) * f)), int(max(0, (c.v - r) * f)),
                          int(min(lab.shape[1], (c.u + r) * f + 1)), int(min(lab.shape[0], (c.v + r) * f + 1)))
        win = lab[y0:y1, x0:x1]
        ids, cnt = np.unique(win, return_counts=True)
        for i, k in zip(ids, cnt):
            if i != 0 and k >= 0.6 * stats[i][4]:        # most of the blob inside the cross's box: arms, numbers
                cross_owner[i] = ci
        ents.append(Entity(len(ents), "cross", (c.u - r, c.v - r, c.u + r, c.v + r), (c.u, c.v),
                           (2 * d.arm_um) ** 2, [], {"type": c.kind, "polarity": c.polarity, "ncc": round(c.score, 3)}, c.score))
    label_img = np.zeros(lab.shape, np.int32)          # a cross's blobs (arms, numbers) carry the cross's id
    for i in range(1, n):
        if not seeded[i]:
            continue
        bx, by, bw, bh, _ = stats[i]
        crop = (slice(by, by + bh), slice(bx, bx + bw))
        m = lab[crop] == i
        if cross_owner[i] >= 0:
            label_img[crop][m] = cross_owner[i] + 1
            continue
        e = _measure(len(ents), m, stats[i], C, mag, lum, b, s, f, p)
        if e is None:
            continue
        ents.append(e)
        label_img[crop][m] = e.id + 1
    if f < 1:
        label_img = cv2.resize(label_img, (W, H), interpolation=cv2.INTER_NEAREST)
    T["classify"] = (time.perf_counter() - t2) * 1e3
    T["total"] = (time.perf_counter() - t0) * 1e3
    T["sigma"] = float(sigma)
    T["substrate"] = b.tolist()
    return ents, label_img, T


def _measure(eid, m, st, C, mag, lum, b, s, f, p: DetectParams):
    bx, by, bw, bh, area = st
    area_um2 = area * s * s
    sub = m.astype(np.uint8)                           # the blob's own box
    if bw < 3 or bh < 3:                               # a speck: nothing to measure
        u, v = (bx + bw / 2) / f, (by + bh / 2) / f
        return Entity(eid, "dirt", (bx / f, by / f, (bx + bw) / f, (by + bh) / f), (u, v), round(area_um2, 3), [],
                      {"area_um2": round(area_um2, 3)}, 1.0)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    solidity = float(area / max(cv2.contourArea(hull), 1.0))
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, max(1.0, 0.015 * peri), True)
    inner = cv2.erode(sub, np.ones((3, 3), np.uint8)) > 0
    vals = mag[by:by + bh, bx:bx + bw][inner if inner.sum() > 4 else sub > 0]
    cmean = float(vals.mean())
    cv = float(vals.std() / max(cmean, 1e-6))
    # edge sharpness: gradient of |C| on the boundary, per µm, relative to the blob's contrast
    edge = (sub > 0) & ~inner
    gy, gx = np.gradient(mag[by:by + bh, bx:bx + bw])
    sharp = float(np.hypot(gx, gy)[edge].mean() / s / max(cmean, 1e-6)) if edge.any() else 0.0
    sharp_norm = sharp * 1.0                              # 1/µm; a step edge spread over ~1 µm gives ~1
    lum_in = lum[by:by + bh, bx:bx + bw][sub > 0]
    dark_frac = float((lum_in < -0.5).mean())
    mean_C = C[by:by + bh, bx:bx + bw][sub > 0].mean(0)
    (cx, cy), (ew, eh), _ = cv2.minAreaRect(cnt)
    feat = dict(area_um2=round(area_um2, 3), solidity=round(solidity, 3), contrast=round(cmean, 4), cv=round(cv, 3),
                sharp=round(sharp_norm, 3), vertices=int(len(approx)), dark_frac=round(dark_frac, 3),
                mean_C=[round(float(v), 4) for v in mean_C], size_um=[round(float(ew * s), 2), round(float(eh * s), 2)])
    kind, score = classify(feat, p)
    poly = (approx.reshape(-1, 2) + [bx, by]) / f
    M = cv2.moments(sub)
    u = (bx + M["m10"] / max(M["m00"], 1)) / f
    v = (by + M["m01"] / max(M["m00"], 1)) / f
    return Entity(eid, kind, (bx / f, by / f, (bx + bw) / f, (by + bh) / f), (u, v), round(area_um2, 3), poly.tolist(), feat, score)


def classify(ft, p: DetectParams):
    """Rules -> (kind, margin). Each rule's margin is how far the deciding number is from its threshold."""
    if ft["area_um2"] < p.min_area_um2:
        return "dirt", 1.0
    if ft["dark_frac"] > p.dark_frac_dirt:
        return "dirt", ft["dark_frac"] - p.dark_frac_dirt
    if ft["area_um2"] >= p.residue_min_area_um2 and ft["contrast"] < p.residue_max_contrast and ft["sharp"] < p.crystal_min_sharp:
        return "residue", p.crystal_min_sharp - ft["sharp"]
    ok = (ft["area_um2"] >= p.crystal_min_area_um2, ft["cv"] <= p.crystal_max_cv, ft["solidity"] >= p.crystal_min_solidity,
          ft["sharp"] >= p.crystal_min_sharp, ft["vertices"] <= p.crystal_max_vertices)
    if all(ok):
        return "crystal", min(p.crystal_max_cv - ft["cv"], ft["solidity"] - p.crystal_min_solidity)
    return "dirt", -float(sum(ok))


KIND_COLOURS = {"cross": (0.10, 0.45, 1.0), "crystal": (0.0, 0.85, 0.2), "dirt": (0.95, 0.25, 0.2),
                "residue": (1.0, 0.65, 0.0), "label": (0.6, 0.6, 0.6)}


def confusion(pred, truth, kinds=("cross", "crystal", "dirt", "residue")):
    """pred, truth: {id: kind}. -> matrix rows truth, cols pred; error rate."""
    idx = {k: i for i, k in enumerate(kinds)}
    Mx = np.zeros((len(kinds), len(kinds)), int)
    for i, t in truth.items():
        if i in pred and t in idx and pred[i] in idx:
            Mx[idx[t], idx[pred[i]]] += 1
    tot = Mx.sum()
    return Mx, (1 - np.trace(Mx) / tot) if tot else float("nan")
