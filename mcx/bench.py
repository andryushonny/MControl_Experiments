"""The experiment as a function of a saved session: registration + solve + render + truth metrics, per method.
Runs offline on photos/<session>/, so any later hypothesis is checked on the same frames."""
from __future__ import annotations

import time

import numpy as np

from . import mosaic, lattice
from .calib import Optics
from .io import Session, jdump


def load_imgs(session: Session, optics: Optics, idx=None):
    fr = session.frames if idx is None else [session.frames[i] for i in idx]
    return [f.rgb(optics) for f in fr]


def frame_crosses(imgs, optics: Optics, designs=("opt", "el"), thr=0.5):
    """Crosses in single frames, full resolution: [(frame, (u, v), kind, score)]."""
    out = []
    for i, im in enumerate(imgs):
        g = (im * np.array([0.25, 0.5, 0.25], np.float32)).sum(2)
        for c in lattice.find_crosses(g, optics.um_per_px, designs, thr=thr):
            out.append((i, (c.u, c.v), c.kind, c.score))
    return out


def evaluate(session: Session, optics: Optics, methods=("PC", "XFeat", "hybrid"), xfm=None, window_um=12.0,
             sigma_stage_um=10.0, pairs="all", crosses=None, run="latest", render_scale=0.25):
    """For each method: every overlapping pair registered, the poses solved, crosses checked.
    -> rows (one per method) of numbers, and per-method details (edges, solution) for plots."""
    imgs = load_imgs(session, optics)
    H, W = imgs[0].shape[:2]
    s = session.stage_xy()
    P0 = mosaic.predict(s, optics.M)
    nb = mosaic.neighbours(P0, (H, W), 0.01, sequential_only=(pairs == "sequential"))
    win = window_um / optics.um_per_px
    sig = sigma_stage_um / optics.um_per_px
    if crosses is None:
        crosses = frame_crosses(imgs, optics)
    rows, det = [], {}
    for meth in methods:
        if meth != "PC" and xfm is None:
            continue
        t0 = time.perf_counter()
        edges = mosaic.measure(imgs, nb, P0, meth, xfm, window=win)
        t_reg = time.perf_counter() - t0
        sol = mosaic.solve(len(imgs), edges, P0, sig)
        obs = [(i, q) for i, q, _, _ in crosses]
        groups, rms_cross = mosaic.cross_consistency(obs, sol.P, match_px=5.0 / optics.um_per_px)
        ok = [e for e in edges if e.w > 0]
        dev_stage = np.array([e.t - (P0[e.j] - P0[e.i]) for e in ok]) * optics.um_per_px if ok else np.zeros((0, 2))
        lat_rms, lat_out = float("nan"), 0
        multi = [g[0] for g in groups]
        if len(multi) >= 3:
            for key in ("opt", "el"):
                L = lattice.lattice_auto(multi, lattice.DESIGNS[key].pitch / optics.um_per_px)
                if L is not None and L.n >= 3:
                    asg = lattice.assign(multi, L)
                    Ls, kept = lattice.fit_lattice_robust([p for p, _ in asg], [i for _, i in asg], square=True)
                    lat_rms, lat_out = Ls.rms_px * optics.um_per_px, int((~kept).sum())
                    break
        rows.append(dict(session=session.name, objective=session.info.get("objective"), overlap=session.info.get("overlap"),
                         method=meth, pairs=len(edges), ok=len(ok), ok_frac=len(ok) / max(1, len(edges)),
                         ncc=float(np.median([e.res.ncc for e in ok])) if ok else np.nan,
                         stage_err_um=float(np.sqrt((dev_stage ** 2).sum(1).mean())) if len(dev_stage) else np.nan,
                         solve_rms_px=sol.rms_px, dropped=len(sol.dropped),
                         cross_seam_um=rms_cross * optics.um_per_px if rms_cross == rms_cross else np.nan,
                         cross_seen_twice=sum(1 for g in groups if len(g[2]) > 1),
                         lattice_rms_um=lat_rms, lattice_outliers=lat_out, ms_per_pair=1e3 * t_reg / max(1, len(edges))))
        det[meth] = dict(edges=edges, sol=sol, groups=groups)
        out = session.results(run)
        jdump({"method": meth, "P": sol.P, "stage": s, "um_per_px": optics.um_per_px, "shape": [H, W],
               "frames": [f.path.with_suffix(".jpg").name for f in session.frames],
               "pairs": [{"i": e.i, "j": e.j, "ok": e.w > 0, "t": e.t, "ncc": e.res.ncc, "method": e.res.method, "note": e.res.note} for e in edges]},
              out / f"poses_{meth}.json")
    return rows, det, imgs, P0


def save_entities(session: Session, ents_per_frame, optics: Optics, run="latest", idx=None):
    """Objects of each frame -> results/<run>/entities_fNNNN.json (read by the GUI and kept as a dataset)."""
    out = session.results(run)
    fr = session.frames if idx is None else [session.frames[i] for i in idx]
    for f, ents in zip(fr, ents_per_frame):
        jdump({"frame": f.path.name, "um_per_px": optics.um_per_px, "entities": [e.to_json() for e in ents]},
              out / f"entities_{f.path.stem}.json")
