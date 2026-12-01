"""The notebook's helper: one object that knows the objective, the optics, the microscope (online) or only the
saved sessions (offline), and how to shoot or load a named series.

Session names: <YYYYMMDD-HHMMSS>_<objective>_<tag>. Offline, `bench.session(tag)` opens the newest one with that
objective and tag, so every cell of the notebook runs the same way with or without the microscope.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .calib import Optics
from .io import PHOTOS, Session, sessions
from .plan import q_motor

NOMINAL_UM_PER_PX = {"4x": 1.075, "10x": 0.43, "20x": 0.215, "50x": 0.086, "100x": 0.043}


class Bench:
    def __init__(self, objective="10x", design="opt", online=False, host=None, backlash_um=20.0, settle_ms=150,
                 motor_step_um=5.0, stage_err_um=2.5, frame_shape=None):
        self.objective, self.design, self.online = objective, design, online
        self.motor_step, self.stage_err = motor_step_um, stage_err_um
        self.scope = None
        if online:
            from .scope import Scope
            self.scope = Scope(host, backlash_um=backlash_um, settle_ms=settle_ms, motor_step=motor_step_um)
        self.optics = self._load_optics(frame_shape)
        if self.scope:
            self.scope.optics = self.optics
        self._xfm = None
        self._cache = {}

    def __repr__(self):
        return f"<Bench {self.objective} {self.design} {'ONLINE' if self.online else 'offline'}: {self.optics.describe()}>"

    # ---------------------------------------------------------- optics
    @property
    def optics_dir(self) -> Path:
        d = PHOTOS / "_optics" / self.objective
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _load_optics(self, frame_shape):
        p = self.optics_dir / "optics.json"
        if p.exists():
            return Optics.load(p)
        s = NOMINAL_UM_PER_PX.get(self.objective, 1.0)
        shape = frame_shape
        if shape is None and self.scope is not None:
            f = self.scope.m.snap(settle_ms=0)
            shape = f.shape
        return Optics(objective=self.objective, shape=tuple(shape or (1944, 2592)), M=[[1 / s, 0.0], [0.0, 1 / s]],
                      um_per_px=s, scale_source="nominal")

    def save_optics(self):
        self.optics.save(self.optics_dir / "optics.json")
        return self.optics_dir / "optics.json"

    # ---------------------------------------------------------- sessions
    def new_session(self, tag, **info) -> Session:
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{self.objective}_{tag}"
        o = {k: v for k, v in vars(self.optics).items() if not k.startswith("_")}
        o["M"] = np.asarray(self.optics.M).tolist()
        return Session(name, objective=self.objective, design=self.design, tag=tag, optics=o,
                       stage_err_um=self.stage_err, motor_step_um=self.motor_step, **info)

    def session(self, tag, objective=None) -> Session:
        """The newest saved session with this tag (and objective)."""
        obj = objective or self.objective
        names = [n for n in sessions() if n.endswith(f"_{obj}_{tag}")]
        if not names:
            raise FileNotFoundError(f"no session *_{obj}_{tag} in {PHOTOS}")
        return Session(names[-1])

    def shoot_or_load(self, tag, path, approach=(1, 1), **info) -> Session:
        """Online: a new session, the path shot. Offline: the newest session with this tag."""
        if not self.online:
            s = self.session(tag)
            print(f"offline: {s}")
            return s
        s = self.new_session(tag, **info)
        self.scope.run_path(s, path, approach=approach)
        print(s)
        return s

    # ---------------------------------------------------------- pixels
    def imgs(self, s: Session, idx=None):
        key = (s.name, tuple(idx) if idx is not None else None)
        if key not in self._cache:
            self._cache.clear()
            fr = s.frames if idx is None else [s.frames[i] for i in idx]
            self._cache[key] = [f.rgb(self.optics) for f in fr]
        return self._cache[key]

    @property
    def xfm(self):
        """XFeat + LighterGlue on the GPU; None (with the reason printed) when torch/kornia are missing."""
        if self._xfm is None:
            try:
                from .register import XFeatMatcher
                self._xfm = XFeatMatcher()
                print(self._xfm)
            except Exception as e:                       # noqa: BLE001 — the notebook goes on with PC only
                print(f"XFeat unavailable: {type(e).__name__}: {e}")
                self._xfm = False
        return self._xfm or None

    # ---------------------------------------------------------- geometry
    def frame_um(self):
        return self.optics.frame_um()

    def step_for_overlap(self, overlap, axis=0):
        """Stage step for a wanted overlap along an axis, on the motor grid; and the overlap it really gives."""
        ext = self.frame_um()[axis]
        st = float(q_motor(ext * (1 - overlap), self.motor_step))
        return st, 1 - st / ext

    def window_px(self, extra_um=0.0):
        """Search window round the stage prediction: the stage error, backlash residue and some margin."""
        return (3 * self.stage_err + extra_um) / self.optics.um_per_px

    def here(self):
        return self.scope.pos if self.scope else (0.0, 0.0, 0.0)

    # ---------------------------------------------------------- objects in stage µm
    def entity_boxes(self, s: Session, ents_per_frame, P=None, kinds=None, merge_iou=0.2):
        """Objects from single frames -> plan.Box in stage µm (sample coordinates). With solved poses P the
        stitched positions are used, otherwise the stage readings. The same object seen in several frames is
        merged (boxes of one kind overlapping by more than merge_iou)."""
        from .plan import Box
        st = s.stage_xy()
        out = []
        for i, ents in enumerate(ents_per_frame):
            base = st[0] + self.optics.px_to_stage(P[i]) if P is not None else st[i]
            for e in ents:
                if kinds and e.kind not in kinds:
                    continue
                x0, y0, x1, y1 = e.bbox
                c = base + self.optics.px_to_stage(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], float))
                lo, hi = c.min(0), c.max(0)
                out.append(Box(lo[0], lo[1], hi[0], hi[1], e.kind, e.id + 10000 * i))
        merged = []
        for b in sorted(out, key=lambda q: -(q.w * q.h)):
            for k, m in enumerate(merged):
                if m.kind != b.kind:
                    continue
                ix = max(0.0, min(m.x1, b.x1) - max(m.x0, b.x0))
                iy = max(0.0, min(m.y1, b.y1) - max(m.y0, b.y0))
                if ix * iy > merge_iou * min(m.w * m.h, b.w * b.h):
                    merged[k] = Box(min(m.x0, b.x0), min(m.y0, b.y0), max(m.x1, b.x1), max(m.y1, b.y1), m.kind, m.id)
                    break
            else:
                merged.append(b)
        return merged
