"""The real microscope through MControl (mcontrol.Microscope), plus the Prepare steps that need it.

Every frame is taken the same way: the stage first goes `backlash_um` short of the target on each axis (from
below, or from the side given by `approach`), then to the target, waits until still, and the first frame exposed
after that is saved with where it was taken. Targets are on the motor grid (5 µm).
"""
from __future__ import annotations

import time

import numpy as np

from . import calib
from .calib import Optics
from .io import Session, demosaic
from .plan import q_motor


class Scope:
    def __init__(self, host=None, name="mcx-experiment01", backlash_um=20.0, settle_ms=150, motor_step=5.0, codec="lossless"):
        from mcontrol import Microscope
        self.m = Microscope(host, name=name, codec=codec)
        self.backlash = backlash_um
        self.settle_ms = settle_ms
        self.step = motor_step
        self.optics: Optics | None = None

    def __repr__(self):
        return f"<Scope {self.m!r} backlash {self.backlash} µm, settle {self.settle_ms} ms>"

    def close(self):
        self.m.close()

    @property
    def pos(self):
        return self.m.stage.position

    def z_at(self, x, y):
        if self.optics is not None and self.optics.z_plane is not None:
            a, b, c = self.optics.z_plane
            return a * x + b * y + c
        return None

    def snap_at(self, x, y, z=None, approach=(1, 1)):
        x, y = (float(v) for v in q_motor([x, y], self.step))
        z = self.z_at(x, y) if z is None else z
        with self.m.block():
            self.m.goto(x - approach[0] * self.backlash, y - approach[1] * self.backlash, z)
            f = self.m.snap(x=x, y=y, z=z, settle_ms=self.settle_ms)
        return f

    def capture(self, session: Session, x, y, z=None, grid=(0, 0), approach=(1, 1), preview=True, **tags):
        f = self.snap_at(x, y, z, approach)
        raw = f.raw()
        pv = None
        if preview:
            rgb = demosaic(raw, f.fmt)
            pv = self.optics.correct(rgb) if self.optics is not None else rgb
        meta = dict(f.meta)
        meta["commanded_um"] = [x, y, z]
        return session.add(raw, meta, f.xyz_um[:2], f.xyz_um[2], grid, approach, preview=pv, **tags)

    def run_path(self, session: Session, path, approach=(1, 1), progress=True, **tags):
        """path: [(row, col, x, y)] stage µm (frame stage positions). Returns the FrameRecs in order."""
        out = []
        t0 = time.time()
        for k, (r, c, x, y) in enumerate(path):
            out.append(self.capture(session, x, y, grid=(r, c), approach=approach, step=k, **tags))
            if progress:
                el = time.time() - t0
                print(f"\r{k + 1}/{len(path)}  {el:5.0f} s  (~{el / (k + 1) * (len(path) - k - 1):4.0f} s left)", end="")
        if progress:
            print()
        session.info.setdefault("paths", []).append({"path": [list(map(float, p)) for p in path], "approach": approach, "tags": tags})
        session.save_info()
        return out

    # ---------------------------------------------------------- 0. Prepare
    def set_exposure(self, target=0.85, sat_max=2e-4, iters=8, ms0=None, ms_min=0.05, ms_max=150.0, light=3):
        """Manual exposure so that the 99.9th percentile sits at `target` of full scale with almost nothing
        saturated: multiplicative steps, at most `iters` snaps. Returns [(ms, p99.9, saturated)].
        Never above ms_max: mc-server waits only 200 ms for a frame (CameraGetImageBuffer), a longer exposure
        gives E503 "SDK code -12" (time-out) on every frame. A frame still dark at ms_max -> more light, not time."""
        cam = self.m.camera
        if not self.m.light.level:                      # mc-server starts, and falls back to its safe state, with the light off
            print(f"light was off: switching it on, level {light}")
            self.m.light.level = light
            time.sleep(0.5)
        cam.auto_exposure(False)
        ms = float(np.clip(ms0 or cam.exposure_ms or 20.0, ms_min, ms_max))
        hist = []
        for _ in range(iters):
            cam.exposure_ms = ms
            time.sleep(0.05 + ms / 1000)
            p, sat = calib.exposure_stats(self.m.snap(settle_ms=0).raw())
            hist.append((ms, p, sat))
            if sat > sat_max:
                ms = max(ms_min, ms * 0.6)
                continue
            k = target / max(p, 1e-3)
            if abs(k - 1) < 0.03:
                break
            new = float(np.clip(ms * np.clip(k, 0.3, 3.0), ms_min, ms_max))
            if new == ms == ms_max:
                print(f"!! at {ms_max} ms the frame is still dark (p99.9 = {p:.2f}): raise the light level, not the exposure")
                break
            ms = new
        cam.exposure_ms = ms
        return hist

    def white_balance(self, optics: Optics, server_too=False):
        """Software gains (kept in Optics, raw frames untouched); optionally the camera's own one-shot WB too."""
        if server_too:
            self.m.camera.white_balance()
            time.sleep(0.3)
        f = self.m.snap(settle_ms=0)
        rgb = demosaic(f.raw(), f.fmt)
        if optics._flat is not None:
            rgb = rgb / np.maximum(optics._flat, 1e-3)
        optics.wb = calib.wb_gains(rgb)
        return optics.wb

    def flat_field(self, session: Session, n=16, spread_um=None, with_dark=True):
        """n frames on a clean area round the current place (each at least a third of a frame from the others),
        the per-channel median -> flat; with_dark: 4 frames with the light off -> dark."""
        x0, y0, _ = self.pos
        fw = self.optics.frame_um() if self.optics is not None else np.array([300.0, 200.0])
        spread = spread_um or 1.5 * float(max(fw))
        rng = np.random.default_rng(0)
        pts = []
        while len(pts) < n:
            p = rng.uniform(-spread, spread, 2)
            if all(np.max(np.abs(p - q) / fw) > 0.34 for q in pts):
                pts.append(p)
        rgbs = []
        for p in pts:
            rec = self.capture(session, x0 + p[0], y0 + p[1], step="flat", preview=False)
            rgbs.append(demosaic(rec.raw(), rec.fmt))
        flat = calib.flat_from_stack(rgbs)
        dark = None
        if with_dark:
            lvl = self.m.light.level
            self.m.light.level = 0
            time.sleep(0.5)
            dark = np.mean([demosaic(self.m.snap(settle_ms=0).raw(), rec.fmt) for _ in range(4)], axis=0)
            self.m.light.level = lvl
            time.sleep(0.5)
        self.m.goto(x0, y0)
        return flat, dark

    def focus_sweep(self, half_range_um=20.0, step_um=2.0, x=None, y=None):
        """z from below to above (backlash-free), Tenengrad at each, Gaussian peak; ends at the peak, from below."""
        px, py, pz = self.pos
        x, y = (px if x is None else x), (py if y is None else y)
        zs = pz + np.arange(-half_range_um, half_range_um + 1e-9, step_um)
        self.m.goto(x, y, zs[0] - 10)
        s = []
        for z in zs:
            f = self.m.snap(z=float(z), settle_ms=self.settle_ms)
            s.append(calib.sharpness(demosaic(f.raw(), f.fmt)[..., 1]))
        zb = calib.focus_peak(zs, s)
        self.m.goto(x, y, zb - 10)
        self.m.goto(x, y, zb)
        return zb, zs, np.array(s)

    def orientation_frames(self, session: Session, d_um, reps=1):
        """Frames at the start and at +-d along each axis (all approached the same way). -> recs, stage moves."""
        x0, y0, _ = self.pos
        offs = [(0, 0)] + [(sx * d_um, 0) for sx in (1, -1)] + [(0, sy * d_um) for sy in (1, -1)] + [(d_um, d_um)]
        recs = []
        for _ in range(reps):
            for o in offs:
                recs.append(self.capture(session, x0 + o[0], y0 + o[1], step="orientation"))
        s = np.array([r.xy_um for r in recs])
        return recs, s - s[0]
