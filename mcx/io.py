"""Sessions on disk: everything a scan produced, so it can be re-stitched without the microscope.

photos/<session>/
    session.json        objective, design, optics snapshot, plan, notes
    calib/              flat.npy, dark.npy (per session copy of the optics used)
    f0000.png           raw sensor (Bayer, 1 channel, lossless, uint8/uint16)  -- the only pixels anything is computed from
    f0000.json          server meta + commanded position, path index, approach direction, time
    f0000.jpg           corrected RGB preview (for eyes and the GUI)
    results/<run>/      poses.json, pairs.json, entities.json, plan.json, mosaic.png, figures
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = Path(os.environ.get("MCX_PHOTOS", ROOT / "photos"))

# Bayer layout (top-left 2x2) -> OpenCV demosaic code to RGB. OpenCV names the pattern by the 2nd row, 2nd-3rd
# column, so its names are shifted against the usual ones; checked in tests/test_core.py.
_CV_BAYER = {"rg": cv2.COLOR_BayerBG2RGB, "gr": cv2.COLOR_BayerGB2RGB,
             "gb": cv2.COLOR_BayerGR2RGB, "bg": cv2.COLOR_BayerRG2RGB}


def demosaic(raw: np.ndarray, fmt: str) -> np.ndarray:
    """raw HxW -> RGB float32 0..1 (full size). fmt: 'bayer_rg8', 'bayer_gr12', 'mono8', ..."""
    full = float(np.iinfo(raw.dtype).max) if raw.dtype.kind == "u" else 1.0
    if fmt.startswith("bayer_"):
        bits = int("".join(c for c in fmt if c.isdigit()) or 8)
        rgb = cv2.cvtColor(raw, _CV_BAYER[fmt[6:8]])
        full = float(2 ** bits - 1) if raw.dtype == np.uint16 else 255.0
    elif raw.ndim == 2:
        rgb = np.repeat(raw[..., None], 3, axis=2)
    else:
        rgb = raw
    return rgb.astype(np.float32) / full


def jdump(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    tmp.replace(path)


def jload(path: Path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


@dataclass
class FrameRec:
    """One saved frame. xy_um: where the stage says it was (commanded, motor-quantised); pose_px: solved later."""
    idx: int
    path: Path
    meta: dict
    xy_um: tuple
    z_um: float = 0.0
    grid: tuple = (0, 0)              # (row, col) in the path, or (k, 0) for a line
    approach: tuple = (1, 1)          # direction the stage came from, per axis (+1: from below)
    tags: dict = field(default_factory=dict)
    _rgb: np.ndarray = field(default=None, repr=False)

    @property
    def fmt(self):
        return self.meta.get("fmt", "mono8")

    def raw(self) -> np.ndarray:
        return cv2.imread(str(self.path), cv2.IMREAD_UNCHANGED)

    def rgb(self, optics=None) -> np.ndarray:
        """Corrected RGB float32 (dark, flat, white balance, distortion) when optics is given; cached."""
        if self._rgb is None or optics is not None:
            img = demosaic(self.raw(), self.fmt)
            if optics is not None:
                img = optics.correct(img)
            self._rgb = img
        return self._rgb

    def grey(self, optics=None) -> np.ndarray:
        """Luminance used for registration: green-weighted, float32."""
        c = self.rgb(optics)
        return (0.25 * c[..., 0] + 0.5 * c[..., 1] + 0.25 * c[..., 2]).astype(np.float32)


class Session:
    """A folder in photos/. Creating one is cheap; open an old one by name to work offline."""

    def __init__(self, name: str | None = None, root: Path = PHOTOS, **info):
        if name is None:
            name = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "calib").mkdir(exist_ok=True)
        self.name = name
        p = self.dir / "session.json"
        self.info = jload(p) if p.exists() else {"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        if info:
            self.info.update(info)
            self.save_info()
        self.frames: list[FrameRec] = []
        self._load_frames()

    # --- info
    def save_info(self):
        jdump(self.info, self.dir / "session.json")

    def __repr__(self):
        return f"<Session {self.name}: {len(self.frames)} frames, {self.info.get('objective', '?')}>"

    # --- frames
    def _load_frames(self):
        self.frames = []
        for j in sorted(self.dir.glob("f[0-9][0-9][0-9][0-9].json")):
            d = jload(j)
            self.frames.append(FrameRec(idx=d["idx"], path=j.with_suffix(".png"), meta=d["meta"],
                                        xy_um=tuple(d["xy_um"]), z_um=d.get("z_um", 0.0), grid=tuple(d.get("grid", (0, 0))),
                                        approach=tuple(d.get("approach", (1, 1))), tags=d.get("tags", {})))

    def add(self, raw: np.ndarray, meta: dict, xy_um, z_um=0.0, grid=(0, 0), approach=(1, 1), preview=None, **tags) -> FrameRec:
        """Store one frame: raw lossless PNG + json; preview (RGB 0..1) as jpg if given."""
        i = len(self.frames)
        stem = self.dir / f"f{i:04d}"
        cv2.imwrite(str(stem.with_suffix(".png")), raw, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if preview is not None:
            save_jpg(stem.with_suffix(".jpg"), preview)
        rec = FrameRec(i, stem.with_suffix(".png"), dict(meta), tuple(map(float, xy_um)), float(z_um), tuple(grid), tuple(approach), tags)
        jdump({"idx": i, "meta": rec.meta, "xy_um": rec.xy_um, "z_um": rec.z_um, "grid": rec.grid,
               "approach": rec.approach, "tags": tags, "t": time.time()}, stem.with_suffix(".json"))
        self.frames.append(rec)
        return rec

    def results(self, run: str = "latest") -> Path:
        d = self.dir / "results" / run
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_xy(self) -> np.ndarray:
        return np.array([f.xy_um for f in self.frames], float)


def sessions(root: Path = PHOTOS) -> list[str]:
    return sorted(p.name for p in Path(root).iterdir() if (p / "session.json").exists()) if Path(root).exists() else []


def save_jpg(path, rgb01, q=90, max_side=None):
    img = np.clip(rgb01 * 255 + 0.5, 0, 255).astype(np.uint8)
    if max_side and max(img.shape[:2]) > max_side:
        k = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def save_png(path, rgb01):
    img = np.clip(rgb01 * 255 + 0.5, 0, 255).astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)


def asdict_np(obj):
    return json.loads(json.dumps(asdict(obj), default=_json_default))
