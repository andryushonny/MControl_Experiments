"""mcx: the test bench for stitching on the real microscope (MControl). Experiments live in experiments/,
frames and results in photos/. Nothing here uses MStitch or MStitchX."""
from . import io, calib, register, detect, lattice, plan, mosaic, viz, bench
from .io import Session, sessions
from .calib import Optics

__all__ = ["io", "calib", "register", "detect", "lattice", "plan", "mosaic", "viz", "bench", "Session", "sessions", "Optics"]
