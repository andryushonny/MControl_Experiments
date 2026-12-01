"""Download everything the experiment needs into the project folder, while the internet is good.
After this, `uv sync --offline` and the notebook work without a network (except mc-server on the LAN).

    uv sync
    uv run python tools/prefetch.py

What it does:
 1. XFeat + LighterGlue code and weights -> third_party/accelerated_features
 2. loads both on the GPU once and matches two pictures (checks torch/CUDA/kornia work offline)
 3. builds the GUI (gui/target/release/mcx-view) if cargo is installed
 4. prints what is where
Python packages (torch CUDA ~2.5 GB, kornia, mcontrol, ...) are already in .venv and in .uv-cache after `uv sync`.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def step(t):
    print(f"\n=== {t}")


def main():
    step("XFeat + LighterGlue")
    from mcx import xfeat_repo
    p = xfeat_repo.ensure()
    w = [p / "weights" / "xfeat.pt", p / "weights" / "xfeat-lighterglue.pt"]
    for f in w:
        print(f"{f.relative_to(ROOT)}: {f.stat().st_size / 1e6:.1f} MB" if f.exists() else f"MISSING {f}")

    step("torch / CUDA / kornia")
    info = xfeat_repo.check()
    print(info)
    if not info["cuda"]:
        print("!! CUDA not available: XFeat will run on the CPU (slow). Check the NVIDIA driver and that torch is the cu126 build.")

    step("XFeat + LighterGlue on two pictures")
    import numpy as np
    import cv2
    from mcx.register import XFeatMatcher
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.random((800, 1100)).astype(np.float32), (0, 0), 3)
    img = (img - img.min()) / (img.max() - img.min())
    A, B = img[:600, :800], img[23:623, 300:1100]
    m = XFeatMatcher()
    r = m.match(A, B)
    print(m, "->", r.summary())
    print("expected t = (300, 23)")

    step("GUI")
    cargo = shutil.which("cargo")
    if cargo:
        subprocess.run([cargo, "build", "--release"], cwd=ROOT / "gui", check=False)
        exe = ROOT / "gui" / "target" / "release" / ("mcx-view.exe" if sys.platform == "win32" else "mcx-view")
        print(exe if exe.exists() else "GUI build failed (see above)")
    else:
        print("cargo not found: install Rust (rustup) to build the GUI, or skip it")

    step("done")
    print("Offline from now on:  uv sync --offline   then   uv run jupyter lab experiments/experiment01.ipynb")


if __name__ == "__main__":
    main()
