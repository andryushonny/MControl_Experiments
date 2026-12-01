"""verlab/accelerated_features (XFeat, LighterGlue weights included) in third_party/, cloned on first use.
Needs: torch (CUDA build for the RTX 2050) and kornia (LightGlue)."""
import subprocess
from pathlib import Path

URL = "https://github.com/verlab/accelerated_features"
DEFAULT = Path(__file__).resolve().parents[1] / "third_party" / "accelerated_features"


def ensure(path=None) -> Path:
    p = Path(path) if path else DEFAULT
    if not (p / "modules" / "xfeat.py").exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", URL, str(p)], check=True)
    return p


def check():
    """What the GPU side looks like: torch, CUDA, the card, kornia."""
    import torch
    out = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if out["cuda"]:
        out["gpu"] = torch.cuda.get_device_name(0)
        out["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    try:
        import kornia
        out["kornia"] = kornia.__version__
    except ImportError:
        out["kornia"] = None
    return out
