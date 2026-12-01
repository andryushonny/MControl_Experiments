# MControl_Experiments

A test bench for stitching on the **real** ATR8300 microscope through [MControl](https://github.com/andryushonny/MControl).
It does not use MStitch or MStitchX. The library is in `mcx/`, the experiments are in `experiments/`, and every frame and result goes to `photos/`.

## Layout

| Path | What |
|---|---|
| `experiments/experiment01.ipynb` | Experiment 01: stitching along a row. §0 Prepare, §1 pair, §2 objects, §3 silent framing, §4 chain, §5 distances, §6 Г, §7 П, §8 Draft → map → drawing → overlap map → Quality, §9 overlaps × objectives, §10 summary |
| `mcx/scope.py` | The microscope: backlash-free approach, frames saved with their coordinates, plus the Prepare steps (exposure, flat field, white balance, focus sweep, orientation frames) |
| `mcx/calib.py` | Optics: `M` (stage µm → px: rotation, mirror, scale), distortion k1/k2, flat/dark, white balance, the focus plane |
| `mcx/register.py` | Phase correlation in the MIST/PCIAM style (peaks × 4 readings × NCC, stage window, NCC hill climb, sub-pixel by Lucas–Kanade), XFeat + LighterGlue (1-point translation RANSAC), and the hybrid of the two |
| `mcx/detect.py` | Crosses (thick optical / thin e-beam), crystals, dirt and tape residue on one frame; hand labels and a confusion matrix |
| `mcx/lattice.py` | The drawings (`litho/*.zst`: the DWG flattened to polylines), sub-pixel cross centres, the lattice, the drawing fit (incl. mirror check by the numbers) |
| `mcx/plan.py` | Frame placement with clear buffer bands (shortest path on the 5 µm motor grid), overlap maps, paths: line, Г, П |
| `mcx/mosaic.py` | Global least squares (pairs + weak stage prior + optional cross anchors), gains, rendering with seams that go round objects, the optimal seam for a pair, truth metrics from the crosses |
| `mcx/bench.py` | One function that evaluates a saved session for every method |
| `gui/` | `mcx-view` (Rust, egui): a session with frames at stage positions or stitched poses, pairs, objects and the overlap map |
| `photos/` | Sessions: `<time>_<objective>_<tag>/` with `fNNNN.png` (raw Bayer, lossless), `fNNNN.json` (stage position, camera, approach), `fNNNN.jpg` (corrected preview), `session.json` (an optics snapshot), and `results/<run>/`. Also `_optics/<objective>/` and `_matrix/matrix.csv` |
| `tests/` | Checks of the code only (sign conventions, sub-pixel accuracy, Bayer layouts, cross centres, planner), run on made-up pictures |

## Running it

```
uv sync                                   # torch from the CUDA 12.6 index (RTX 2050), kornia, mcontrol from git
uv run jupyter lab experiments/experiment01.ipynb
```
**Everything in advance (bad internet at the microscope):**
```
uv sync                                   # .venv + every wheel in .uv-cache/ (torch CUDA ~2.5 GB)
uv run python tools/prefetch.py           # XFeat + LighterGlue weights into third_party/, GPU check, GUI build
```
After that the network is needed only for mc-server: `uv sync --offline`, the notebook and the GUI all work offline.

In the notebook:
- `ONLINE = True` shoots on the microscope (mc-server must be running).
- `ONLINE = False` opens the newest saved session with the same tag, so any hypothesis can be checked later on the same real frames.
- Change the objective → set `OBJECTIVE` → rerun §0 and §9. The matrix collects all objectives in `photos/_matrix/matrix.csv`.

GUI:
```
cd gui && cargo run --release -- ../photos
```

Tests: `uv run pytest`.

## Conventions

Stage `s` is in µm. Frame pixels are `(u, v)`, with `u` to the right and `v` down. A frame sits on the canvas at `P_i`, and a pair is `t = P_j − P_i`, meaning `A(q + t) = B(q)`. The calibration is `P_j − P_i = M (s_j − s_i)`.

Cross designs come from the drawings: Optical 30×30 at a 200 µm pitch (arms ±5 µm, 2 µm wide), and E-beam 56×56 at a 90 µm pitch (arms ±5 µm, 0.2 µm wide).

## Contact

zergomora.kz@gmail.com
