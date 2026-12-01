"""Render segmentation-mask overlays for the final-presentation demo slide.

For each development case this runs the reproduced baseline SegResNet, the
regional model and the ET specialist, fuses the ET probabilities exactly as the
evaluated method does (0.5/0.5, threshold 0.5), and writes one PNG per panel:

    <out>/<case>_t1c.png        T1c slice, no overlay
    <out>/<case>_gt.png         ground truth  (WT / TC / ET)
    <out>/<case>_baseline.png   baseline prediction
    <out>/<case>_ours.png       our prediction (fused ET, TC/WT from the regional model)

It also writes <out>/demo_dice.tex with per-case ET Dice macros that the slide
reads, and <out>/demo_cases.json with the same numbers.

Only development (val) scans are used. The sealed test split is never opened.

Usage (on the GPU machine that holds data/BraTS2023-GLI):
    LETR_OFFICIAL_SRC=$PWD/official_src python experiments/render_demo_masks.py
    python experiments/render_demo_masks.py --cases BraTS-GLI-00548-000 --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import evaluate_b16_b9star_b14_ensemble as ev  # noqa: E402
from src.models.segresnet import SegResNet  # noqa: E402
from src.proposed.letr_seg import load_verified_baseline_checkpoint  # noqa: E402
from monai.data import CacheDataset, DataLoader  # noqa: E402

# Representative large case (ET Dice at the stratum median) and the large case
# where fusion helped most, both chosen from per_case_metrics.csv.
DEFAULT_CASES = ("BraTS-GLI-00548-000", "BraTS-GLI-01498-000")
SLOTS = ("A", "B", "C", "D")

# Region colours, drawn nested: WT first, then TC, then ET on top.
COLOURS = {"WT": (0.30, 0.61, 0.91), "TC": (0.95, 0.76, 0.31), "ET": (0.84, 0.15, 0.24)}
ALPHA = 0.55


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES), help="development scan IDs (max 4)")
    parser.add_argument("--out", type=Path, default=PROJECT / "Presentation/assets/demo")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-baseline", action="store_true", help="skip the baseline panel")
    return parser.parse_args()


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    denominator = prediction.sum() + truth.sum()
    return float("nan") if denominator == 0 else float(2 * (prediction & truth).sum() / denominator)


def load_baseline(device: str):
    model = SegResNet(in_channels=4, out_channels=3)
    load_verified_baseline_checkpoint(model)  # path and SHA-256 from src/proposed/letr_seg.py
    return model.to(device).eval()


def pick_slice(truth: np.ndarray) -> int:
    """Axial slice with the largest ground-truth ET area (falls back to WT)."""
    for channel in (0, 2):
        area = truth[channel].sum(axis=(0, 1))
        if area.max() > 0:
            return int(area.argmax())
    return truth.shape[-1] // 2


def crop_box(truth_slice: np.ndarray, brain_slice: np.ndarray, minimum: int = 110, margin: int = 22):
    """Square crop around the tumour (WT) on this slice; whole brain if no tumour."""
    mask = truth_slice[2] if truth_slice[2].any() else brain_slice
    xs, ys = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    half = max(minimum, xs.max() - xs.min() + 2 * margin, ys.max() - ys.min() + 2 * margin) // 2
    height, width = mask.shape
    half = min(half, height // 2, width // 2)
    x0 = int(np.clip(cx - half, 0, height - 2 * half)); y0 = int(np.clip(cy - half, 0, width - 2 * half))
    return slice(x0, x0 + 2 * half), slice(y0, y0 + 2 * half)


def to_display(array: np.ndarray) -> np.ndarray:
    # RAS volume slice (x, y) -> image rows = anterior at top, columns = patient left to right.
    return np.rot90(array)


def save_panel(path: Path, t1c: np.ndarray, regions: dict[str, np.ndarray] | None):
    low, high = np.percentile(t1c[t1c != 0], (1, 99.5)) if (t1c != 0).any() else (t1c.min(), t1c.max())
    grey = np.clip((t1c - low) / max(high - low, 1e-6), 0, 1)
    rgb = np.repeat(to_display(grey)[..., None], 3, axis=2)
    if regions is not None:
        for name in ("WT", "TC", "ET"):
            mask = to_display(regions[name])
            rgb[mask] = (1 - ALPHA) * rgb[mask] + ALPHA * np.array(COLOURS[name])
    figure = plt.figure(figsize=(3, 3), dpi=200)
    axis = figure.add_axes([0, 0, 1, 1]); axis.imshow(rgb, interpolation="nearest"); axis.axis("off")
    figure.savefig(path, dpi=200); plt.close(figure)


def main():
    args = arguments()
    if not 1 <= len(args.cases) <= len(SLOTS):
        raise SystemExit(f"choose between 1 and {len(SLOTS)} cases")
    args.out.mkdir(parents=True, exist_ok=True)

    val_data, _ = ev.b1.load_split("val")  # development split only
    by_id = {item["subject"]: item for item in val_data}
    missing = [case for case in args.cases if case not in by_id]
    if missing:
        raise SystemExit(f"not in the development split: {missing}")

    regional, specialist = ev.models(args.device)
    baseline = None if args.no_baseline else load_baseline(args.device)
    _, transform, _, _ = ev.get_transformations((224, 224, 144))
    loader = DataLoader(CacheDataset([by_id[c] for c in args.cases], transform=transform, cache_rate=1.0,
                                     num_workers=1, progress=False), batch_size=1, shuffle=False)

    results, macros = [], ["% generated by experiments/render_demo_masks.py"]
    with torch.inference_mode():
        for slot, batch in zip(SLOTS, loader):
            case = batch["subject"][0]
            image = batch["image"].to(args.device)
            truth = batch["label"][0].cpu().numpy().astype(bool)          # (ET, TC, WT, x, y, z)

            p_regional = torch.sigmoid(ev.inference(image, args.device, regional))[0].cpu().numpy()
            p_specialist = torch.sigmoid(ev.inference(image, args.device, specialist))[0, 0].cpu().numpy()
            ours = {"ET": (0.5 * p_regional[0] + 0.5 * p_specialist) >= ev.THRESHOLD,
                    "TC": p_regional[1] >= ev.THRESHOLD, "WT": p_regional[2] >= ev.THRESHOLD}
            base = None
            if baseline is not None:
                p_base = torch.sigmoid(ev.inference(image, args.device, baseline))[0].cpu().numpy()
                base = {"ET": p_base[0] >= .5, "TC": p_base[1] >= .5, "WT": p_base[2] >= .5}

            z = pick_slice(truth)
            t1c = image[0, 0, :, :, z].cpu().numpy()                     # channel 0 = T1c
            sx, sy = crop_box(truth[:, :, :, z], t1c != 0)
            cut = lambda volume: volume[:, :, z][sx, sy]
            gt = {"ET": truth[0], "TC": truth[1], "WT": truth[2]}

            save_panel(args.out / f"{case}_t1c.png", t1c[sx, sy], None)
            save_panel(args.out / f"{case}_gt.png", t1c[sx, sy], {k: cut(v) for k, v in gt.items()})
            save_panel(args.out / f"{case}_ours.png", t1c[sx, sy], {k: cut(v) for k, v in ours.items()})
            if base is not None:
                save_panel(args.out / f"{case}_baseline.png", t1c[sx, sy], {k: cut(v) for k, v in base.items()})

            row = {"case": case, "slice_z": z, "ET_voxels": int(truth[0].sum()),
                   "ours_ET_Dice": dice(ours["ET"], truth[0]),
                   "baseline_ET_Dice": dice(base["ET"], truth[0]) if base is not None else None}
            results.append(row)
            macros += [f"\\def\\DemoCase{slot}{{{case}}}",
                       f"\\def\\DemoOurs{slot}{{{row['ours_ET_Dice']:.3f}}}",
                       f"\\def\\DemoBase{slot}{{{row['baseline_ET_Dice']:.3f}}}" if base is not None
                       else f"\\def\\DemoBase{slot}{{--}}"]
            print(json.dumps(row))

    (args.out / "demo_cases.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "demo_dice.tex").write_text("\n".join(macros) + "\n")
    print(f"wrote {len(results)} case(s) to {args.out}")


if __name__ == "__main__":
    main()
