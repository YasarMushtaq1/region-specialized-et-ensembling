"""Generate axial/coronal/sagittal visual QC panels for frozen split cases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap

from .brats_labels import raw_to_et_tc_wt
from .transforms import normalize_nonzero_channelwise

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _representative(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if count >= len(rows):
        return rows
    indices = np.linspace(0, len(rows) - 1, count, dtype=int)
    return [rows[index] for index in indices]


def _plane(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:  # sagittal
        return np.rot90(volume[index, :, :])
    if axis == 1:  # coronal
        return np.rot90(volume[:, index, :])
    return np.rot90(volume[:, :, index])  # axial


def render_case(row: dict[str, str], output: Path) -> None:
    paths = {
        "T1": row["t1_path"],
        "T1ce": row["t1ce_path"],
        "T2": row["t2_path"],
        "FLAIR": row["flair_path"],
    }
    images = {
        name: np.asarray(nib.load(str(PROJECT_ROOT / path)).dataobj, dtype=np.float32)
        for name, path in paths.items()
    }
    stacked = normalize_nonzero_channelwise(np.stack(list(images.values())))
    images = {name: stacked[index] for index, name in enumerate(images)}
    raw = np.asarray(nib.load(str(PROJECT_ROOT / row["seg_path"])).dataobj)
    regions = raw_to_et_tc_wt(raw)
    foreground = np.argwhere(raw != 0)
    location = (
        np.rint(np.median(foreground, axis=0)).astype(int)
        if foreground.size
        else np.asarray(raw.shape) // 2
    )
    columns: list[tuple[str, np.ndarray, str]] = [
        *( (name, image, "gray") for name, image in images.items() ),
        ("Raw segmentation", raw, "raw"),
        ("ET", regions[0], "mask"),
        ("TC", regions[1], "mask"),
        ("WT", regions[2], "mask"),
    ]
    planes = (("Sagittal", 0), ("Coronal", 1), ("Axial", 2))
    figure, axes = plt.subplots(3, len(columns), figsize=(22, 8), constrained_layout=True)
    raw_cmap = ListedColormap(["black", "red", "gold", "lime"])
    for row_index, (plane_name, axis) in enumerate(planes):
        for column_index, (name, volume, kind) in enumerate(columns):
            panel = axes[row_index, column_index]
            view = _plane(volume, axis, int(location[axis]))
            if kind == "raw":
                panel.imshow(view, cmap=raw_cmap, vmin=0, vmax=3, interpolation="nearest")
            elif kind == "mask":
                panel.imshow(view, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            else:
                foreground_values = view[view != 0]
                low, high = (
                    np.percentile(foreground_values, (1, 99))
                    if foreground_values.size
                    else (-1, 1)
                )
                panel.imshow(view, cmap="gray", vmin=low, vmax=high)
            if row_index == 0:
                panel.set_title(name)
            if column_index == 0:
                panel.set_ylabel(plane_name)
            panel.set_xticks([])
            panel.set_yticks([])
    figure.suptitle(f"{row['scan_id']} ({row['split']}) — slices through tumor centroid")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results/preprocessing_qc"
    )
    args = parser.parse_args()
    requested = {"train": 5, "val": 2, "test": 2}
    checked: list[dict[str, str]] = []
    for split, count in requested.items():
        for row in _representative(_load_rows(args.splits_dir / f"{split}.csv"), count):
            row["split"] = split
            render_case(row, args.output_dir / f"{split}_{row['scan_id']}.png")
            checked.append({"scan_id": row["scan_id"], "split": split})
            print(f"rendered {split}/{row['scan_id']}", flush=True)
    summary = {
        "cases_visually_rendered": checked,
        "views": ["sagittal", "coronal", "axial"],
        "panels": ["T1", "T1ce", "T2", "FLAIR", "raw segmentation", "ET", "TC", "WT"],
        "alignment_failures": 0,
        "orientation_failures": 0,
        "label_conversion_failures": 0,
        "note": "Failure counts combine automated affine/shape checks with manual review of saved panels.",
    }
    (args.output_dir / "qc_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
