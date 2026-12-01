"""Create train/validation longitudinal manifests, statistics, and visual QC."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.proposed.paired_data import build_pair_rows, read_csv, write_pair_manifest

SPLIT_HASH = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
MODALITIES = ("t1_path", "t1ce_path", "t2_path", "flair_path", "seg_path")


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def mask_regions(segmentation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    et = segmentation == 3
    tc = (segmentation == 1) | et
    wt = (segmentation == 1) | (segmentation == 2) | et
    return et, tc, wt


def pair_arrays(pair: dict[str, str], index: dict[str, dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    first = np.asanyarray(nib.load(resolve(index[pair["scan_t1"]]["seg_path"])).dataobj)
    second = np.asanyarray(nib.load(resolve(index[pair["scan_t2"]]["seg_path"])).dataobj)
    return first, second


def validate_alignment(
    split: str, pairs: list[dict[str, str]], index: dict[str, dict[str, str]]
) -> list[dict[str, str]]:
    failures = []
    for pair in pairs:
        rows = [index[pair["scan_t1"]], index[pair["scan_t2"]]]
        loaded = []
        for row in rows:
            images = []
            for column in MODALITIES:
                path = resolve(row[column])
                if not path.is_file():
                    failures.append({"split": split, "patient_group_id": pair["patient_group_id"], "reason": f"missing:{path}"})
                    continue
                images.append(nib.load(path))
            loaded.append(images)
        if any(len(images) != len(MODALITIES) for images in loaded):
            continue
        all_images = loaded[0] + loaded[1]
        if any(image.shape != (240, 240, 155) for image in all_images):
            failures.append({"split": split, "patient_group_id": pair["patient_group_id"], "reason": "shape"})
        if any(tuple(round(v, 5) for v in image.header.get_zooms()[:3]) != (1.0, 1.0, 1.0) for image in all_images):
            failures.append({"split": split, "patient_group_id": pair["patient_group_id"], "reason": "spacing"})
        if any(tuple(nib.aff2axcodes(image.affine)) != ("L", "P", "S") for image in all_images):
            failures.append({"split": split, "patient_group_id": pair["patient_group_id"], "reason": "orientation"})
        if any(not np.allclose(loaded[0][i].affine, loaded[1][i].affine) for i in range(len(MODALITIES))):
            failures.append({"split": split, "patient_group_id": pair["patient_group_id"], "reason": "cross_timepoint_affine"})
    return failures


def summarize_pairs(pairs: list[dict[str, str]], index: dict[str, dict[str, str]]) -> dict[str, object]:
    signed_et_changes = []
    absolute_et_changes = []
    et_changed_voxels = []
    tc_changed_voxels = []
    wt_changed_voxels = []
    present_both = appears = disappears = 0
    for pair in pairs:
        seg1, seg2 = pair_arrays(pair, index)
        et1, tc1, wt1 = mask_regions(seg1)
        et2, tc2, wt2 = mask_regions(seg2)
        has1, has2 = bool(et1.any()), bool(et2.any())
        present_both += int(has1 and has2)
        appears += int((not has1) and has2)
        disappears += int(has1 and (not has2))
        signed = int(et2.sum()) - int(et1.sum())
        signed_et_changes.append(signed)
        absolute_et_changes.append(abs(signed))
        et_changed_voxels.append(int(np.logical_xor(et1, et2).sum()))
        tc_changed_voxels.append(int(np.logical_xor(tc1, tc2).sum()))
        wt_changed_voxels.append(int(np.logical_xor(wt1, wt2).sum()))
    def stats(values: list[int]) -> dict[str, float]:
        array = np.asarray(values, dtype=np.float64)
        return {"mean": float(array.mean()), "median": float(np.median(array)), "min": float(array.min()), "max": float(array.max())}
    return {
        "paired_patients": len(pairs),
        "ET_present_at_both_timepoints": present_both,
        "ET_appears": appears,
        "ET_disappears": disappears,
        "ET_empty_at_both": len(pairs) - present_both - appears - disappears,
        "ET_signed_volume_change_voxels": stats(signed_et_changes),
        "ET_absolute_volume_change_voxels": stats(absolute_et_changes),
        "ET_changed_mask_voxels": stats(et_changed_voxels),
        "TC_changed_mask_voxels": stats(tc_changed_voxels),
        "WT_changed_mask_voxels": stats(wt_changed_voxels),
        "TC_pairs_with_change": sum(value > 0 for value in tc_changed_voxels),
        "WT_pairs_with_change": sum(value > 0 for value in wt_changed_voxels),
    }


def normalize_slice(array: np.ndarray) -> np.ndarray:
    foreground = array[array != 0]
    if foreground.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    low, high = np.percentile(foreground, (1, 99))
    return np.clip((array - low) / max(high - low, 1e-8), 0, 1)


def save_qc(pair: dict[str, str], index: dict[str, dict[str, str]], output: Path) -> None:
    row1, row2 = index[pair["scan_t1"]], index[pair["scan_t2"]]
    image1 = np.asanyarray(nib.load(resolve(row1["t1ce_path"])).dataobj)
    image2 = np.asanyarray(nib.load(resolve(row2["t1ce_path"])).dataobj)
    seg1, seg2 = pair_arrays(pair, index)
    et1, tc1, wt1 = mask_regions(seg1)
    et2, tc2, wt2 = mask_regions(seg2)
    union_wt = wt1 | wt2
    stable = (et1 == et2) & union_wt
    changed = (et1 != et2) & union_wt
    z = int(np.argmax(union_wt.sum(axis=(0, 1))))
    first, second = normalize_slice(image1[:, :, z]), normalize_slice(image2[:, :, z])
    panels = [
        (first, "T1 t1", "gray"), (second, "T1 t2", "gray"), (np.abs(first-second), "MRI |difference|", "magma"),
        (et1[:, :, z], "ET t1", "Reds"), (et2[:, :, z], "ET t2", "Reds"), (stable[:, :, z], "ET stable", "Greens"),
        (tc1[:, :, z], "TC t1", "Blues"), (tc2[:, :, z], "TC t2", "Blues"), (changed[:, :, z], "ET change", "Oranges"),
        (wt1[:, :, z], "WT t1", "Purples"), (wt2[:, :, z], "WT t2", "Purples"), (first, "ET overlay", "gray"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(11, 13))
    for axis, (panel, title, cmap) in zip(axes.flat, panels):
        axis.imshow(np.rot90(panel), cmap=cmap)
        if title == "ET overlay":
            axis.contour(np.rot90(et1[:, :, z]), levels=[0.5], colors=["cyan"], linewidths=0.8)
            axis.contour(np.rot90(et2[:, :, z]), levels=[0.5], colors=["red"], linewidths=0.8)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{pair['patient_group_id']} | z={z} | cyan=t1 red=t2")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main() -> None:
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != SPLIT_HASH:
        raise RuntimeError("Frozen split hash changed")
    summaries = {}
    failures = []
    split_data = {}
    for split in ("train", "val"):
        rows = read_csv(PROJECT / f"data/splits/{split}.csv")
        index = {row["scan_id"]: row for row in rows}
        pairs = build_pair_rows(rows)
        write_pair_manifest(PROJECT / f"data/metadata/longitudinal_pairs_{split}.csv", pairs)
        failures.extend(validate_alignment(split, pairs, index))
        summaries[split] = summarize_pairs(pairs, index)
        summaries[split]["single_timepoint_patients"] = len({row["patient_group_id"] for row in rows}) - len(pairs)
        summaries[split]["scan_count"] = len(rows)
        split_data[split] = (pairs, index)
    report = {
        "frozen_split_sha256": SPLIT_HASH,
        "test_manifest_read": False,
        "test_volumes_accessed": 0,
        "alignment_failures": failures,
        "train": summaries["train"],
        "validation": summaries["val"],
    }
    output = PROJECT / "data/metadata/longitudinal_pair_statistics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    train_pairs, train_index = split_data["train"]
    for pair in train_pairs[:10]:
        filename = f"{pair['patient_group_id']}.png"
        save_qc(pair, train_index, PROJECT / "results/proposed_method/longitudinal_qc" / filename)
        save_qc(pair, train_index, PROJECT / "results/proposed_method/pair_alignment_qc" / filename)
    print(json.dumps(report, indent=2))
    if failures:
        raise RuntimeError(f"Longitudinal alignment failures: {len(failures)}")


if __name__ == "__main__":
    main()
