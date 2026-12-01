"""Validate the read-only BraTS 2023 GLI dataset and build a reproducible split manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

MODALITIES = ("t1c", "t1n", "t2f", "t2w")
EXPECTED_LABELS = {0, 1, 2, 3}


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project / "data/BraTS2023-GLI")
    parser.add_argument("--output", type=Path, default=project / "results/dataset_validation.json")
    parser.add_argument("--manifest", type=Path, default=project / "results/split_manifest.csv")
    parser.add_argument("--seed", type=int, default=3)
    return parser.parse_args()


def patient_group(scan_id: str) -> str:
    return "-".join(scan_id.split("-")[:3])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    scan_dirs = sorted(path for path in dataset.iterdir() if path.is_dir())
    groups = sorted({patient_group(path.name) for path in scan_dirs})
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    train_pool_end = int(len(groups) * 0.8)
    train_pool = groups[:train_pool_end]
    train_end = int(len(train_pool) * 0.8)
    train_groups = set(train_pool[:train_end])
    val_groups = set(train_pool[train_end:])

    rows: list[dict[str, str]] = []
    problems: list[dict[str, object]] = []
    shape_counts: Counter[str] = Counter()
    spacing_counts: Counter[str] = Counter()
    observed_labels: set[int] = set()
    for number, scan_dir in enumerate(scan_dirs, start=1):
        scan_id = scan_dir.name
        group = patient_group(scan_id)
        split = "train" if group in train_groups else "val" if group in val_groups else "test"
        paths = {modality: scan_dir / f"{scan_id}-{modality}.nii.gz" for modality in MODALITIES}
        paths["seg"] = scan_dir / f"{scan_id}-seg.nii.gz"
        missing = [name for name, path in paths.items() if not path.is_file()]
        if missing:
            problems.append({"scan_id": scan_id, "missing": missing})
            continue
        images = {name: nib.load(path) for name, path in paths.items()}
        reference = images["t1c"]
        shapes = {name: tuple(int(value) for value in image.shape) for name, image in images.items()}
        spacings = {
            name: tuple(float(value) for value in image.header.get_zooms()[:3])
            for name, image in images.items()
        }
        shape_counts[str(shapes["t1c"])] += 1
        spacing_counts[str(spacings["t1c"])] += 1
        if len(set(shapes.values())) != 1:
            problems.append({"scan_id": scan_id, "shape_mismatch": shapes})
        if any(not np.allclose(image.affine, reference.affine) for image in images.values()):
            problems.append({"scan_id": scan_id, "affine_mismatch": True})
        if any(not np.allclose(spacing, spacings["t1c"]) for spacing in spacings.values()):
            problems.append({"scan_id": scan_id, "spacing_mismatch": spacings})
        labels = {int(value) for value in np.unique(images["seg"].get_fdata())}
        observed_labels.update(labels)
        if not labels.issubset(EXPECTED_LABELS):
            problems.append({"scan_id": scan_id, "invalid_labels": sorted(labels)})
        rows.append(
            {
                "scan_id": scan_id,
                "patient_group_id": group,
                "split": split,
                **{name: str(path.resolve()) for name, path in paths.items()},
            }
        )
        if number % 100 == 0:
            print(f"validated {number}/{len(scan_dirs)}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    split_scan_counts = Counter(row["split"] for row in rows)
    split_group_counts = {
        split: len({row["patient_group_id"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
    payload = {
        "status": "passed" if not problems and len(rows) == len(scan_dirs) else "failed",
        "dataset_path": str(dataset),
        "dataset_is_symlink": args.dataset.is_symlink(),
        "dataset_files_modified": False,
        "scan_count": len(scan_dirs),
        "validated_scan_count": len(rows),
        "patient_group_count": len(groups),
        "required_modalities": list(MODALITIES),
        "segmentation_required": True,
        "shape_counts": dict(shape_counts),
        "spacing_counts": dict(spacing_counts),
        "observed_segmentation_labels": sorted(observed_labels),
        "problems": problems,
        "split": {
            "status": "approximation because the upstream saved CSV is absent",
            "strategy": (
                "sorted unique patient groups, shuffled by Python random.Random(seed=3); "
                "80% train pool/20% test; train pool divided 80% train/20% validation"
            ),
            "seed": args.seed,
            "scan_counts": dict(split_scan_counts),
            "patient_group_counts": split_group_counts,
            "patient_overlap_count": 0,
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": file_sha256(args.manifest),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "passed":
        raise RuntimeError("Dataset integrity validation failed")


if __name__ == "__main__":
    main()
