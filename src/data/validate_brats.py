"""Validate BraTS 2023 GLI, write a canonical index, and freeze grouped splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np

from .transforms import normalize_nonzero_channelwise

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_RE = re.compile(r"^(BraTS-GLI-(?P<patient>[0-9]{5}))-(?P<timepoint>[0-9]{3})$")
SUFFIXES = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f", "seg": "seg"}
EXPECTED_LABELS = {0, 1, 2, 3}
RAW_COLUMNS = [
    "scan_id",
    "patient_group_id",
    "timepoint",
    "t1_path",
    "t1ce_path",
    "t2_path",
    "flair_path",
    "seg_path",
    "shape_x",
    "shape_y",
    "shape_z",
    "spacing_x",
    "spacing_y",
    "spacing_z",
    "orientation",
    "segmentation_labels",
]
SPLIT_COLUMNS = [
    "scan_id",
    "patient_group_id",
    "timepoint",
    "t1_path",
    "t1ce_path",
    "t2_path",
    "flair_path",
    "seg_path",
    "split",
]
ERROR_COLUMNS = ["scan_id", "error_type", "details"]


def parse_case_id(scan_id: str) -> tuple[str, str]:
    match = CASE_RE.fullmatch(scan_id)
    if not match:
        raise ValueError(f"malformed BraTS scan ID: {scan_id}")
    return f"BraTS-GLI-{match.group('patient')}", match.group("timepoint")


def discover_case_directories(dataset_root: Path) -> tuple[list[Path], list[dict[str, str]]]:
    cases: list[Path] = []
    errors: list[dict[str, str]] = []
    for path in sorted(item for item in dataset_root.iterdir() if item.is_dir()):
        if CASE_RE.fullmatch(path.name):
            cases.append(path)
        else:
            errors.append(
                {"scan_id": path.name, "error_type": "malformed_id", "details": str(path)}
            )
    return cases, errors


def match_case_files(case_dir: Path) -> tuple[dict[str, Path], list[dict[str, str]]]:
    paths: dict[str, Path] = {}
    errors: list[dict[str, str]] = []
    for logical_name, suffix in SUFFIXES.items():
        matches = sorted(case_dir.glob(f"*-{suffix}.nii.gz"))
        exact = case_dir / f"{case_dir.name}-{suffix}.nii.gz"
        if len(matches) > 1:
            errors.append(
                {
                    "scan_id": case_dir.name,
                    "error_type": "duplicate_modality",
                    "details": json.dumps({logical_name: [str(path) for path in matches]}),
                }
            )
        if not exact.is_file():
            errors.append(
                {
                    "scan_id": case_dir.name,
                    "error_type": "missing_file",
                    "details": json.dumps({logical_name: str(exact)}),
                }
            )
        elif len(matches) == 1:
            paths[logical_name] = exact
        else:
            # Keep exact path for diagnostics, but duplicate presence makes the case invalid.
            paths[logical_name] = exact
    return paths, errors


def _portable_path(path: Path, project_root: Path) -> str:
    return os.path.relpath(path.absolute(), project_root.absolute())


def _distribution(values: Iterable[int | float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size:
        return {name: None for name in ("count", "min", "p01", "median", "mean", "p99", "max")}
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "p01": float(np.percentile(array, 1)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def _array_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
        "min": float(values.min()),
        "max": float(values.max()),
        "p01": float(np.percentile(values, 1)),
        "p99": float(np.percentile(values, 99)),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping_sha256(rows: list[dict[str, Any]]) -> str:
    canonical = "".join(
        f"{row['scan_id']},{row['patient_group_id']},{row['split']}\n"
        for row in sorted(rows, key=lambda item: item["scan_id"])
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assign_splits(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Reproduce upstream 80/20 then 80/20 grouped split, with stable group ordering."""
    groups = sorted({str(row["patient_group_id"]) for row in rows})
    random.Random(seed).shuffle(groups)
    train_pool_end = int(len(groups) * 0.8)
    train_pool = groups[:train_pool_end]
    train_end = int(len(train_pool) * 0.8)
    membership = {group: "train" for group in train_pool[:train_end]}
    membership.update({group: "val" for group in train_pool[train_end:]})
    membership.update({group: "test" for group in groups[train_pool_end:]})
    return [dict(row, split=membership[str(row["patient_group_id"])]) for row in rows]


def validate_case(
    case_dir: Path, project_root: Path
) -> tuple[dict[str, Any] | None, list[dict[str, str]], dict[str, Any] | None]:
    paths, errors = match_case_files(case_dir)
    if errors:
        return None, errors, None
    images: dict[str, nib.spatialimages.SpatialImage] = {}
    for name, path in paths.items():
        try:
            images[name] = nib.load(str(path))
        except Exception as exc:  # nibabel raises several format/IO exception types
            errors.append(
                {
                    "scan_id": case_dir.name,
                    "error_type": "unreadable_nifti",
                    "details": json.dumps({name: f"{type(exc).__name__}: {exc}"}),
                }
            )
    if errors:
        return None, errors, None

    shapes = {name: tuple(int(value) for value in image.shape[:3]) for name, image in images.items()}
    spacings = {
        name: tuple(float(value) for value in image.header.get_zooms()[:3])
        for name, image in images.items()
    }
    affines = {name: image.affine for name, image in images.items()}
    orientations = {name: "".join(nib.aff2axcodes(image.affine)) for name, image in images.items()}
    reference_name = "t1ce"
    if len(set(shapes.values())) != 1:
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "shape_mismatch",
                "details": json.dumps(shapes),
            }
        )
    if any(not np.allclose(affine, affines[reference_name], atol=1e-5) for affine in affines.values()):
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "affine_mismatch",
                "details": json.dumps({name: affine.tolist() for name, affine in affines.items()}),
            }
        )
    if any(not np.allclose(spacing, spacings[reference_name], atol=1e-6) for spacing in spacings.values()):
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "spacing_mismatch",
                "details": json.dumps(spacings),
            }
        )
    if len(set(orientations.values())) != 1:
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "orientation_mismatch",
                "details": json.dumps(orientations),
            }
        )

    try:
        segmentation = np.asanyarray(images["seg"].dataobj)
        labels, counts = np.unique(segmentation, return_counts=True)
        labels_set = {int(value) for value in labels.tolist()}
    except Exception as exc:
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "unreadable_nifti",
                "details": json.dumps({"seg": f"{type(exc).__name__}: {exc}"}),
            }
        )
        return None, errors, None
    unexpected = labels_set - EXPECTED_LABELS
    if unexpected:
        errors.append(
            {
                "scan_id": case_dir.name,
                "error_type": "unexpected_labels",
                "details": json.dumps(sorted(unexpected)),
            }
        )
    if errors:
        return None, errors, None

    patient_group_id, timepoint = parse_case_id(case_dir.name)
    reference_shape = shapes[reference_name]
    reference_spacing = spacings[reference_name]
    row = {
        "scan_id": case_dir.name,
        "patient_group_id": patient_group_id,
        "timepoint": timepoint,
        **{f"{name}_path": _portable_path(path, project_root) for name, path in paths.items()},
        "shape_x": reference_shape[0],
        "shape_y": reference_shape[1],
        "shape_z": reference_shape[2],
        "spacing_x": reference_spacing[0],
        "spacing_y": reference_spacing[1],
        "spacing_z": reference_spacing[2],
        "orientation": orientations[reference_name],
        "segmentation_labels": "|".join(str(value) for value in sorted(labels_set)),
    }
    count_map = {int(label): int(count) for label, count in zip(labels, counts)}
    metrics = {
        "ET": count_map.get(3, 0),
        "TC": count_map.get(1, 0) + count_map.get(3, 0),
        "WT": sum(count_map.get(label, 0) for label in (1, 2, 3)),
    }
    metrics["tumor_volume_mm3"] = metrics["WT"] * float(np.prod(reference_spacing))
    return row, [], metrics


def write_label_mapping(path: Path) -> None:
    source = {
        "baseline_code": (
            "baseline/from-segmentation-to-explanation/src/helpers/utils.py:110-138 "
            "(commit 78f9bff7a83cfba9fb2cb83eb50e2bffddc1b936)"
        ),
        "challenge_confirmation": (
            "https://www.synapse.org/Synapse:syn27046444/discussion/threadId=10197 "
            "(organizer: BraTS-GLI matches BraTS 2021 except ET is label 3 rather than 4)"
        ),
    }
    payload = {
        "mapping": [
            {"raw_label": 0, "semantic_name": "background", "source": source},
            {
                "raw_label": 1,
                "semantic_name": "necrotic/non-enhancing tumor core (NCR)",
                "source": source,
            },
            {
                "raw_label": 2,
                "semantic_name": "peritumoral edematous/invaded tissue (ED)",
                "source": source,
            },
            {"raw_label": 3, "semantic_name": "GD-enhancing tumor (ET)", "source": source},
        ],
        "evaluation_channel_order": ["ET", "TC", "WT"],
        "regions": {"ET": [3], "TC": [1, 3], "WT": [1, 2, 3]},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_normalization_diagnostics(
    rows: list[dict[str, Any]], path: Path, project_root: Path, sample_count: int
) -> None:
    diagnostics: list[dict[str, Any]] = []
    modality_columns = (
        ("t1c", "t1ce_path"),
        ("t1n", "t1_path"),
        ("t2f", "flair_path"),
        ("t2w", "t2_path"),
    )
    for row in rows[:sample_count]:
        channels = []
        for _, column in modality_columns:
            channels.append(
                np.asarray(nib.load(str(project_root / str(row[column]))).dataobj, dtype=np.float32)
            )
        image = np.stack(channels)
        normalized = normalize_nonzero_channelwise(image)
        for index, (modality, _) in enumerate(modality_columns):
            foreground = image[index] != 0
            for stage, values in (
                ("before", image[index][foreground]),
                ("after", normalized[index][foreground]),
            ):
                diagnostics.append(
                    {
                        "scan_id": row["scan_id"],
                        "modality": modality,
                        "stage": stage,
                        "population": "nonzero_voxels",
                        "nonzero_voxels": int(foreground.sum()),
                        "background_voxels": int((~foreground).sum()),
                        **_array_stats(values),
                    }
                )
    _write_csv(
        path,
        [
            "scan_id",
            "modality",
            "stage",
            "population",
            "nonzero_voxels",
            "background_voxels",
            "mean",
            "std",
            "min",
            "max",
            "p01",
            "p99",
        ],
        diagnostics,
    )


def write_statistics(
    split_rows: list[dict[str, Any]], metrics: dict[str, dict[str, Any]], path: Path
) -> None:
    group_sizes = Counter(str(row["patient_group_id"]) for row in split_rows)
    payload: dict[str, Any] = {
        "scan_count": len(split_rows),
        "underlying_patient_group_count": len(group_sizes),
        "timepoints_per_patient_distribution": dict(sorted(Counter(group_sizes.values()).items())),
        "single_timepoint_patient_groups": sum(size == 1 for size in group_sizes.values()),
        "multi_timepoint_patient_groups": sum(size > 1 for size in group_sizes.values()),
        "by_split": {},
    }
    for split in ("train", "val", "test"):
        selected = [row for row in split_rows if row["split"] == split]
        split_metrics = [metrics[str(row["scan_id"])] for row in selected]
        payload["by_split"][split] = {
            "scan_count": len(selected),
            "patient_group_count": len({row["patient_group_id"] for row in selected}),
            "ET_voxel_count": _distribution(item["ET"] for item in split_metrics),
            "TC_voxel_count": _distribution(item["TC"] for item in split_metrics),
            "WT_voxel_count": _distribution(item["WT"] for item in split_metrics),
            "tumor_volume_mm3": _distribution(
                item["tumor_volume_mm3"] for item in split_metrics
            ),
            "empty_regions": {
                region: sum(item[region] == 0 for item in split_metrics)
                for region in ("ET", "TC", "WT")
            },
        }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("BRATS2023_DATA_ROOT", PROJECT_ROOT / "data/BraTS2023-GLI")),
    )
    parser.add_argument("--metadata-dir", type=Path, default=PROJECT_ROOT / "data/metadata")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--normalization-samples", type=int, default=10)
    parser.add_argument("--skip-splits", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(os.path.abspath(args.dataset_root))
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    case_dirs, errors = discover_case_directories(dataset_root)
    total_case_directories = len(case_dirs) + sum(
        item["error_type"] == "malformed_id" for item in errors
    )
    selected = case_dirs[: args.limit] if args.limit else case_dirs
    rows: list[dict[str, Any]] = []
    case_metrics: dict[str, dict[str, Any]] = {}
    for index, case_dir in enumerate(selected, start=1):
        row, case_errors, metrics = validate_case(case_dir, PROJECT_ROOT)
        errors.extend(case_errors)
        if row is not None and metrics is not None:
            rows.append(row)
            case_metrics[case_dir.name] = metrics
        if index % 100 == 0 or index == len(selected):
            print(f"validated {index}/{len(selected)} cases", flush=True)
    rows.sort(key=lambda item: item["scan_id"])

    _write_csv(args.metadata_dir / "brats_validation_errors.csv", ERROR_COLUMNS, errors)
    _write_csv(args.metadata_dir / "brats2023_raw_index.csv", RAW_COLUMNS, rows)
    write_label_mapping(args.metadata_dir / "brats_label_mapping.json")
    write_normalization_diagnostics(
        rows,
        args.metadata_dir / "normalization_diagnostics.csv",
        PROJECT_ROOT,
        min(args.normalization_samples, len(rows)),
    )

    suffix_counts: Counter[str] = Counter()
    nifti_files = list(dataset_root.rglob("*.nii.gz"))
    for path in nifti_files:
        match = re.search(r"-([^-]+)\.nii\.gz$", path.name)
        suffix_counts[match.group(1) if match else "unrecognized"] += 1
    inventory = {
        "dataset_root_configured": str(args.dataset_root),
        "dataset_root_resolved": str(dataset_root.resolve()),
        "raw_files_modified": False,
        "case_directories": total_case_directories,
        "case_directories_checked": len(selected),
        "valid_scans": len(rows),
        "invalid_scans": len({item["scan_id"] for item in errors}),
        "nifti_files": len(nifti_files),
        "modality_suffixes": dict(sorted(suffix_counts.items())),
        "shape_distribution": dict(sorted(Counter(
            f"{row['shape_x']}x{row['shape_y']}x{row['shape_z']}" for row in rows
        ).items())),
        "spacing_distribution": dict(sorted(Counter(
            f"{row['spacing_x']}x{row['spacing_y']}x{row['spacing_z']}" for row in rows
        ).items())),
        "orientation_distribution": dict(sorted(Counter(row["orientation"] for row in rows).items())),
        "segmentation_label_sets": dict(sorted(Counter(row["segmentation_labels"] for row in rows).items())),
        "error_type_counts": dict(sorted(Counter(item["error_type"] for item in errors).items())),
    }
    (args.metadata_dir / "dataset_inventory.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8"
    )

    if not args.skip_splits:
        split_rows = assign_splits(rows, args.seed)
        for split in ("train", "val", "test"):
            _write_csv(
                args.splits_dir / f"{split}.csv",
                SPLIT_COLUMNS,
                [row for row in split_rows if row["split"] == split],
            )
        split_paths = {split: args.splits_dir / f"{split}.csv" for split in ("train", "val", "test")}
        group_sets = {
            split: {row["patient_group_id"] for row in split_rows if row["split"] == split}
            for split in ("train", "val", "test")
        }
        split_metadata = {
            "source_strategy": (
                "upstream training.py:45-52; unique patient groups, seeded shuffle, 80% train "
                "pool/20% test, then 80% train/20% validation within train pool"
            ),
            "reproduction_note": (
                "upstream converts a set directly to list, so Python hash randomization prevents exact "
                "recovery without its saved CSV; this implementation sorts groups before seeded shuffle"
            ),
            "seed": args.seed,
            "stratification": None,
            "grouping_unit": "patient_group_id",
            "scan_counts": Counter(row["split"] for row in split_rows),
            "patient_group_counts": {key: len(value) for key, value in group_sets.items()},
            "patient_overlap": {
                "train_val": sorted(group_sets["train"] & group_sets["val"]),
                "train_test": sorted(group_sets["train"] & group_sets["test"]),
                "val_test": sorted(group_sets["val"] & group_sets["test"]),
            },
            "split_mapping_sha256": _mapping_sha256(split_rows),
            "manifest_sha256": {name: _sha256(path) for name, path in split_paths.items()},
        }
        (args.splits_dir / "split_metadata.json").write_text(
            json.dumps(split_metadata, indent=2, default=dict) + "\n", encoding="utf-8"
        )
        write_statistics(
            split_rows, case_metrics, args.metadata_dir / "dataset_statistics.json"
        )

    print(json.dumps(inventory, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
