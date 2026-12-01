"""Longitudinal-pair manifests and synchronized BraTS spatial transforms."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    Spacingd,
)

from src.modules.preprocessing import ConvertToMultiChannelBasedOnBratsClassesd

PAIR_COLUMNS = ("patient_group_id", "scan_t1", "scan_t2", "timepoint_t1", "timepoint_t2")
MODALITY_COLUMNS = ("t1ce_path", "t1_path", "flair_path", "t2_path")


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_pair_rows(split_rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in split_rows:
        grouped[row["patient_group_id"]].append(row)
    result = []
    for group, rows in sorted(grouped.items()):
        if len(rows) == 1:
            continue
        if len(rows) != 2:
            raise ValueError(f"Expected one or two scans for {group}, found {len(rows)}")
        ordered = sorted(rows, key=lambda item: (item["timepoint"], item["scan_id"]))
        result.append({
            "patient_group_id": group,
            "scan_t1": ordered[0]["scan_id"],
            "scan_t2": ordered[1]["scan_id"],
            "timepoint_t1": ordered[0]["timepoint"],
            "timepoint_t2": ordered[1]["timepoint"],
        })
    return result


def write_pair_manifest(path: str | Path, rows: Iterable[dict[str, str]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _resolve(project: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else project / path)


def scan_item(row: dict[str, str], project: str | Path) -> dict[str, Any]:
    root = Path(project)
    return {
        "image": [_resolve(root, row[column]) for column in MODALITY_COLUMNS],
        "label": _resolve(root, row["seg_path"]),
        "subject": row["scan_id"],
    }


def paired_item(
    pair_row: dict[str, str], split_rows: Iterable[dict[str, str]], project: str | Path
) -> dict[str, Any]:
    index = {row["scan_id"]: row for row in split_rows}
    anchor = scan_item(index[pair_row["scan_t1"]], project)
    companion = scan_item(index[pair_row["scan_t2"]], project)
    return {
        "anchor_image": anchor["image"],
        "anchor_label": anchor["label"],
        "companion_image": companion["image"],
        "companion_label": companion["label"],
        "patient_group_id": pair_row["patient_group_id"],
        "anchor_subject": anchor["subject"],
        "companion_subject": companion["subject"],
    }


def get_paired_train_transform(roi_size: tuple[int, int, int] = (224, 224, 144)) -> Compose:
    """Official-marginal preprocessing with crop/flips synchronized across both scans."""
    image_keys = ["anchor_image", "companion_image"]
    label_keys = ["anchor_label", "companion_label"]
    all_keys = image_keys + label_keys
    transform = [
        LoadImaged(keys=all_keys),
        EnsureChannelFirstd(keys=image_keys),
        EnsureTyped(keys=all_keys),
        ConvertToMultiChannelBasedOnBratsClassesd(keys=label_keys),
        Orientationd(keys=all_keys, axcodes="RAS"),
        Spacingd(
            keys=all_keys,
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "bilinear", "nearest", "nearest"),
        ),
        RandSpatialCropd(keys=all_keys, roi_size=roi_size, random_size=False),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=all_keys, prob=0.5, spatial_axis=2),
        NormalizeIntensityd(keys=image_keys, nonzero=True, channel_wise=True),
        RandScaleIntensityd(keys="anchor_image", factors=0.1, prob=1.0),
        RandScaleIntensityd(keys="companion_image", factors=0.1, prob=1.0),
        RandShiftIntensityd(keys="anchor_image", offsets=0.1, prob=1.0),
        RandShiftIntensityd(keys="companion_image", offsets=0.1, prob=1.0),
    ]
    return Compose(transform)
