"""MONAI Dataset/DataLoader builders backed by immutable split manifests."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path
from typing import Any

import torch
from monai.data import CacheDataset, DataLoader, Dataset

from .transforms import build_test_transforms, build_train_transforms, build_validation_transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODALITY_COLUMNS = ("t1ce_path", "t1_path", "flair_path", "t2_path")


def _resolve(project_root: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (project_root / path).resolve())


def load_manifest(path: Path, *, project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            "image": [_resolve(project_root, row[column]) for column in MODALITY_COLUMNS],
            "label": _resolve(project_root, row["seg_path"]),
            "scan_id": row["scan_id"],
            "patient_group_id": row["patient_group_id"],
        }
        for row in rows
    ]


def _make_dataset(
    manifest: Path,
    transform: Any,
    *,
    strategy: str = "dataset",
    cache_rate: float = 1.0,
    cache_workers: int = 0,
) -> Dataset:
    records = load_manifest(manifest)
    if strategy == "dataset":
        return Dataset(records, transform=transform)
    if strategy == "cache":
        return CacheDataset(
            records,
            transform=transform,
            cache_rate=cache_rate,
            num_workers=cache_workers,
            progress=True,
        )
    raise ValueError(f"unknown dataset strategy: {strategy}")


def build_train_dataset(
    manifest: Path = PROJECT_ROOT / "data/splits/train.csv", **kwargs: Any
) -> Dataset:
    return _make_dataset(manifest, build_train_transforms(), **kwargs)


def build_val_dataset(
    manifest: Path = PROJECT_ROOT / "data/splits/val.csv", **kwargs: Any
) -> Dataset:
    return _make_dataset(manifest, build_validation_transforms(), **kwargs)


def build_test_dataset(
    manifest: Path = PROJECT_ROOT / "data/splits/test.csv", **kwargs: Any
) -> Dataset:
    return _make_dataset(manifest, build_test_transforms(), **kwargs)


def build_dataloaders(
    *, batch_size: int = 1, num_workers: int = 4, strategy: str = "dataset"
) -> dict[str, DataLoader]:
    common = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": True}
    return {
        "train": DataLoader(build_train_dataset(strategy=strategy), shuffle=True, **common),
        "val": DataLoader(build_val_dataset(strategy=strategy), shuffle=False, **common),
        "test": DataLoader(build_test_dataset(strategy=strategy), shuffle=False, **common),
    }


def benchmark_loader(loader: DataLoader, batches: int) -> dict[str, Any]:
    start = time.perf_counter()
    iterator = iter(loader)
    first = next(iterator)
    first_time = time.perf_counter() - start
    durations: list[float] = []
    for _ in range(max(0, batches - 1)):
        tick = time.perf_counter()
        try:
            next(iterator)
        except StopIteration:
            break
        durations.append(time.perf_counter() - tick)
    return {
        "time_to_first_batch_seconds": first_time,
        "mean_subsequent_batch_seconds": sum(durations) / len(durations) if durations else None,
        "batches_measured": 1 + len(durations),
        "image_shape": list(first["image"].shape),
        "label_shape": list(first["label"].shape),
        "peak_cpu_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "pin_memory": bool(loader.pin_memory),
        "cuda_available": torch.cuda.is_available(),
        "gpu_transfer_ready": torch.cuda.is_available() and bool(loader.pin_memory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/metadata/dataloader_benchmark.json"
    )
    args = parser.parse_args()
    loaders = build_dataloaders(num_workers=args.num_workers)
    payload = {
        "batch_size": 1,
        "num_workers": args.num_workers,
        "dataset_strategy": "Dataset (upstream CacheDataset is documented but not materialized globally)",
        "train": benchmark_loader(loaders["train"], args.batches),
        "validation": benchmark_loader(loaders["val"], args.batches),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
