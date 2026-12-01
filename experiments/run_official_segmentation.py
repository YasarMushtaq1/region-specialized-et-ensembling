"""Run the published segmentation implementation with the frozen BraTS split.

This file is an execution adapter, not a trainer.  Model construction,
preprocessing, optimization, training, validation, Dice computation, sliding
window inference, early stopping, and checkpointing are all delegated to the
official repository.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism


PROJECT = Path(__file__).resolve().parents[1]
# Root of a clone of the baseline repository; defaults to this project (src/ resolves to official_src/).
UPSTREAM = Path(os.environ.get("BASELINE_REPO", PROJECT))
sys.path.insert(0, str(UPSTREAM))

# These imports are intentionally from the official clone.
from src.models.segresnet import SegResNet  # noqa: E402
from src.modules.preprocessing import get_transformations  # noqa: E402
from src.modules.training import inference, predict_model, training_model  # noqa: E402


UPSTREAM_COMMIT = "78f9bff7a83cfba9fb2cb83eb50e2bffddc1b936"
SPLIT_MAPPING_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
MANIFEST_SHA256 = {
    "train": "f622a541d3ee7f6cb0f3889a6779500a86428d2445cf1f57e3e2eff0c22435f1",
    "val": "07c4b1fdeae2408929d84cab8b192b9a581efed886e89feac0d21db0f0281bca",
    "test": "f8b335905fe85867481f2c35cbf54bc11326b4581f5ecd735e8c5e6690ff3bbe",
}
EXPECTED_COUNTS = {"train": 792, "val": 204, "test": 255}
EXPECTED_GROUP_COUNTS = {"train": 724, "val": 182, "test": 227}
OFFICIAL_MODALITY_COLUMNS = ("t1ce_path", "t1_path", "flair_path", "t2_path")
OFFICIAL_MODALITY_SUFFIXES = ("t1c", "t1n", "t2f", "t2w")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "preflight", "smoke", "tiny-overfit", "full"))
    parser.add_argument("--deep", action="store_true", help="Read all train/val NIfTI headers and labels")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=12, help="Official RAM cache partition count")
    parser.add_argument("--tiny-epochs", type=int, default=40)
    parser.add_argument("--output-tag", type=str)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_data_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def read_manifest_rows(split: str) -> list[dict[str, str]]:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split}")
    manifest = PROJECT / f"data/splits/{split}.csv"
    actual_hash = sha256(manifest)
    if actual_hash != MANIFEST_SHA256[split]:
        raise RuntimeError(f"Frozen {split} manifest hash changed: {actual_hash}")
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_COUNTS[split]:
        raise RuntimeError(f"Expected {EXPECTED_COUNTS[split]} {split} scans, found {len(rows)}")
    return rows


def load_frozen_split(split: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Load volume paths only for training or validation, never for test."""
    if split not in {"train", "val"}:
        raise ValueError("The official training adapter permits volume access only for train and val")
    rows = read_manifest_rows(split)
    data = []
    for row in rows:
        images = [resolve_data_path(row[column]) for column in OFFICIAL_MODALITY_COLUMNS]
        data.append(
            {
                "image": [str(path) for path in images],
                "label": str(resolve_data_path(row["seg_path"])),
                "subject": row["scan_id"],
            }
        )
    return data, rows


def git_state() -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=UPSTREAM, text=True, stderr=subprocess.STDOUT
        ).strip()

    head = git("rev-parse", "HEAD")
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"Official clone is at {head}, expected {UPSTREAM_COMMIT}")
    return {
        "commit": head,
        "branch": git("branch", "--show-current"),
        "diff_sha256": hashlib.sha256(git("diff").encode("utf-8")).hexdigest(),
        "status": git("status", "--short"),
    }


def validate_rows(
    split: str, data: list[dict[str, Any]], rows: list[dict[str, str]], deep: bool
) -> dict[str, Any]:
    seen: set[str] = set()
    groups: set[str] = set()
    labels_seen: set[int] = set()
    for item, row in zip(data, rows, strict=True):
        subject = item["subject"]
        if subject in seen:
            raise RuntimeError(f"Duplicate {split} scan: {subject}")
        seen.add(subject)
        groups.add(row["patient_group_id"])
        for path, suffix in zip(item["image"], OFFICIAL_MODALITY_SUFFIXES, strict=True):
            file_path = Path(path)
            if not file_path.is_file() or not file_path.name.endswith(f"-{suffix}.nii.gz"):
                raise RuntimeError(f"Invalid {suffix} path for {subject}: {file_path}")
        label_path = Path(item["label"])
        if not label_path.is_file() or not label_path.name.endswith("-seg.nii.gz"):
            raise RuntimeError(f"Invalid label path for {subject}: {label_path}")
        if not deep:
            continue
        paths = [Path(path) for path in item["image"]] + [label_path]
        images = [nib.load(path) for path in paths]
        if any(image.shape != (240, 240, 155) for image in images):
            raise RuntimeError(f"Shape mismatch in {subject}")
        if any(tuple(round(v, 5) for v in image.header.get_zooms()[:3]) != (1.0, 1.0, 1.0) for image in images):
            raise RuntimeError(f"Spacing mismatch in {subject}")
        if any(tuple(nib.aff2axcodes(image.affine)) != ("L", "P", "S") for image in images):
            raise RuntimeError(f"Orientation mismatch in {subject}")
        if any(not np.allclose(images[0].affine, image.affine) for image in images[1:]):
            raise RuntimeError(f"Affine mismatch in {subject}")
        labels = {int(value) for value in np.unique(np.asanyarray(images[-1].dataobj))}
        if not labels <= {0, 1, 2, 3}:
            raise RuntimeError(f"Unexpected labels in {subject}: {sorted(labels)}")
        labels_seen.update(labels)
    return {
        "scan_count": len(data),
        "patient_group_count": len(groups),
        "manifest_sha256": MANIFEST_SHA256[split],
        "all_paths_exist": True,
        "deep_nifti_check": deep,
        "observed_labels": sorted(labels_seen) if deep else None,
    }


def check_official_transforms(
    train_data: list[dict[str, Any]], val_data: list[dict[str, Any]]
) -> dict[str, Any]:
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    train_sample = train_transform(train_data[0])
    train_shapes = {
        "image": list(train_sample["image"].shape),
        "label": list(train_sample["label"].shape),
    }
    if train_shapes != {"image": [4, 224, 224, 144], "label": [3, 224, 224, 144]}:
        raise RuntimeError(f"Official train transform shape mismatch: {train_shapes}")
    del train_sample
    gc.collect()

    val_sample = eval_transform(val_data[0])
    val_shapes = {
        "image": list(val_sample["image"].shape),
        "label": list(val_sample["label"].shape),
    }
    if val_shapes != {"image": [4, 240, 240, 155], "label": [3, 240, 240, 155]}:
        raise RuntimeError(f"Official validation transform shape mismatch: {val_shapes}")
    et, tc, wt = val_sample["label"]
    if torch.any(et > tc) or torch.any(tc > wt):
        raise RuntimeError("Official ET/TC/WT target nesting failed")
    foreground_stats = []
    for channel in val_sample["image"]:
        foreground = channel[channel != 0]
        foreground_stats.append(
            {"mean": float(foreground.mean()), "std": float(foreground.std())}
        )
    del val_sample
    gc.collect()
    return {
        "function": "src.modules.preprocessing.get_transformations",
        "roi_size": [224, 224, 144],
        "modality_order": list(OFFICIAL_MODALITY_SUFFIXES),
        "train_shapes": train_shapes,
        "validation_shapes": val_shapes,
        "target_channel_order": ["ET", "TC", "WT"],
        "target_nesting_valid": True,
        "validation_foreground_normalization": foreground_stats,
    }


def compatibility_check(deep: bool, write: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    state = git_state()
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != SPLIT_MAPPING_SHA256:
        raise RuntimeError("Frozen split mapping hash changed")
    train_data, train_rows = load_frozen_split("train")
    val_data, val_rows = load_frozen_split("val")
    test_rows = read_manifest_rows("test")  # membership only; no test volume path is resolved or loaded
    rows_by_split = {"train": train_rows, "val": val_rows, "test": test_rows}
    groups = {
        split: {row["patient_group_id"] for row in rows}
        for split, rows in rows_by_split.items()
    }
    for split, expected in EXPECTED_GROUP_COUNTS.items():
        if len(groups[split]) != expected:
            raise RuntimeError(f"Expected {expected} {split} groups, found {len(groups[split])}")
    overlaps = {
        "train_val": groups["train"] & groups["val"],
        "train_test": groups["train"] & groups["test"],
        "val_test": groups["val"] & groups["test"],
    }
    if any(overlaps.values()):
        raise RuntimeError("Patient overlap found in frozen split")
    canonical = "".join(
        f"{row['scan_id']},{row['patient_group_id']},{row['split']}\n"
        for row in sorted(train_rows + val_rows + test_rows, key=lambda item: item["scan_id"])
    )
    actual_mapping_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if actual_mapping_hash != SPLIT_MAPPING_SHA256:
        raise RuntimeError(f"Frozen split mapping hash changed: {actual_mapping_hash}")
    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_repository": state,
        "split_mapping_sha256": SPLIT_MAPPING_SHA256,
        "train": validate_rows("train", train_data, train_rows, deep),
        "val": validate_rows("val", val_data, val_rows, deep),
        "test": {
            "scan_count": len(test_rows),
            "patient_group_count": len(groups["test"]),
            "manifest_sha256": MANIFEST_SHA256["test"],
            "volumes_loaded": 0,
        },
        "patient_overlap": {name: len(value) for name, value in overlaps.items()},
        "official_transforms": check_official_transforms(train_data, val_data),
        "raw_dataset_modified": False,
        "test_manifest_opened_for_membership_only": True,
        "test_samples_accessed": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if write:
        output = PROJECT / "results/segresnet_baseline/dataset_compatibility.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return train_data, val_data, report


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def environment_capture() -> dict[str, Any]:
    gpu_line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    gpu_name, total_vram, free_vram, driver = [part.strip() for part in gpu_line.split(",")]
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "monai": __import__("monai").__version__,
        "numpy": np.__version__,
        "nibabel": nib.__version__,
        "cuda_runtime_pytorch": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu_name,
        "vram_total_mib": int(total_vram),
        "vram_free_mib_before_run": int(free_vram),
        "driver": driver,
        "git_commit": UPSTREAM_COMMIT,
        "git_branch": git_state()["branch"],
    }


def model_configuration(model: torch.nn.Module) -> dict[str, Any]:
    return {
        "class": "src.models.segresnet.SegResNet",
        "spatial_dims": model.spatial_dims,
        "init_filters": model.init_filters,
        "in_channels": model.in_channels,
        "out_channels": 3,
        "dropout_prob": model.dropout_prob,
        "activation": str(model.act),
        "normalization": str(model.norm),
        "blocks_down": list(model.blocks_down),
        "blocks_up": list(model.blocks_up),
        "upsample_mode": str(model.upsample_mode),
        "use_conv_final": model.use_conv_final,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def training_configuration(epochs: int, workers: int, ministep: int) -> dict[str, Any]:
    return {
        "epochs_maximum": epochs,
        "batch_size": 1,
        "seed": 3,
        "loss": {
            "class": "monai.losses.DiceLoss",
            "smooth_nr": 0,
            "smooth_dr": 1e-5,
            "squared_pred": True,
            "to_onehot_y": False,
            "sigmoid": True,
            "include_background": True,
            "reduction": "mean",
        },
        "optimizer": {"class": "torch.optim.Adam", "learning_rate": 1e-4, "weight_decay": 1e-5},
        "scheduler": {"class": "CosineAnnealingLR", "T_max": epochs},
        "precision": "CUDA AMP autocast plus GradScaler (official path)",
        "validation_interval": 1,
        "early_stopping_patience": 10,
        "data_loader_workers": workers,
        "cache_ministep": ministep,
        "crop": [224, 224, 144],
        "sliding_window_roi": [240, 240, 160],
        "sliding_window_batch_size": 1,
        "sliding_window_overlap": 0.5,
        "postprocessing": "sigmoid then threshold 0.5",
    }


def run_preflight(args: argparse.Namespace) -> None:
    train_data, val_data, _ = compatibility_check(deep=False)
    set_determinism(seed=3)
    random.seed(3)
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model = SegResNet(in_channels=4, out_channels=3).cuda()
    loss_function = DiceLoss(
        smooth_nr=0, smooth_dr=1e-5, squared_pred=True,
        to_onehot_y=False, sigmoid=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), 1e-4, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()

    train_dataset = CacheDataset(train_data[:1], transform=train_transform, cache_rate=1.0, num_workers=1, progress=False)
    train_batch = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=0)))
    inputs = train_batch["image"].cuda()
    labels = train_batch["label"].cuda()
    optimizer.zero_grad()
    with torch.cuda.amp.autocast():
        outputs = model(inputs)
        train_loss = loss_function(outputs, labels)
    scaler.scale(train_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    model.eval()
    val_dataset = CacheDataset(val_data[:1], transform=eval_transform, cache_rate=1.0, num_workers=1, progress=False)
    val_batch = next(iter(DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)))
    val_inputs = val_batch["image"].cuda()
    val_labels = val_batch["label"].cuda()
    dice = DiceMetric(include_background=True, reduction="mean")
    with torch.no_grad():
        val_logits = inference(val_inputs, "cuda", model)
        val_loss = loss_function(val_logits, val_labels)
        val_outputs = [post_transform(item) for item in decollate_batch(val_logits)]
        dice(y_pred=val_outputs, y=val_labels)
    val_dice = dice.aggregate().item()
    payload = {
        "status": "passed",
        "official_model": True,
        "official_preprocessing": True,
        "official_sliding_window_inference": True,
        "train_subject": train_data[0]["subject"],
        "validation_subject": val_data[0]["subject"],
        "train_input_shape": list(inputs.shape),
        "train_target_shape": list(labels.shape),
        "validation_input_shape": list(val_inputs.shape),
        "validation_target_shape": list(val_labels.shape),
        "train_loss": float(train_loss.detach()),
        "validation_loss": float(val_loss.detach()),
        "validation_mean_dice": val_dice,
        "finite": bool(torch.isfinite(train_loss) and torch.isfinite(val_loss) and np.isfinite(val_dice)),
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
        "final_training_model_modified": False,
        "test_samples_accessed": 0,
    }
    write_json(PROJECT / "results/segresnet_baseline/preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["finite"]:
        raise RuntimeError("Preflight produced NaN or Inf")


def write_training_history(metrics: list[list[float]], output: Path, epochs_max: int) -> dict[str, int]:
    fields = [
        "epoch", "train_loss", "learning_rate", "validation_et_dice",
        "validation_tc_dice", "validation_wt_dice", "validation_mean_dice", "epoch_duration_seconds",
    ]
    rows = []
    for index in range(len(metrics[0])):
        learning_rate = 1e-4 * (1 + math.cos(math.pi * index / epochs_max)) / 2
        rows.append({
            "epoch": index + 1,
            "train_loss": metrics[0][index],
            "learning_rate": learning_rate,
            "validation_et_dice": metrics[4][index],
            "validation_tc_dice": metrics[5][index],
            "validation_wt_dice": metrics[6][index],
            "validation_mean_dice": metrics[3][index],
            "epoch_duration_seconds": metrics[2][index],
        })
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    values = [value for row in rows for key, value in row.items() if key != "epoch"]
    return {
        "nan_count": sum(bool(np.isnan(value)) for value in values),
        "inf_count": sum(bool(np.isinf(value)) for value in values),
    }


def run_final_validation(
    val_data: list[dict[str, Any]], model: torch.nn.Module, saved_path: Path,
    result_root: Path, eval_transform: Any, post_test_transform: Any, workers: int,
) -> dict[str, float]:
    validation_root = result_root / "final_validation"
    reports = validation_root / "reports"
    predictions = validation_root / "predictions"
    logs = validation_root / "logs"
    for path in (reports, predictions, logs):
        path.mkdir(parents=True, exist_ok=False)
    official_metrics, _ = predict_model(
        model=model,
        data=val_data,
        transforms=[eval_transform, post_test_transform],
        device="cuda",
        paths=[str(saved_path), str(reports), str(predictions), str(logs)],
        ministep=12,
        num_workers=workers,
        write_to_file=True,
        save_sample=0,
        return_prediction=False,
        verbose=True,
    )
    et, tc, wt = official_metrics[0]
    payload = {
        "validation_scans": len(val_data),
        "ET_Dice": et,
        "TC_Dice": tc,
        "WT_Dice": wt,
        "Mean_Dice": float(np.mean([et, tc, wt])),
        "official_predict_model": True,
        "test_samples_accessed": 0,
    }
    write_json(validation_root / "official_metrics.json", payload)
    return payload


def write_published_comparison(output: Path, reproduced: dict[str, float]) -> None:
    published = {"ET Dice": 0.8585, "TC Dice": 0.9130, "WT Dice": 0.9289, "Mean Dice": 0.9001}
    reproduced_map = {
        "ET Dice": reproduced["ET_Dice"], "TC Dice": reproduced["TC_Dice"],
        "WT Dice": reproduced["WT_Dice"], "Mean Dice": reproduced["Mean_Dice"],
    }
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Metric", "Published", "Reproduced", "Absolute difference"])
        writer.writeheader()
        for metric, value in published.items():
            writer.writerow({
                "Metric": metric, "Published": value,
                "Reproduced": reproduced_map[metric],
                "Absolute difference": abs(value - reproduced_map[metric]),
            })


def stage_configuration(args: argparse.Namespace) -> dict[str, Any]:
    if args.stage == "smoke":
        return {"tag": args.output_tag or "official_smoke", "epochs": 1, "train": 2, "val": 2}
    if args.stage == "tiny-overfit":
        return {
            "tag": args.output_tag or "official_tiny_overfit",
            "epochs": args.tiny_epochs,
            "train": 2,
            "val": 2,
        }
    return {"tag": args.output_tag or "run_002", "epochs": 100, "train": 792, "val": 204}


def run_stage(args: argparse.Namespace) -> None:
    train_data, val_data, compatibility = compatibility_check(deep=False)
    config = stage_configuration(args)
    train_data = train_data[: config["train"]]
    val_data = val_data[: config["val"]]
    if args.stage == "full":
        result_root = PROJECT / "results/segresnet_baseline" / config["tag"]
        saved_path = PROJECT / "checkpoints/segresnet_baseline" / config["tag"]
        preflight = json.loads((PROJECT / "results/segresnet_baseline/preflight.json").read_text())
        if preflight.get("status") != "passed" or not preflight.get("finite"):
            raise RuntimeError("A passing finite preflight is required before full training")
    else:
        result_root = PROJECT / "results/official_baseline" / config["tag"]
        saved_path = PROJECT / "checkpoints/official_baseline" / config["tag"]
    reports_path = result_root / "reports"
    logs_path = result_root / "logs"
    if any(path.exists() for path in (result_root, saved_path)):
        raise RuntimeError(f"Refusing to overwrite existing stage: {config['tag']}")
    for path in (saved_path, reports_path, logs_path):
        path.mkdir(parents=True, exist_ok=False)

    environment = environment_capture()
    if not environment["cuda_available"] or environment["gpu"] != "NVIDIA GeForce RTX 5090":
        raise RuntimeError(f"Unexpected CUDA environment: {environment}")
    set_determinism(seed=3)
    random.seed(3)
    model = SegResNet(in_channels=4, out_channels=3)
    model_config = model_configuration(model)
    train_config = training_configuration(config["epochs"], args.num_workers, args.ministep)
    write_json(result_root / "environment.json", environment)
    write_json(result_root / "model_config.json", model_config)
    write_json(result_root / "training_config.json", train_config)
    train_transform, eval_transform, post_test_transform, post_transform = get_transformations((224, 224, 144))

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    metrics = training_model(
        model=model,
        data=[train_data, val_data],
        transforms=[train_transform, eval_transform, post_transform],
        epochs=config["epochs"],
        device="cuda",
        paths=[str(saved_path), str(reports_path), str(logs_path)],
        val_interval=1,
        early_stopping=10,
        num_workers=args.num_workers,
        ministep=args.ministep,
        write_to_file=True,
        verbose=args.stage == "smoke",
    )
    training_wall_seconds = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    best_index = int(np.argmax(metrics[3]))
    best_checkpoint = saved_path / "SegResNet_best.pth"
    last_checkpoint = saved_path / "SegResNet_last.pth"
    torch.save(model.state_dict(), last_checkpoint)
    reloaded = SegResNet(in_channels=4, out_channels=3)
    reloaded.load_state_dict(torch.load(best_checkpoint, map_location="cpu", weights_only=True))
    nan_inf = write_training_history(metrics, result_root / "training_history.csv", config["epochs"])
    if nan_inf["nan_count"] or nan_inf["inf_count"]:
        raise RuntimeError(f"NaN/Inf detected: {nan_inf}")

    final_validation = None
    if args.stage == "full":
        final_validation = run_final_validation(
            val_data, SegResNet(in_channels=4, out_channels=3), saved_path,
            result_root, eval_transform, post_test_transform, args.num_workers,
        )
        write_published_comparison(result_root / "published_vs_reproduced.csv", final_validation)

    summary = {
        "status": "completed",
        "stage": args.stage,
        "official_repository_commit": UPSTREAM_COMMIT,
        "official_repository_branch": compatibility["official_repository"]["branch"],
        "official_model": "src.models.segresnet.SegResNet",
        "official_preprocessing": "src.modules.preprocessing.get_transformations",
        "official_training_loop": "src.modules.training.training_model",
        "official_final_validation": "src.modules.training.predict_model" if args.stage == "full" else None,
        "custom_replacement_trainer": False,
        "seed": 3,
        "train_cases": len(train_data),
        "validation_cases": len(val_data),
        "test_samples_accessed": 0,
        "epochs_requested": config["epochs"],
        "epochs_completed": len(metrics[0]),
        "batch_size": 1,
        "num_workers": args.num_workers,
        "cache_ministep": args.ministep,
        "loss": "MONAI DiceLoss(squared_pred=True, sigmoid=True, smooth_nr=0, smooth_dr=1e-5)",
        "optimizer": "Adam(lr=1e-4, weight_decay=1e-5)",
        "scheduler": f"CosineAnnealingLR(T_max={config['epochs']})",
        "precision": "torch.cuda.amp autocast + GradScaler",
        "train_loss_initial": metrics[0][0],
        "train_loss_final": metrics[0][-1],
        "train_loss_relative_drop": (metrics[0][0] - metrics[0][-1]) / metrics[0][0],
        "best_epoch": best_index + 1,
        "best_validation_mean_dice_during_training": metrics[3][best_index],
        "best_validation_et_dice_during_training": metrics[4][best_index],
        "best_validation_tc_dice_during_training": metrics[5][best_index],
        "best_validation_wt_dice_during_training": metrics[6][best_index],
        "final_best_checkpoint_validation": final_validation,
        "finite_losses": True,
        "nan_count": nan_inf["nan_count"],
        "inf_count": nan_inf["inf_count"],
        "training_wall_seconds": training_wall_seconds,
        "mean_epoch_seconds": float(np.mean(metrics[2])),
        "peak_allocated_vram_bytes": peak_allocated,
        "peak_reserved_vram_bytes": peak_reserved,
        "best_checkpoint": str(best_checkpoint),
        "best_checkpoint_sha256": sha256(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "last_checkpoint_sha256": sha256(last_checkpoint),
        "checkpoint_reload_verified": True,
        "frozen_split_mapping_sha256": SPLIT_MAPPING_SHA256,
        "frozen_split_changed": False,
    }
    write_json(result_root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if args.stage == "tiny-overfit" and summary["train_loss_relative_drop"] < 0.05:
        raise RuntimeError("Tiny-overfit check did not reduce official training loss by at least 5%")


def main() -> None:
    args = parse_args()
    if args.stage == "check":
        _, _, report = compatibility_check(deep=args.deep)
        print(json.dumps(report, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the official segmentation reproduction")
    if args.stage == "preflight":
        run_preflight(args)
        return
    run_stage(args)


if __name__ == "__main__":
    main()
