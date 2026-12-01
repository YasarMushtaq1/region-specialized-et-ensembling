"""Train B2: frozen B0 plus ET refinement and train-only longitudinal supervision."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from src.models.segresnet import SegResNet
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.letr_seg import (
    EXPECTED_BASELINE_SHA256,
    LETRSeg,
    load_verified_baseline_checkpoint,
)
from src.proposed.longitudinal_loss import change_aware_temporal_loss
from src.proposed.paired_data import (
    get_paired_train_transform,
    paired_item,
    read_csv,
    scan_item,
)

SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
TRAIN_PAIR_SHA256 = "0de78a74772c62aa3f1e1adf40b3d0e835adb90db9bb39eff124f49c3c1bc618"
VAL_PAIR_SHA256 = "991deccb750caa26bf0b656c425403830e08c51fc6621b1516786054e827ba2c"
B1_CHECKPOINT_SHA256 = "68e10e51ccac4e2b5ce6a661849c7003c4a94f6fb9d4406b439c94457445406a"
B1_CHECKPOINT = PROJECT / "checkpoints/proposed_method/b1_et_refinement/run_002_amp_fixed/best.pth"
B1_SUMMARY = PROJECT / "results/proposed_method/b1_et_refinement/run_002_amp_fixed/summary.json"
B0_METRICS = {
    "ET_Dice": 0.8789223432540894,
    "TC_Dice": 0.9115769267082214,
    "WT_Dice": 0.91496342420578,
    "Mean_Dice": 0.9018208980560303,
}
B1_METRICS = {
    "ET_Dice": 0.8851708173751831,
    "TC_Dice": 0.9115769267082214,
    "WT_Dice": 0.9149633646011353,
    "Mean_Dice": 0.9039037028948466,
}
MAX_EPOCHS = 100
EARLY_STOPPING = 10
SEED = 3
RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b2_longitudinal/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b2_longitudinal/run_001"
CALIBRATION_PATH = PROJECT / "results/proposed_method/b2_longitudinal/lambda_calibration.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "calibrate", "full"))
    parser.add_argument("--run-tag", default="run_001")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def configure_run_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b2_longitudinal" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b2_longitudinal" / run_tag


def load_pair_manifest(split: str) -> list[dict[str, str]]:
    if split not in {"train", "val"}:
        raise ValueError("B2 pair access is restricted to train and validation")
    path = PROJECT / f"data/metadata/longitudinal_pairs_{split}.csv"
    expected_hash = TRAIN_PAIR_SHA256 if split == "train" else VAL_PAIR_SHA256
    actual_hash = b1.sha256(path)
    if actual_hash != expected_hash:
        raise RuntimeError(f"Frozen {split} pair manifest changed: {actual_hash}")
    rows = read_csv(path)
    expected_count = 68 if split == "train" else 22
    if len(rows) != expected_count:
        raise RuntimeError(f"Unexpected {split} pair count: {len(rows)}")
    if len({row["patient_group_id"] for row in rows}) != expected_count:
        raise RuntimeError(f"Duplicate {split} paired patient")
    return rows


def training_calibration_pairs(
    split_name: str, pair_rows: list[dict[str, str]]
) -> list[dict[str, str]]:
    if split_name != "train":
        raise RuntimeError("Lambda calibration is TRAIN ONLY")
    if not pair_rows:
        raise RuntimeError("No TRAIN calibration pairs")
    return pair_rows


def build_anchor_pair_index(
    pair_rows: list[dict[str, str]], split_rows: list[dict[str, str]]
) -> dict[str, dict[str, str]]:
    scans = {row["scan_id"] for row in split_rows}
    index: dict[str, dict[str, str]] = {}
    patients: set[str] = set()
    for pair in pair_rows:
        anchor = pair["scan_t1"]
        companion = pair["scan_t2"]
        patient = pair["patient_group_id"]
        if anchor not in scans or companion not in scans:
            raise RuntimeError(f"Pair outside frozen split: {patient}")
        if anchor in index or patient in patients:
            raise RuntimeError(f"Pair assigned more than once: {patient}")
        index[anchor] = pair
        patients.add(patient)
    return index


def build_epoch_items(
    split_rows: list[dict[str, str]], pair_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    anchors = build_anchor_pair_index(pair_rows, split_rows)
    items: list[dict[str, Any]] = []
    for row in split_rows:
        if row["scan_id"] in anchors:
            item = paired_item(anchors[row["scan_id"]], split_rows, PROJECT)
            item["is_temporal_anchor"] = True
            items.append(item)
        else:
            item = scan_item(row, PROJECT)
            item["is_temporal_anchor"] = False
            items.append(item)
    if len(items) != 792 or sum(bool(item["is_temporal_anchor"]) for item in items) != 68:
        raise RuntimeError("B2 exposure construction failed")
    return items


class B2TrainTransform:
    def __init__(self, single_transform: Any, pair_transform: Any) -> None:
        self.single_transform = single_transform
        self.pair_transform = pair_transform

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        if item["is_temporal_anchor"]:
            return self.pair_transform(item)
        return self.single_transform(item)


def temporal_mask_counts(target_t1: torch.Tensor, target_t2: torch.Tensor) -> tuple[int, int]:
    et_t1 = target_t1[:, 0:1] > 0.5
    et_t2 = target_t2[:, 0:1] > 0.5
    roi = (target_t1[:, 2:3] > 0.5) | (target_t2[:, 2:3] > 0.5)
    stable = ((et_t1 == et_t2) & roi).to(torch.float32).sum()
    changed = ((et_t1 != et_t2) & roi).to(torch.float32).sum()
    return int(stable.detach().item()), int(changed.detach().item())


def combine_b2_losses(
    segmentation_loss: torch.Tensor,
    temporal_loss: torch.Tensor,
    lambda_temporal: float,
) -> torch.Tensor:
    if not math.isfinite(lambda_temporal) or lambda_temporal <= 0:
        raise ValueError("lambda_temporal must be finite and positive")
    return segmentation_loss + lambda_temporal * temporal_loss


def calculate_lambda_temporal(
    segmentation_losses: list[float], temporal_losses: list[float], epsilon: float = 1e-8
) -> tuple[float, dict[str, float]]:
    if not segmentation_losses or len(segmentation_losses) != len(temporal_losses):
        raise ValueError("Calibration losses must be non-empty and paired")
    values = np.asarray(temporal_losses, dtype=np.float64)
    segmentation = np.asarray(segmentation_losses, dtype=np.float64)
    median_temporal = float(np.median(values))
    if not np.isfinite(values).all() or not np.isfinite(segmentation).all():
        raise RuntimeError("Non-finite TRAIN calibration loss")
    if median_temporal <= epsilon:
        raise RuntimeError("Degenerate median TRAIN temporal loss; refusing to invent lambda")
    raw_lambda = 0.10 * float(np.median(segmentation)) / (median_temporal + epsilon)
    if not math.isfinite(raw_lambda) or raw_lambda <= 0:
        raise RuntimeError(f"Invalid calculated lambda_temporal: {raw_lambda}")
    statistics = {
        "median_L_seg": float(np.median(segmentation)),
        "mean_L_seg": float(np.mean(segmentation)),
        "median_L_temp": median_temporal,
        "mean_L_temp": float(np.mean(values)),
        "P25_L_temp": float(np.percentile(values, 25)),
        "P75_L_temp": float(np.percentile(values, 75)),
    }
    return raw_lambda, statistics


def b2_config(lambda_temporal: float, num_workers: int, ministep: int) -> dict[str, Any]:
    return {
        "experiment": "B2 — ET Residual Refinement plus Longitudinal Supervision",
        "initialization": "B0 checkpoint plus fresh adapter and gamma=0",
        "backbone_frozen": True,
        "backbone_mode": "eval",
        "adapter_mode": "train",
        "train_scans": 792,
        "train_pairs": 68,
        "validation_scans": 204,
        "validation_mode": "single-scan inference",
        "batch_size": 1,
        "epochs_maximum": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING,
        "seed": SEED,
        "crop": [224, 224, 144],
        "validation_roi": [240, 240, 160],
        "validation_overlap": 0.5,
        "loss": "MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5)",
        "temporal_loss": "stable ET prediction L1 inside union-WT; FP32 reduction",
        "optimizer": "Adam",
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "optimizer_scope": "gamma and et_refinement only",
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": MAX_EPOCHS,
        "precision": "CUDA AMP plus corrected GradScaler handling",
        "lambda_temporal": lambda_temporal,
        "lambda_hierarchy": 0.0,
        "longitudinal_data_used_for_training_only": True,
        "companion_segmentation_loss": False,
        "normal_segmentation_exposures_per_epoch": 792,
        "temporal_pair_exposures_per_epoch": 68,
        "num_workers": num_workers,
        "cache_ministep": ministep,
        "test_access": False,
    }


def verify_b2_integrity() -> dict[str, Any]:
    base = b1.verify_integrity()
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != SPLIT_SHA256:
        raise RuntimeError("Frozen split changed")
    train_pairs = load_pair_manifest("train")
    val_pairs = load_pair_manifest("val")
    if b1.sha256(B1_CHECKPOINT) != B1_CHECKPOINT_SHA256:
        raise RuntimeError("Frozen B1 checkpoint changed")
    b1_summary = json.loads(B1_SUMMARY.read_text())
    observed_b1 = b1_summary["final_validation"]["B1"]
    if abs(observed_b1["ET_Dice"] - B1_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B1 reference result changed")
    return {
        **base,
        "B0_checkpoint_verified": True,
        "B0_sha256": EXPECTED_BASELINE_SHA256,
        "B1_reference_preserved": True,
        "B1_checkpoint_sha256": B1_CHECKPOINT_SHA256,
        "B1_summary_sha256": b1.sha256(B1_SUMMARY),
        "frozen_split_sha256": SPLIT_SHA256,
        "train_pair_manifest_sha256": TRAIN_PAIR_SHA256,
        "validation_pair_manifest_sha256": VAL_PAIR_SHA256,
        "train_pairs": len(train_pairs),
        "validation_pairs": len(val_pairs),
        "B0_modified": False,
        "B1_modified": False,
        "test_manifest_read": False,
        "test_samples_accessed": 0,
    }


def initialization_equivalence(train_data: list[dict[str, Any]], transform: Any) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    model = b1.build_b1_model("cuda").eval()
    model.record_diagnostics = False
    with torch.no_grad():
        baseline = model.backbone(image)
        proposed = model(image)
    differences = (proposed - baseline).abs().flatten(start_dim=2).amax(dim=2)[0]
    payload = {
        "subject": batch["subject"][0],
        "ET_max_absolute_difference": float(differences[0]),
        "TC_max_absolute_difference": float(differences[1]),
        "WT_max_absolute_difference": float(differences[2]),
        "gamma": float(model.gamma.detach()),
        "tanh_gamma": float(torch.tanh(model.gamma.detach())),
        "tolerance": 1e-6,
        "passed": bool(torch.all(differences <= 1e-6)),
    }
    if not payload["passed"]:
        raise RuntimeError(f"B2 initialization is not B0-equivalent: {payload}")
    del model, image, baseline, proposed
    torch.cuda.empty_cache()
    return payload


def temporal_gradient_probe(
    train_rows: list[dict[str, str]], pair_rows: list[dict[str, str]], transform: Any
) -> dict[str, Any]:
    item = paired_item(pair_rows[0], train_rows, PROJECT)
    transformed = transform(item)
    anchor_image = transformed["anchor_image"].unsqueeze(0).cuda()
    companion_image = transformed["companion_image"].unsqueeze(0).cuda()
    anchor_label = transformed["anchor_label"].unsqueeze(0).cuda()
    companion_label = transformed["companion_label"].unsqueeze(0).cuda()
    model = b1.build_b1_model("cuda").train()
    model.record_diagnostics = False
    temporal_gradients: list[dict[str, float]] = []
    for step in range(2):
        model.zero_grad(set_to_none=True)
        anchor_logits = model(anchor_image)
        companion_logits = model(companion_image)
        temporal = change_aware_temporal_loss(
            torch.sigmoid(anchor_logits), torch.sigmoid(companion_logits),
            anchor_label, companion_label,
        )
        temporal.backward()
        gamma_gradient = float(model.gamma.grad.detach())
        adapter_gradient = float(sum(
            parameter.grad.detach().abs().sum()
            for parameter in model.et_refinement.parameters()
            if parameter.grad is not None
        ))
        temporal_gradients.append({
            "step": step + 1,
            "temporal_loss": float(temporal.detach()),
            "gamma_gradient_abs": abs(gamma_gradient),
            "adapter_gradient_abs_sum": adapter_gradient,
        })
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("Temporal loss created frozen-backbone gradients")
        if step == 0:
            if not math.isfinite(gamma_gradient) or gamma_gradient == 0:
                raise RuntimeError("Temporal loss did not reach gamma")
            with torch.no_grad():
                model.gamma.add_(-1e-3 * gamma_gradient)
    if temporal_gradients[1]["adapter_gradient_abs_sum"] <= 0:
        raise RuntimeError("Temporal loss did not reach ET adapter after gate opened")
    del model, anchor_image, companion_image, anchor_label, companion_label
    torch.cuda.empty_cache()
    return {
        "pair_id": pair_rows[0]["patient_group_id"],
        "steps": temporal_gradients,
        "backbone_gradients": False,
        "passed": True,
    }


def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B2 {RUN_TAG}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything()
    integrity = verify_b2_integrity()
    train_data, train_rows = b1.load_split("train")
    pair_rows = load_pair_manifest("train")
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    pair_transform = get_paired_train_transform((224, 224, 144))
    model = b1.build_b1_model("cpu")
    optimizer = b1.create_b1_optimizer(model)
    parameters = b1.parameter_report(model, optimizer)
    parameters["backbone_mode_during_B2_training"] = "eval"
    parameters["adapter_mode_during_B2_training"] = "train"
    epoch_items = build_epoch_items(train_rows, pair_rows)
    exposure = {
        "normal_segmentation_exposures": len(epoch_items),
        "temporal_anchor_exposures": sum(bool(item["is_temporal_anchor"]) for item in epoch_items),
        "companion_segmentation_losses_in_anchor_steps": 0,
        "unique_temporal_patients": len({row["patient_group_id"] for row in pair_rows}),
        "passed": len(epoch_items) == 792 and len(pair_rows) == 68,
    }
    equivalence = initialization_equivalence(train_data, train_transform)
    gradients = temporal_gradient_probe(train_rows, pair_rows, pair_transform)
    payload = {
        "status": "passed",
        "integrity": integrity,
        "parameters": parameters,
        "initialization_equivalence": equivalence,
        "exposure_audit": exposure,
        "temporal_gradient_probe": gradients,
        "lambda_hierarchy": 0.0,
        "validation_used_for_lambda_selection": False,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "integrity.json", integrity)
    b1.write_json(RESULT_ROOT / "environment.json", b1.environment_report())
    b1.write_json(RESULT_ROOT / "seed_initialization.json", b1.seed_everything())
    b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
    b1.write_json(RESULT_ROOT / "initialization_equivalence.json", equivalence)
    b1.write_json(RESULT_ROOT / "exposure_audit.json", exposure)
    b1.write_json(RESULT_ROOT / "temporal_gradient_preflight.json", gradients)
    b1.write_json(RESULT_ROOT / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    preflight = RESULT_ROOT / "preflight.json"
    if not preflight.is_file() or json.loads(preflight.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B2 preflight is required before calibration")
    if CALIBRATION_PATH.exists() or (RESULT_ROOT / "lambda_calibration.json").exists():
        raise RuntimeError("Refusing to overwrite lambda calibration")
    b1.seed_everything()
    _, train_rows = b1.load_split("train")
    pair_rows = training_calibration_pairs("train", load_pair_manifest("train"))
    pair_items = [paired_item(pair, train_rows, PROJECT) for pair in pair_rows]
    transform = get_paired_train_transform((224, 224, 144))
    model = b1.build_b1_model("cuda").train()
    model.record_diagnostics = False
    criterion = b1.loss_function()
    segmentation_losses: list[float] = []
    temporal_losses: list[float] = []
    stable_counts: list[int] = []
    changed_counts: list[int] = []
    boundaries = np.linspace(0, len(pair_items), args.ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(
                pair_items, transform, boundaries[chunk], boundaries[chunk + 1],
                args.num_workers, False,
            )
            for batch in loader:
                anchor_image = batch["anchor_image"].cuda()
                companion_image = batch["companion_image"].cuda()
                anchor_label = batch["anchor_label"].cuda()
                companion_label = batch["companion_label"].cuda()
                with torch.amp.autocast("cuda"):
                    anchor_logits = model(anchor_image)
                    companion_logits = model(companion_image)
                    segmentation = criterion(anchor_logits, anchor_label)
                    temporal = change_aware_temporal_loss(
                        torch.sigmoid(anchor_logits), torch.sigmoid(companion_logits),
                        anchor_label, companion_label,
                    )
                stable, changed = temporal_mask_counts(anchor_label, companion_label)
                segmentation_losses.append(float(segmentation.detach()))
                temporal_losses.append(float(temporal.detach()))
                stable_counts.append(stable)
                changed_counts.append(changed)
    raw_lambda, statistics = calculate_lambda_temporal(segmentation_losses, temporal_losses)
    payload = {
        "status": "completed",
        "calibration_source": "TRAIN ONLY",
        "number_of_calibration_pairs": len(pair_rows),
        "pair_ids": [row["patient_group_id"] for row in pair_rows],
        **statistics,
        "raw_calculated_lambda": raw_lambda,
        "final_lambda": raw_lambda,
        "target_initial_weighted_temporal_fraction": 0.10,
        "observed_median_weighted_temporal_fraction": (
            raw_lambda * statistics["median_L_temp"] / statistics["median_L_seg"]
        ),
        "mean_stable_ET_ROI_voxels": float(np.mean(stable_counts)),
        "median_stable_ET_ROI_voxels": float(np.median(stable_counts)),
        "mean_changed_ET_voxels": float(np.mean(changed_counts)),
        "median_changed_ET_voxels": float(np.median(changed_counts)),
        "zero_valid_stable_ROI_pairs": sum(count == 0 for count in stable_counts),
        "validation_scans_used": 0,
        "validation_used_for_lambda_selection": False,
        "test_samples_accessed": 0,
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "train_pair_manifest_sha256": TRAIN_PAIR_SHA256,
        "seed": SEED,
    }
    b1.write_json(CALIBRATION_PATH, payload)
    b1.write_json(RESULT_ROOT / "lambda_calibration.json", payload)
    print(json.dumps(payload, indent=2), flush=True)
    return payload



def history_fields() -> list[str]:
    return [
        "epoch", "train_total_loss", "train_segmentation_loss",
        "train_temporal_loss", "weighted_temporal_contribution",
        "temporal_pairs_seen", "temporal_pairs_used", "temporal_pairs_skipped",
        "temporal_loss_mean", "temporal_loss_median",
        "stable_roi_voxels_mean", "stable_roi_voxels_median",
        "changed_et_voxels_mean", "changed_et_voxels_median",
        "zero_valid_stable_roi_pairs",
        "validation_loss", "validation_et_dice", "validation_tc_dice",
        "validation_wt_dice", "validation_mean_dice",
        "gamma", "tanh_gamma", "residual_mean", "residual_std",
        "residual_abs_mean", "residual_max_abs", "lambda_temporal",
        "lambda_hierarchy", "learning_rate", "epoch_time_seconds",
        "peak_allocated_vram_bytes", "peak_reserved_vram_bytes",
        "amp_initial_scale", "amp_minimum_scale", "amp_maximum_scale",
        "amp_final_scale", "amp_overflow_steps", "optimizer_steps_skipped",
        "nonfinite_loss_steps",
    ]


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def checkpoint_payload(
    model: LETRSeg,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metrics: dict[str, float],
    config: dict[str, Any],
    consecutive_overflows: int,
) -> dict[str, Any]:
    return {
        "format": "LETR-Seg-B2-v1",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(),
        "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "best_validation_metrics": best_metrics,
        "lambda_temporal": config["lambda_temporal"],
        "lambda_hierarchy": 0.0,
        "config": config,
        "B0_checkpoint": str(b1.DEFAULT_BASELINE_CHECKPOINT),
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "B1_reference_checkpoint_sha256": B1_CHECKPOINT_SHA256,
        "frozen_split_sha256": SPLIT_SHA256,
        "train_pair_manifest_sha256": TRAIN_PAIR_SHA256,
        "consecutive_amp_overflows": consecutive_overflows,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "pytorch_cpu": torch.get_rng_state(),
            "pytorch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "test_samples_accessed": 0,
    }


def save_b2_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_b2_checkpoint(
    path: str | Path,
    model: LETRSeg,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B2-v1":
        raise RuntimeError("Unsupported B2 checkpoint format")
    if payload.get("B0_checkpoint_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("B2 checkpoint references the wrong B0 checkpoint")
    if payload.get("frozen_split_sha256") != SPLIT_SHA256:
        raise RuntimeError("B2 checkpoint references the wrong split")
    if payload.get("train_pair_manifest_sha256") != TRAIN_PAIR_SHA256:
        raise RuntimeError("B2 checkpoint references the wrong TRAIN pairs")
    if payload.get("lambda_hierarchy") != 0.0:
        raise RuntimeError("B2 checkpoint has hierarchy enabled")
    model.load_state_dict(payload["model_state_dict"])
    model.freeze_backbone_for_b1()
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_b2_rng_state(payload: dict[str, Any]) -> None:
    state = payload.get("rng_state")
    if state is None:
        raise RuntimeError("Exact B2 resume requires complete RNG state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def load_frozen_calibration() -> dict[str, Any]:
    if not CALIBRATION_PATH.is_file():
        raise RuntimeError("TRAIN-only lambda calibration is missing")
    calibration = json.loads(CALIBRATION_PATH.read_text())
    if calibration.get("calibration_source") != "TRAIN ONLY":
        raise RuntimeError("Lambda calibration source is not TRAIN ONLY")
    if calibration.get("validation_used_for_lambda_selection") is not False:
        raise RuntimeError("Validation was used for lambda selection")
    if calibration.get("number_of_calibration_pairs") != 68:
        raise RuntimeError("Lambda calibration does not contain all 68 TRAIN pairs")
    if calibration.get("train_pair_manifest_sha256") != TRAIN_PAIR_SHA256:
        raise RuntimeError("Lambda calibration references changed TRAIN pairs")
    value = float(calibration["final_lambda"])
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("Frozen lambda_temporal is invalid")
    return calibration


def train_b2(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = RESULT_ROOT / "preflight.json"
    if not preflight_path.is_file() or json.loads(preflight_path.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B2 preflight is required")
    calibration = load_frozen_calibration()
    lambda_temporal = float(calibration["final_lambda"])
    history_path = RESULT_ROOT / "training_history.csv"
    resuming = args.resume_from is not None
    if resuming:
        if not history_path.is_file() or not CHECKPOINT_ROOT.is_dir():
            raise RuntimeError(f"Cannot resume incomplete B2 structure {RUN_TAG}")
        if not args.resume_from.is_file():
            raise RuntimeError(f"Resume checkpoint does not exist: {args.resume_from}")
    else:
        if history_path.exists() or CHECKPOINT_ROOT.exists():
            raise RuntimeError(f"Refusing to overwrite B2 training {RUN_TAG}")
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)

    b1.seed_everything()
    train_data, train_rows = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    pair_rows = load_pair_manifest("train")
    epoch_items = build_epoch_items(train_rows, pair_rows)
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    paired_transform = get_paired_train_transform((224, 224, 144))
    mixed_transform = B2TrainTransform(train_transform, paired_transform)
    model = b1.build_b1_model("cuda")
    optimizer = b1.create_b1_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = b1.loss_function()
    config = b2_config(lambda_temporal, args.num_workers, args.ministep)
    parameters = b1.parameter_report(model, optimizer)
    if config["lambda_hierarchy"] != 0.0:
        raise RuntimeError("Hierarchy must remain off in B2")
    if float(model.gamma.detach()) != 0.0 and not resuming:
        raise RuntimeError("Fresh B2 gamma is not zero")
    torch.backends.cudnn.benchmark = True
    log_path = RESULT_ROOT / "training.log"
    amp_events_path = RESULT_ROOT / "amp_scale_events.csv"
    amp_event_fields = [
        "epoch", "step", "scale_before", "scale_after",
        "amp_overflow", "optimizer_step_skipped",
    ]

    start_epoch = 1
    best_metric = -math.inf
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epoch_times: list[float] = []
    overall_peak_allocated = 0
    overall_peak_reserved = 0
    initial_amp_scale = float(scaler.get_scale())
    minimum_amp_scale = initial_amp_scale
    maximum_amp_scale = initial_amp_scale
    amp_overflow_steps_total = 0
    optimizer_steps_skipped_total = 0
    nonfinite_loss_steps_total = 0
    consecutive_overflows = 0

    if resuming:
        payload = load_b2_checkpoint(
            args.resume_from, model, optimizer, scheduler, scaler
        )
        if payload.get("config") != config:
            raise RuntimeError("Resume checkpoint configuration does not match B2")
        if float(payload["lambda_temporal"]) != lambda_temporal:
            raise RuntimeError("Resume attempted with changed lambda_temporal")
        with history_path.open(encoding="utf-8", newline="") as handle:
            previous_rows = list(csv.DictReader(handle))
        checkpoint_epoch = int(payload["epoch"])
        if not previous_rows or int(previous_rows[-1]["epoch"]) != checkpoint_epoch:
            raise RuntimeError("B2 checkpoint epoch does not match history")
        start_epoch = checkpoint_epoch + 1
        if start_epoch > MAX_EPOCHS:
            raise RuntimeError("B2 checkpoint already reached maximum epoch")
        best_metrics = payload["best_validation_metrics"]
        best_epoch = int(best_metrics["epoch"])
        best_metric = float(best_metrics["Mean_Dice"])
        epoch_times = [float(row["epoch_time_seconds"]) for row in previous_rows]
        overall_peak_allocated = max(int(row["peak_allocated_vram_bytes"]) for row in previous_rows)
        overall_peak_reserved = max(int(row["peak_reserved_vram_bytes"]) for row in previous_rows)
        initial_amp_scale = float(previous_rows[0]["amp_initial_scale"])
        minimum_amp_scale = min(float(row["amp_minimum_scale"]) for row in previous_rows)
        maximum_amp_scale = max(float(row["amp_maximum_scale"]) for row in previous_rows)
        amp_overflow_steps_total = sum(int(row["amp_overflow_steps"]) for row in previous_rows)
        optimizer_steps_skipped_total = sum(int(row["optimizer_steps_skipped"]) for row in previous_rows)
        nonfinite_loss_steps_total = sum(int(row["nonfinite_loss_steps"]) for row in previous_rows)
        consecutive_overflows = int(payload["consecutive_amp_overflows"])
        restore_b2_rng_state(payload)
        message = (
            f"resuming checkpoint={args.resume_from} completed_epoch={checkpoint_epoch} "
            f"next_epoch={start_epoch} lambda_temporal={lambda_temporal:.12g}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    else:
        b1.write_json(RESULT_ROOT / "config.json", config)
        b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
        message = (
            f"starting B2 epoch=1 scans=792 temporal_pairs=68 "
            f"lambda_temporal={lambda_temporal:.12g} lambda_hierarchy=0"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_started = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        torch.cuda.reset_peak_memory_stats()
        model.train()
        if model.backbone.training or not model.et_refinement.training:
            raise RuntimeError("B2 module modes are incorrect")
        total_sum = 0.0
        segmentation_sum = 0.0
        temporal_sum = 0.0
        steps = 0
        temporal_values: list[float] = []
        stable_counts: list[int] = []
        changed_counts: list[int] = []
        temporal_patients: set[str] = set()
        epoch_initial_scale = float(scaler.get_scale())
        epoch_minimum_scale = epoch_initial_scale
        epoch_maximum_scale = epoch_initial_scale
        epoch_overflow_steps = 0
        epoch_skipped_steps = 0
        epoch_nonfinite_loss_steps = 0
        boundaries = np.linspace(0, len(epoch_items), args.ministep).astype(int)

        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(
                epoch_items, mixed_transform, boundaries[chunk], boundaries[chunk + 1],
                args.num_workers, True,
            )
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                if "anchor_image" in batch:
                    anchor_image = batch["anchor_image"].cuda()
                    companion_image = batch["companion_image"].cuda()
                    anchor_label = batch["anchor_label"].cuda()
                    companion_label = batch["companion_label"].cuda()
                    with torch.amp.autocast("cuda"):
                        anchor_logits = model(anchor_image)
                        companion_logits = model(companion_image)
                        segmentation = criterion(anchor_logits, anchor_label)
                        temporal = change_aware_temporal_loss(
                            torch.sigmoid(anchor_logits), torch.sigmoid(companion_logits),
                            anchor_label, companion_label,
                        )
                        total = combine_b2_losses(
                            segmentation, temporal, lambda_temporal
                        )
                    stable_count, changed_count = temporal_mask_counts(
                        anchor_label, companion_label
                    )
                    patient = batch["patient_group_id"][0]
                    if patient in temporal_patients:
                        raise RuntimeError(f"Temporal pair repeated in epoch: {patient}")
                    temporal_patients.add(patient)
                    temporal_value = float(temporal.detach())
                    temporal_values.append(temporal_value)
                    stable_counts.append(stable_count)
                    changed_counts.append(changed_count)
                    temporal_sum += temporal_value
                else:
                    image = batch["image"].cuda()
                    target = batch["label"].cuda()
                    with torch.amp.autocast("cuda"):
                        logits = model(image)
                        segmentation = criterion(logits, target)
                        temporal = torch.zeros((), device="cuda", dtype=torch.float32)
                        total = segmentation

                if not torch.isfinite(total):
                    epoch_nonfinite_loss_steps += 1
                    nonfinite_loss_steps_total += 1
                    raise RuntimeError(f"Non-finite B2 loss at epoch {epoch}, step {steps + 1}")
                scaler.scale(total).backward()
                if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                    raise RuntimeError("Frozen B0 backbone received B2 gradients")
                amp = b1.finish_amp_optimizer_step(
                    model, optimizer, scaler,
                    consecutive_overflows=consecutive_overflows,
                )
                consecutive_overflows = amp["consecutive_overflows"]
                epoch_minimum_scale = min(epoch_minimum_scale, amp["scale_after"])
                epoch_maximum_scale = max(epoch_maximum_scale, amp["scale_after"])
                minimum_amp_scale = min(minimum_amp_scale, amp["scale_after"])
                maximum_amp_scale = max(maximum_amp_scale, amp["scale_after"])
                if amp["amp_overflow"]:
                    epoch_overflow_steps += 1
                    amp_overflow_steps_total += 1
                if amp["optimizer_step_skipped"]:
                    epoch_skipped_steps += 1
                    optimizer_steps_skipped_total += 1
                if amp["scale_changed"]:
                    append_csv(amp_events_path, amp_event_fields, {
                        "epoch": epoch,
                        "step": steps + 1,
                        "scale_before": amp["scale_before"],
                        "scale_after": amp["scale_after"],
                        "amp_overflow": amp["amp_overflow"],
                        "optimizer_step_skipped": amp["optimizer_step_skipped"],
                    })
                total_sum += float(total.detach())
                segmentation_sum += float(segmentation.detach())
                steps += 1

        if steps != 792:
            raise RuntimeError(f"Expected 792 segmentation exposures, got {steps}")
        if len(temporal_values) != 68 or len(temporal_patients) != 68:
            raise RuntimeError(
                f"Expected one temporal contribution for 68 patients, got "
                f"{len(temporal_values)}/{len(temporal_patients)}"
            )
        scheduler.step()
        validation = b1.validate_epoch(
            model, val_data, eval_transform, post_transform, criterion,
            args.num_workers, args.ministep,
        )
        epoch_time = time.perf_counter() - epoch_started
        epoch_times.append(epoch_time)
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        overall_peak_allocated = max(overall_peak_allocated, allocated)
        overall_peak_reserved = max(overall_peak_reserved, reserved)
        zero_stable = sum(count == 0 for count in stable_counts)
        row = {
            "epoch": epoch,
            "train_total_loss": total_sum / steps,
            "train_segmentation_loss": segmentation_sum / steps,
            "train_temporal_loss": temporal_sum / len(temporal_values),
            "weighted_temporal_contribution": lambda_temporal * temporal_sum / steps,
            "temporal_pairs_seen": len(temporal_values),
            "temporal_pairs_used": len(temporal_values) - zero_stable,
            "temporal_pairs_skipped": zero_stable,
            "temporal_loss_mean": float(np.mean(temporal_values)),
            "temporal_loss_median": float(np.median(temporal_values)),
            "stable_roi_voxels_mean": float(np.mean(stable_counts)),
            "stable_roi_voxels_median": float(np.median(stable_counts)),
            "changed_et_voxels_mean": float(np.mean(changed_counts)),
            "changed_et_voxels_median": float(np.median(changed_counts)),
            "zero_valid_stable_roi_pairs": zero_stable,
            **validation,
            "gamma": float(model.gamma.detach()),
            "tanh_gamma": float(torch.tanh(model.gamma.detach())),
            "lambda_temporal": lambda_temporal,
            "lambda_hierarchy": 0.0,
            "learning_rate": epoch_lr,
            "epoch_time_seconds": epoch_time,
            "peak_allocated_vram_bytes": allocated,
            "peak_reserved_vram_bytes": reserved,
            "amp_initial_scale": epoch_initial_scale,
            "amp_minimum_scale": epoch_minimum_scale,
            "amp_maximum_scale": epoch_maximum_scale,
            "amp_final_scale": float(scaler.get_scale()),
            "amp_overflow_steps": epoch_overflow_steps,
            "optimizer_steps_skipped": epoch_skipped_steps,
            "nonfinite_loss_steps": epoch_nonfinite_loss_steps,
        }
        append_csv(history_path, history_fields(), row)
        improved = validation["validation_mean_dice"] > best_metric
        if improved:
            best_metric = validation["validation_mean_dice"]
            best_epoch = epoch
            best_metrics = {
                "epoch": epoch,
                "ET_Dice": validation["validation_et_dice"],
                "TC_Dice": validation["validation_tc_dice"],
                "WT_Dice": validation["validation_wt_dice"],
                "Mean_Dice": validation["validation_mean_dice"],
            }
        payload = checkpoint_payload(
            model, optimizer, scheduler, scaler, epoch, best_metrics, config,
            consecutive_overflows,
        )
        save_b2_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved:
            save_b2_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (
            f"epoch={epoch} total={row['train_total_loss']:.8f} "
            f"seg={row['train_segmentation_loss']:.8f} "
            f"temp={row['train_temporal_loss']:.8f} "
            f"weighted_temp={row['weighted_temporal_contribution']:.8f} "
            f"pairs={len(temporal_values)} skipped={zero_stable} "
            f"ET={validation['validation_et_dice']:.8f} "
            f"TC={validation['validation_tc_dice']:.8f} "
            f"WT={validation['validation_wt_dice']:.8f} "
            f"mean={validation['validation_mean_dice']:.8f} "
            f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} "
            f"lambda_T={lambda_temporal:.8g} amp_scale={row['amp_final_scale']:.0f} "
            f"amp_overflows={epoch_overflow_steps} seconds={epoch_time:.1f} "
            f"best_epoch={best_epoch}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        if epoch - best_epoch == EARLY_STOPPING:
            print(f"early_stopping epoch={epoch}", flush=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"early_stopping epoch={epoch}\n")
            break

    summary = {
        "status": "training_completed",
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "final_epoch": epoch,
        "early_stopping_triggered": epoch < MAX_EPOCHS,
        "final_train_total_loss": row["train_total_loss"],
        "final_train_segmentation_loss": row["train_segmentation_loss"],
        "final_train_temporal_loss": row["train_temporal_loss"],
        "final_weighted_temporal_contribution": row["weighted_temporal_contribution"],
        "initial_gamma": 0.0,
        "final_gamma": row["gamma"],
        "final_tanh_gamma": row["tanh_gamma"],
        "training_time_seconds": float(sum(epoch_times)),
        "mean_epoch_seconds": float(np.mean(epoch_times)),
        "peak_allocated_vram_bytes": overall_peak_allocated,
        "peak_reserved_vram_bytes": overall_peak_reserved,
        "nan_count": 0,
        "inf_count": 0,
        "initial_amp_scale": initial_amp_scale,
        "minimum_amp_scale": minimum_amp_scale,
        "maximum_amp_scale": maximum_amp_scale,
        "final_amp_scale": float(scaler.get_scale()),
        "amp_overflow_steps": amp_overflow_steps_total,
        "optimizer_steps_skipped": optimizer_steps_skipped_total,
        "nonfinite_loss_steps": nonfinite_loss_steps_total,
        "nonfinite_final_weights": not b1.parameters_are_finite(model),
        "best_validation_during_training": best_metrics,
        "lambda_temporal": lambda_temporal,
        "lambda_hierarchy": 0.0,
        "normal_segmentation_exposures_per_epoch": 792,
        "temporal_pair_exposures_per_epoch": 68,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "training_summary.json", summary)
    return summary


def load_b1_reference_model(device: str = "cuda") -> LETRSeg:
    if b1.sha256(B1_CHECKPOINT) != B1_CHECKPOINT_SHA256:
        raise RuntimeError("Frozen B1 checkpoint changed before final validation")
    model = b1.build_b1_model(device)
    b1.load_b1_checkpoint(B1_CHECKPOINT, model)
    model.eval()
    model.record_diagnostics = False
    return model


def subgroup_et_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_for(subset: list[dict[str, Any]], key: str) -> float:
        values = [float(row[key]) for row in subset if np.isfinite(float(row[key]))]
        return float(np.mean(values)) if values else float("nan")

    paired = [row for row in rows if row["paired_patient"]]
    single = [row for row in rows if not row["paired_patient"]]
    return {
        "secondary_analysis_only": True,
        "paired_patient_validation_scans": len(paired),
        "single_timepoint_validation_scans": len(single),
        "paired_patient_ET_Dice": {
            "B0": mean_for(paired, "B0_ET_Dice"),
            "B1": mean_for(paired, "B1_ET_Dice"),
            "B2": mean_for(paired, "B2_ET_Dice"),
        },
        "single_timepoint_ET_Dice": {
            "B0": mean_for(single, "B0_ET_Dice"),
            "B1": mean_for(single, "B1_ET_Dice"),
            "B2": mean_for(single, "B2_ET_Dice"),
        },
        "small_ET_diagnostic_computed": False,
        "small_ET_reason": "Optional analysis deferred; no subgroup used for model selection",
    }


def detailed_b2_validation(
    b2_model: LETRSeg,
    b1_model: LETRSeg,
    val_data: list[dict[str, Any]],
    val_rows: list[dict[str, str]],
    eval_transform: Any,
    post_transform: Any,
    workers: int,
    ministep: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metrics = {
        "B0": DiceMetric(include_background=True, reduction="mean_batch"),
        "B1": DiceMetric(include_background=True, reduction="mean_batch"),
        "B2": DiceMetric(include_background=True, reduction="mean_batch"),
    }
    row_index = {row["scan_id"]: row for row in val_rows}
    paired_groups = {row["patient_group_id"] for row in load_pair_manifest("val")}
    rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    b2_model.eval()
    b1_model.eval()
    with torch.no_grad():
        case_index = 0
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(
                val_data, eval_transform, boundaries[chunk], boundaries[chunk + 1],
                workers, False,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                subject = batch["subject"][0]
                b2_model.record_diagnostics = case_index < 12
                logits = {
                    "B2": inference(image, "cuda", b2_model),
                    "B1": inference(image, "cuda", b1_model),
                    "B0": inference(image, "cuda", b2_model.backbone),
                }
                predictions = {
                    key: [post_transform(item) for item in decollate_batch(value)]
                    for key, value in logits.items()
                }
                for key in ("B0", "B1", "B2"):
                    metrics[key](y_pred=predictions[key], y=target)
                target_et = target[0, 0].cpu()
                b0_et = predictions["B0"][0][0].cpu()
                b1_et = predictions["B1"][0][0].cpu()
                b2_et = predictions["B2"][0][0].cpu()
                b0_dice = b1.binary_dice(b0_et, target_et)
                b1_dice = b1.binary_dice(b1_et, target_et)
                b2_dice = b1.binary_dice(b2_et, target_et)
                group = row_index[subject]["patient_group_id"]
                rows.append({
                    "subject": subject,
                    "patient_group_id": group,
                    "paired_patient": group in paired_groups,
                    "ET_present": bool(target_et.any()),
                    "GT_ET_voxels": int(target_et.sum()),
                    "B0_ET_predicted_voxels": int(b0_et.sum()),
                    "B1_ET_predicted_voxels": int(b1_et.sum()),
                    "B2_ET_predicted_voxels": int(b2_et.sum()),
                    "B0_ET_Dice": b0_dice,
                    "B1_ET_Dice": b1_dice,
                    "B2_ET_Dice": b2_dice,
                    "B2_minus_B1_ET_Dice": (
                        b2_dice - b1_dice
                        if np.isfinite(b2_dice) and np.isfinite(b1_dice) else float("nan")
                    ),
                    "B2_minus_B0_ET_Dice": (
                        b2_dice - b0_dice
                        if np.isfinite(b2_dice) and np.isfinite(b0_dice) else float("nan")
                    ),
                })
                if case_index < 12:
                    residual_rows.append(b2_model.diagnostics().copy())
                case_index += 1
    b2_model.record_diagnostics = False
    aggregate: dict[str, dict[str, float]] = {}
    for key, metric in metrics.items():
        values = [float(value) for value in metric.aggregate()]
        aggregate[key] = {
            "ET_Dice": values[0],
            "TC_Dice": values[1],
            "WT_Dice": values[2],
            "Mean_Dice": float(np.mean(values)),
        }
        metric.reset()
    final = {
        "validation_scans": len(rows),
        **aggregate,
        "reported_frozen_B0": B0_METRICS,
        "reported_frozen_B1": B1_METRICS,
        "residual_diagnostics_fixed_first_12_validation_cases": {
            "mean": float(np.mean([row["et_residual_mean"] for row in residual_rows])),
            "std": float(np.mean([row["et_residual_std"] for row in residual_rows])),
            "mean_absolute_magnitude": float(np.mean([
                row["et_residual_abs_mean"] for row in residual_rows
            ])),
            "max_absolute_magnitude": float(np.max([
                row["et_residual_max_abs"] for row in residual_rows
            ])),
        },
        "ET_present_cases": sum(row["ET_present"] for row in rows),
        "ET_empty_cases": sum(not row["ET_present"] for row in rows),
        "validation_inference": "ordinary single-scan only",
        "validation_companion_required": False,
        "test_samples_accessed": 0,
    }
    return final, rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_b2_qualitative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = [
        row for row in rows
        if row["ET_present"] and np.isfinite(row["B2_minus_B1_ET_Dice"])
    ]
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def add(candidates: list[dict[str, Any]], criterion: str, count: int) -> None:
        added = 0
        for row in candidates:
            if row["subject"] in used:
                continue
            selected.append({"criterion": criterion, **row})
            used.add(row["subject"])
            added += 1
            if added == count:
                break

    add(sorted(present, key=lambda row: row["B2_minus_B1_ET_Dice"], reverse=True),
        "largest B2 improvement over B1", 3)
    add(sorted(present, key=lambda row: row["B2_minus_B1_ET_Dice"]),
        "largest B2 deterioration versus B1", 3)
    add(sorted(present, key=lambda row: row["GT_ET_voxels"]), "small ET", 2)
    median = float(np.median([row["B2_minus_B1_ET_Dice"] for row in present]))
    add(sorted(present, key=lambda row: abs(row["B2_minus_B1_ET_Dice"] - median)),
        "representative", 4)
    if len(selected) < 12:
        add(sorted(present, key=lambda row: row["subject"]), "systematic fill", 12 - len(selected))
    return selected[:12]


def create_b2_qualitative(
    b2_model: LETRSeg,
    b1_model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    selected: list[dict[str, Any]],
) -> None:
    output = RESULT_ROOT / "qualitative"
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "selection.csv", selected)
    index = {item["subject"]: item for item in val_data}
    b2_model.eval()
    b1_model.eval()
    b2_model.record_diagnostics = False
    for rank, row in enumerate(selected, 1):
        transformed = eval_transform(index[row["subject"]])
        image = transformed["image"].unsqueeze(0).cuda()
        target = transformed["label"][0].cpu().bool()
        with torch.no_grad():
            b2_et = post_transform(inference(image, "cuda", b2_model)[0])[0].cpu().bool()
            b1_et = post_transform(inference(image, "cuda", b1_model)[0])[0].cpu().bool()
            b0_et = post_transform(inference(image, "cuda", b2_model.backbone)[0])[0].cpu().bool()
        union = target | b0_et | b1_et | b2_et
        z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        mri = b1.normalize_slice(image[0, 0, :, :, z].float().cpu().numpy())
        panels = [
            (mri, "T1c MRI", "gray"),
            (target[:, :, z], "Ground-truth ET", "Reds"),
            (b0_et[:, :, z], "B0 ET", "Blues"),
            (b1_et[:, :, z], "B1 ET", "Greens"),
            (b2_et[:, :, z], "B2 ET", "Purples"),
            ((b0_et ^ target)[:, :, z], "B0 error", "magma"),
            ((b1_et ^ target)[:, :, z], "B1 error", "magma"),
            ((b2_et ^ target)[:, :, z], "B2 error", "magma"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for axis, (panel, title, cmap) in zip(axes.flat, panels):
            axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"{row['subject']} | {row['criterion']} | "
            f"B0={row['B0_ET_Dice']:.4f} B1={row['B1_ET_Dice']:.4f} "
            f"B2={row['B2_ET_Dice']:.4f}"
        )
        fig.tight_layout()
        fig.savefig(output / f"{rank:02d}_{row['subject']}.png", dpi=140)
        plt.close(fig)


def final_report_markdown(summary: dict[str, Any]) -> str:
    initialization = json.loads((RESULT_ROOT / "initialization_equivalence.json").read_text())
    calibration = json.loads((RESULT_ROOT / "lambda_calibration.json").read_text())
    config = json.loads((RESULT_ROOT / "config.json").read_text())
    parameters = json.loads((RESULT_ROOT / "trainable_parameters.json").read_text())
    best = summary["final_validation"]["B2"]
    subgroup = summary["subgroup_diagnostics"]
    residual = summary["final_validation"]["residual_diagnostics_fixed_first_12_validation_cases"]
    tests = summary["tests"]
    return f"""## A. Integrity

B0 checkpoint verified: YES
B0 SHA256: {EXPECTED_BASELINE_SHA256}
B1 reference result preserved: YES
Frozen split verified: YES
Split SHA256: {SPLIT_SHA256}
B0 modified: NO
B1 modified: NO
Test scans accessed: 0

## B. B2 initialization

Backbone initialized from: checkpoints/segresnet_baseline/run_004/SegResNet_best.pth
Adapter initialized: fresh
Gamma initialized: 0.0
Baseline-equivalence max abs difference:
ET: {initialization['ET_max_absolute_difference']}
TC: {initialization['TC_max_absolute_difference']}
WT: {initialization['WT_max_absolute_difference']}

## C. Lambda calibration

Calibration source: TRAIN ONLY
Number pairs: {calibration['number_of_calibration_pairs']}
Median L_seg: {calibration['median_L_seg']}
Mean L_seg: {calibration['mean_L_seg']}
Median L_temp: {calibration['median_L_temp']}
Mean L_temp: {calibration['mean_L_temp']}
Calculated lambda_temporal: {calibration['raw_calculated_lambda']}
Final lambda_temporal: {calibration['final_lambda']}
Validation used for lambda selection: NO

## D. Configuration

Trainable parameters: {parameters['trainable_parameters']}
Frozen parameters: {parameters['frozen_parameters']}
Optimizer: Adam
LR: 0.0001
Weight decay: 0.00001
Scheduler: CosineAnnealingLR(T_max=100)
Batch size: 1
Maximum epochs: 100
Early stopping: patience 10
Precision: CUDA AMP with corrected overflow handling
Seed: 3
lambda_temporal: {config['lambda_temporal']}
lambda_hierarchy: 0

## E. Training outcome

Completed epochs: {summary['epochs_completed']}
Best epoch: {summary['best_epoch']}
Final train total loss: {summary['final_train_total_loss']}
Final train segmentation loss: {summary['final_train_segmentation_loss']}
Final train temporal loss: {summary['final_train_temporal_loss']}
Initial gamma: 0.0
Best-checkpoint gamma: {summary['best_epoch_gamma']}
Best-checkpoint gate: {summary['best_epoch_tanh_gamma']}
AMP overflow events: {summary['amp_overflow_steps']}
Skipped AMP steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## F. Validation comparison

| Metric | B0 | B1 | B2 |
|---|---:|---:|---:|
| ET Dice | {B0_METRICS['ET_Dice']:.6f} | {B1_METRICS['ET_Dice']:.6f} | {best['ET_Dice']:.6f} |
| TC Dice | {B0_METRICS['TC_Dice']:.6f} | {B1_METRICS['TC_Dice']:.6f} | {best['TC_Dice']:.6f} |
| WT Dice | {B0_METRICS['WT_Dice']:.6f} | {B1_METRICS['WT_Dice']:.6f} | {best['WT_Dice']:.6f} |
| Mean Dice | {B0_METRICS['Mean_Dice']:.6f} | {B1_METRICS['Mean_Dice']:.6f} | {best['Mean_Dice']:.6f} |

B2-B1 ET change: {summary['B2_minus_B1_ET']}
B2-B0 ET change: {summary['B2_minus_B0_ET']}
B2-B1 mean change: {summary['B2_minus_B1_mean']}
B2-B0 mean change: {summary['B2_minus_B0_mean']}
Gap to ET = 0.900: {summary['gap_to_ET_0.900']}

## G. Invariance

TC difference from B0: {summary['TC_difference_from_B0']}
WT difference from B0: {summary['WT_difference_from_B0']}
Invariant within 1e-6: {'YES' if summary['TC_WT_invariant_within_1e-6'] else 'NO'}

## H. Mathematical check

Expected B2-B0 mean change = ΔET/3: {summary['expected_B2_minus_B0_mean']}
Observed: {summary['B2_minus_B0_mean']}
Expected B2-B1 mean change = ΔET/3: {summary['expected_B2_minus_B1_mean']}
Observed: {summary['B2_minus_B1_mean']}

## I. Temporal diagnostics

Train pairs: 68
Pairs contributing each epoch: 68
Mean temporal loss: {summary['best_epoch_temporal_diagnostics']['temporal_loss_mean']}
Median temporal loss: {summary['best_epoch_temporal_diagnostics']['temporal_loss_median']}
Zero-valid-stable-ROI pairs: {summary['best_epoch_temporal_diagnostics']['zero_valid_stable_roi_pairs']}
Stable ROI voxel statistics: mean={summary['best_epoch_temporal_diagnostics']['stable_roi_voxels_mean']}, median={summary['best_epoch_temporal_diagnostics']['stable_roi_voxels_median']}
Change voxel statistics: mean={summary['best_epoch_temporal_diagnostics']['changed_et_voxels_mean']}, median={summary['best_epoch_temporal_diagnostics']['changed_et_voxels_median']}

## J. Subgroup diagnostics

Secondary analysis only.
Paired-patient validation ET Dice: {subgroup['paired_patient_ET_Dice']['B2']}
Single-timepoint validation ET Dice: {subgroup['single_timepoint_ET_Dice']['B2']}
Small-ET: not computed
Medium-ET: not computed
Large-ET: not computed

## K. Gate / residual behavior

gamma: {summary['best_epoch_gamma']}
tanh(gamma): {summary['best_epoch_tanh_gamma']}
residual mean: {residual['mean']}
residual std: {residual['std']}
residual mean abs: {residual['mean_absolute_magnitude']}
residual max abs: {residual['max_absolute_magnitude']}

## L. Checkpoints

Best: {summary['best_checkpoint']}
SHA256: {summary['best_checkpoint_sha256']}
Last: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## M. Tests

Total: {tests['total']}
Passed: {tests['passed']}
Failed: {tests['failed']}

## N. Scientific conclusion

Did longitudinal supervision improve ET beyond B1? {'YES' if summary['B2_minus_B1_ET'] > 0 else 'NO'}
How much additional ET Dice did B2 gain/loss? {summary['B2_minus_B1_ET']}
Did TC/WT remain unchanged? {'YES' if summary['TC_WT_invariant_within_1e-6'] else 'NO'}
Did mean Dice improve? {'YES' if summary['B2_minus_B1_mean'] > 0 else 'NO'}
How far is B2 from ET = 0.900? {summary['gap_to_ET_0.900']}
Does the longitudinal component justify inclusion in FULL LETR-Seg? {'YES' if summary['B2_minus_B1_ET'] > 0 and summary['TC_WT_invariant_within_1e-6'] else 'NO based on this predefined validation criterion'}

Test Dice computed: NO
"""


def finalize_b2(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    b1.seed_everything()
    val_data, val_rows = b1.load_split("val")
    _, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    b2_model = b1.build_b1_model("cuda")
    payload = load_b2_checkpoint(CHECKPOINT_ROOT / "best.pth", b2_model)
    b2_model.eval()
    b1_model = load_b1_reference_model("cuda")
    final, rows = detailed_b2_validation(
        b2_model, b1_model, val_data, val_rows, eval_transform, post_transform,
        args.num_workers, args.ministep,
    )
    write_rows(RESULT_ROOT / "validation_per_case.csv", rows)
    subgroup = subgroup_et_metrics(rows)
    b1.write_json(RESULT_ROOT / "subgroup_diagnostics.json", subgroup)
    selection = select_b2_qualitative(rows)
    create_b2_qualitative(
        b2_model, b1_model, val_data, eval_transform, post_transform, selection
    )

    b2_metrics = final["B2"]
    delta_b0_et = b2_metrics["ET_Dice"] - B0_METRICS["ET_Dice"]
    delta_b1_et = b2_metrics["ET_Dice"] - B1_METRICS["ET_Dice"]
    delta_b0_mean = b2_metrics["Mean_Dice"] - B0_METRICS["Mean_Dice"]
    delta_b1_mean = b2_metrics["Mean_Dice"] - B1_METRICS["Mean_Dice"]
    expected_b0_mean = delta_b0_et / 3.0
    expected_b1_mean = delta_b1_et / 3.0
    tc_difference = b2_metrics["TC_Dice"] - B0_METRICS["TC_Dice"]
    wt_difference = b2_metrics["WT_Dice"] - B0_METRICS["WT_Dice"]
    invariant = abs(tc_difference) <= 1e-6 and abs(wt_difference) <= 1e-6
    if not invariant:
        raise RuntimeError(
            f"B2 TC/WT invariance failed: TC={tc_difference}, WT={wt_difference}"
        )
    if abs(delta_b0_mean - expected_b0_mean) > 1e-6:
        raise RuntimeError("B2-versus-B0 mean consistency failed")
    if abs(delta_b1_mean - expected_b1_mean) > 1e-6:
        raise RuntimeError("B2-versus-B1 mean consistency failed")

    with (RESULT_ROOT / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    best_row = next(row for row in history if int(row["epoch"]) == training["best_epoch"])
    max_et_row = max(history, key=lambda row: float(row["validation_et_dice"]))
    checkpoint_ranking_equivalent = (
        int(max_et_row["epoch"]) == training["best_epoch"]
        or abs(
            float(max_et_row["validation_et_dice"])
            - float(best_row["validation_et_dice"])
        ) <= 1e-6
    )
    if not checkpoint_ranking_equivalent:
        raise RuntimeError("Validation mean and ET checkpoint rankings are not equivalent")
    tests_path = RESULT_ROOT / "tests_summary.json"
    tests = (
        json.loads(tests_path.read_text())
        if tests_path.is_file()
        else {"total": 0, "passed": 0, "failed": 0}
    )
    summary = {
        **training,
        "status": "completed",
        "best_checkpoint_epoch": payload["epoch"],
        "final_validation": final,
        "subgroup_diagnostics": subgroup,
        "B2_minus_B1_ET": delta_b1_et,
        "B2_minus_B0_ET": delta_b0_et,
        "B2_minus_B1_mean": delta_b1_mean,
        "B2_minus_B0_mean": delta_b0_mean,
        "expected_B2_minus_B0_mean": expected_b0_mean,
        "expected_B2_minus_B1_mean": expected_b1_mean,
        "B2_minus_B0_mean_consistency_error": delta_b0_mean - expected_b0_mean,
        "B2_minus_B1_mean_consistency_error": delta_b1_mean - expected_b1_mean,
        "gap_to_ET_0.900": 0.900000 - b2_metrics["ET_Dice"],
        "TC_difference_from_B0": tc_difference,
        "WT_difference_from_B0": wt_difference,
        "TC_WT_invariant_within_1e-6": invariant,
        "checkpoint_mean_ET_ranking_equivalent": checkpoint_ranking_equivalent,
        "best_epoch_gamma": float(best_row["gamma"]),
        "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]),
        "best_epoch_temporal_diagnostics": {
            key: float(best_row[key]) if key not in {"zero_valid_stable_roi_pairs"} else int(best_row[key])
            for key in (
                "temporal_loss_mean", "temporal_loss_median",
                "stable_roi_voxels_mean", "stable_roi_voxels_median",
                "changed_et_voxels_mean", "changed_et_voxels_median",
                "zero_valid_stable_roi_pairs",
            )
        },
        "best_checkpoint": str(CHECKPOINT_ROOT / "best.pth"),
        "best_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "best.pth"),
        "last_checkpoint": str(CHECKPOINT_ROOT / "last.pth"),
        "last_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "last.pth"),
        "qualitative_cases": len(selection),
        "tests": tests,
        "B0_modified": False,
        "B1_modified": False,
        "test_samples_accessed": 0,
        "test_dice_computed": False,
        "FULL_started": False,
    }
    b1.write_json(RESULT_ROOT / "final_validation.json", final)
    b1.write_json(RESULT_ROOT / "summary.json", summary)
    (RESULT_ROOT / "final_report.md").write_text(
        final_report_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    args = parse_args()
    configure_run_paths(args.run_tag)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.stage == "preflight":
        run_preflight(args)
        return
    if args.stage == "calibrate":
        run_calibration(args)
        return
    training = train_b2(args)
    finalize_b2(args, training)


if __name__ == "__main__":
    main()


