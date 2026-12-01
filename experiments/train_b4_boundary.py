"""Train B4: frozen B0 plus ET refinement and ET boundary supervision."""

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
import nibabel as nib
import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric, compute_hausdorff_distance, compute_surface_dice

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.boundary_loss import (
    BOUNDARY_KERNEL_SIZE,
    BOUNDARY_RADIUS,
    boundary_voxel_counts,
    et_boundary_band,
    et_boundary_loss,
)
from src.proposed.letr_seg import EXPECTED_BASELINE_SHA256, LETRSeg

SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
B1_CHECKPOINT_SHA256 = "68e10e51ccac4e2b5ce6a661849c7003c4a94f6fb9d4406b439c94457445406a"
B2_CHECKPOINT_SHA256 = "899fa5349b6806a4574a3d97101b8a6cc3ba76106a400ade7e537c203b5b2868"
B1_SUMMARY_SHA256 = "bbe33f54745e324574a6dea4a5334b42ed3b42cb3d8c6ab3284e672ef74c1ba5"
B2_SUMMARY_SHA256 = "4d2dd8bb98122b4b60a4131bb503c11ef0c6fd736beed45c8149da1180e035df"
B3_CHECKPOINT_SHA256 = "fec7151c700b6bcae48f595eb7c7eb1908a4cd2793f720f8c34a2115f080bf34"
B3_SUMMARY_SHA256 = "c4ce3c703eff50218c8738b7714bd9ad6ebfc51684af726937d5d5ca7399aad1"
B3_CHECKPOINT = PROJECT / "checkpoints/proposed_method/b3_hierarchy/run_002/best.pth"
B3_SUMMARY = PROJECT / "results/proposed_method/b3_hierarchy/run_002/summary.json"
B1_CHECKPOINT = PROJECT / "checkpoints/proposed_method/b1_et_refinement/run_002_amp_fixed/best.pth"
B2_CHECKPOINT = PROJECT / "checkpoints/proposed_method/b2_longitudinal/run_001/best.pth"
B1_SUMMARY = PROJECT / "results/proposed_method/b1_et_refinement/run_002_amp_fixed/summary.json"
B2_SUMMARY = PROJECT / "results/proposed_method/b2_longitudinal/run_001/summary.json"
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
B2_METRICS = {
    "ET_Dice": 0.8847302794456482,
    "TC_Dice": 0.9115769267082214,
    "WT_Dice": 0.9149633646011353,
    "Mean_Dice": 0.903756856918335,
}
B3_METRICS = {
    "ET_Dice": 0.8817824125289917,
    "TC_Dice": 0.9115769267082214,
    "WT_Dice": 0.9149633646011353,
    "Mean_Dice": 0.9027742346127828,
}
MAX_EPOCHS = 100
EARLY_STOPPING = 10
CALIBRATION_SCANS = 64
SEED = 3
RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b4_boundary/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b4_boundary/run_001"
CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "calibrate", "full"))
    parser.add_argument("--run-tag", default="run_001")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def configure_run_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT, CALIBRATION_PATH
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b4_boundary" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b4_boundary" / run_tag
    CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"



def training_calibration_scans(
    split_name: str,
    train_data: list[dict[str, Any]],
    train_rows: list[dict[str, str]],
    count: int = CALIBRATION_SCANS,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[int]]:
    """Select deterministic TRAIN scans spanning the complete ET-volume range."""
    if split_name != "train":
        raise RuntimeError("Boundary lambda calibration is TRAIN ONLY")
    if count < 64 or len(train_data) != len(train_rows) or len(train_data) < count:
        raise RuntimeError("B4 calibration requires at least 64 paired TRAIN scans")
    ranked: list[tuple[int, str, dict[str, Any], dict[str, str]]] = []
    for item, row in zip(train_data, train_rows):
        label = np.asanyarray(nib.load(item["label"]).dataobj)
        et_voxels = int(np.count_nonzero(label == 3))
        ranked.append((et_voxels, row["scan_id"], item, row))
    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    indices = np.linspace(0, len(ranked) - 1, count, dtype=int)
    if len(set(int(index) for index in indices)) != count:
        raise RuntimeError("Deterministic B4 calibration selection contains duplicates")
    selected = [ranked[int(index)] for index in indices]
    return (
        [entry[2] for entry in selected],
        [entry[3] for entry in selected],
        [entry[0] for entry in selected],
    )


def combine_b4_losses(
    segmentation_loss: torch.Tensor,
    boundary_loss: torch.Tensor,
    lambda_boundary: float,
) -> torch.Tensor:
    if not math.isfinite(lambda_boundary) or lambda_boundary <= 0:
        raise ValueError("lambda_boundary must be finite and positive")
    return segmentation_loss + lambda_boundary * boundary_loss



def calculate_lambda_boundary(
    segmentation_losses: list[float], boundary_losses: list[float], epsilon: float = 1e-8
) -> tuple[float, dict[str, float]]:
    if not segmentation_losses or len(segmentation_losses) != len(boundary_losses):
        raise ValueError("Calibration losses must be non-empty and paired")
    segmentation = np.asarray(segmentation_losses, dtype=np.float64)
    boundary = np.asarray(boundary_losses, dtype=np.float64)
    if not np.isfinite(segmentation).all() or not np.isfinite(boundary).all():
        raise RuntimeError("Non-finite TRAIN boundary calibration loss")
    median_boundary = float(np.median(boundary))
    if median_boundary <= 0:
        raise RuntimeError(
            "Median TRAIN ET boundary loss is zero; B4 has no effective boundary signal"
        )
    raw_lambda = 0.10 * float(np.median(segmentation)) / (median_boundary + epsilon)
    if not math.isfinite(raw_lambda) or raw_lambda <= 0:
        raise RuntimeError(f"Invalid calculated lambda_boundary: {raw_lambda}")
    if raw_lambda > 10:
        raise RuntimeError(
            f"Calculated lambda_boundary {raw_lambda} exceeds predeclared limit 10; "
            "stopping B4 without clamping"
        )
    statistics = {
        "median_L_seg": float(np.median(segmentation)),
        "mean_L_seg": float(np.mean(segmentation)),
        "median_L_boundary": median_boundary,
        "mean_L_boundary": float(np.mean(boundary)),
        "P25_L_boundary": float(np.percentile(boundary, 25)),
        "P75_L_boundary": float(np.percentile(boundary, 75)),
    }
    return raw_lambda, statistics



def b4_config(lambda_boundary: float, num_workers: int, ministep: int) -> dict[str, Any]:
    return {
        "experiment": "B4 — ET Residual Refinement plus ET Boundary Supervision",
        "initialization": "B0 checkpoint plus fresh adapter and gamma=0",
        "backbone_frozen": True,
        "backbone_mode": "eval",
        "adapter_mode": "train",
        "train_scans": 792,
        "validation_scans": 204,
        "batch_size": 1,
        "epochs_maximum": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING,
        "seed": SEED,
        "crop": [224, 224, 144],
        "validation_roi": [240, 240, 160],
        "validation_overlap": 0.5,
        "loss": "MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5)",
        "boundary_radius_voxels": BOUNDARY_RADIUS,
        "boundary_physical_radius_approx_mm": 2.0,
        "boundary_kernel": [BOUNDARY_KERNEL_SIZE] * 3,
        "boundary_loss": "mean_per_case(sum(B_r*BCEWithLogits(z_ET_refined,Y_ET))/(sum(B_r)+1e-8))",
        "boundary_computed_after_spatial_transform": True,
        "boundary_reduction": "FP32",
        "optimizer": "Adam",
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "optimizer_scope": "gamma and et_refinement only",
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": MAX_EPOCHS,
        "precision": "CUDA AMP plus corrected GradScaler handling",
        "lambda_temporal": 0.0,
        "lambda_hierarchy": 0.0,
        "lambda_boundary": lambda_boundary,
        "longitudinal_data_used": False,
        "normal_segmentation_exposures_per_epoch": 792,
        "num_workers": num_workers,
        "cache_ministep": ministep,
        "test_access": False,
    }



def verify_b4_integrity() -> dict[str, Any]:
    base = b1.verify_integrity()
    if base["frozen_split_sha256"] != SPLIT_SHA256:
        raise RuntimeError("Frozen split changed")
    expected = {
        B1_CHECKPOINT: B1_CHECKPOINT_SHA256,
        B2_CHECKPOINT: B2_CHECKPOINT_SHA256,
        B3_CHECKPOINT: B3_CHECKPOINT_SHA256,
        B1_SUMMARY: B1_SUMMARY_SHA256,
        B2_SUMMARY: B2_SUMMARY_SHA256,
        B3_SUMMARY: B3_SUMMARY_SHA256,
    }
    observed = {str(artifact): b1.sha256(artifact) for artifact in expected}
    for artifact, digest in expected.items():
        if observed[str(artifact)] != digest:
            raise RuntimeError(f"Frozen artifact changed: {artifact}")
    b1_metrics = json.loads(B1_SUMMARY.read_text())["final_validation"]["B1"]
    b2_metrics = json.loads(B2_SUMMARY.read_text())["final_validation"]["B2"]
    b3_metrics = json.loads(B3_SUMMARY.read_text())["final_validation"]["B3"]
    if abs(b1_metrics["ET_Dice"] - B1_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B1 result changed")
    if abs(b2_metrics["ET_Dice"] - B2_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B2 result changed")
    if abs(b3_metrics["ET_Dice"] - B3_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B3 result changed")
    return {
        **base,
        "B0_checkpoint_verified": True,
        "B0_sha256": EXPECTED_BASELINE_SHA256,
        "B1_result_preserved": True,
        "B1_checkpoint_sha256": B1_CHECKPOINT_SHA256,
        "B1_summary_sha256": B1_SUMMARY_SHA256,
        "B2_result_preserved": True,
        "B2_checkpoint_sha256": B2_CHECKPOINT_SHA256,
        "B2_summary_sha256": B2_SUMMARY_SHA256,
        "B3_result_preserved": True,
        "B3_checkpoint_sha256": B3_CHECKPOINT_SHA256,
        "B3_summary_sha256": B3_SUMMARY_SHA256,
        "frozen_split_sha256": SPLIT_SHA256,
        "longitudinal_pair_manifests_read": False,
        "test_manifest_read": False,
        "test_samples_accessed": 0,
    }


def initialization_equivalence(
    val_data: list[dict[str, Any]], eval_transform: Any
) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(val_data, eval_transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    model = b1.build_b1_model("cuda").eval()
    model.record_diagnostics = False
    with torch.no_grad():
        baseline = inference(image, "cuda", model.backbone)
        proposed = inference(image, "cuda", model)
    differences = (proposed - baseline).abs().flatten(start_dim=2).amax(dim=2)[0]
    payload = {
        "subject": batch["subject"][0],
        "ET_max_absolute_logit_difference": float(differences[0]),
        "TC_max_absolute_logit_difference": float(differences[1]),
        "WT_max_absolute_logit_difference": float(differences[2]),
        "gamma": float(model.gamma.detach()),
        "tanh_gamma": float(torch.tanh(model.gamma.detach())),
        "tolerance": 1e-6,
        "passed": bool(torch.all(differences <= 1e-6)),
    }
    if not payload["passed"]:
        raise RuntimeError(f"B4 initialization is not B0-equivalent: {payload}")
    del model, image, baseline, proposed
    torch.cuda.empty_cache()
    return payload



def boundary_supervision_band(target_et: torch.Tensor) -> torch.Tensor:
    """Construct B4 supervision only from the already transformed ET target."""
    return et_boundary_band(target_et, radius=BOUNDARY_RADIUS)


def boundary_gradient_probe(train_data: list[dict[str, Any]], transform: Any) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    target_et = batch["label"][:, 0:1].cuda()
    model = b1.build_b1_model("cuda").train()
    model.record_diagnostics = False
    steps: list[dict[str, float]] = []
    tc_before: torch.Tensor | None = None
    wt_before: torch.Tensor | None = None
    for step in range(2):
        model.zero_grad(set_to_none=True)
        logits = model(image)
        if step == 0:
            tc_before = logits[:, 1].detach().clone()
            wt_before = logits[:, 2].detach().clone()
        boundary = et_boundary_loss(logits[:, 0:1], target_et)
        boundary.backward()
        gamma_gradient = float(model.gamma.grad.detach())
        adapter_gradient = float(sum(
            parameter.grad.detach().abs().sum()
            for parameter in model.et_refinement.parameters()
            if parameter.grad is not None
        ))
        steps.append({
            "step": step + 1,
            "boundary_loss": float(boundary.detach()),
            "boundary_voxels": float(boundary_voxel_counts(target_et)[0]),
            "gamma_gradient_abs": abs(gamma_gradient),
            "adapter_gradient_abs_sum": adapter_gradient,
        })
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("ET boundary loss created frozen-backbone gradients")
        if step == 0:
            if not math.isfinite(gamma_gradient) or gamma_gradient == 0:
                raise RuntimeError("ET boundary loss did not reach gamma")
            with torch.no_grad():
                model.gamma.add_(-1e-3 * gamma_gradient)
    if steps[1]["adapter_gradient_abs_sum"] <= 0:
        raise RuntimeError("ET boundary loss did not reach adapter after gate opened")
    with torch.no_grad():
        after = model(image)
    tc_wt_unchanged = bool(
        torch.equal(tc_before, after[:, 1]) and torch.equal(wt_before, after[:, 2])
    )
    if not tc_wt_unchanged:
        raise RuntimeError("B4 boundary probe changed TC/WT")
    del model, image, target_et, after
    torch.cuda.empty_cache()
    return {
        "subject": batch["subject"][0],
        "steps": steps,
        "backbone_gradients": False,
        "TC_WT_unchanged": True,
        "boundary_computed_from_transformed_label": True,
        "passed": True,
    }



def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B4 {RUN_TAG}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything()
    integrity = verify_b4_integrity()
    train_data, _ = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cpu")
    optimizer = b1.create_b1_optimizer(model)
    parameters = b1.parameter_report(model, optimizer)
    parameters["backbone_mode_during_B4_training"] = "eval"
    parameters["adapter_mode_during_B4_training"] = "train"
    equivalence = initialization_equivalence(val_data, eval_transform)
    gradients = boundary_gradient_probe(train_data, train_transform)
    payload = {
        "status": "passed",
        "integrity": integrity,
        "parameters": parameters,
        "initialization_equivalence": equivalence,
        "boundary_formulation": {
            "radius_voxels": BOUNDARY_RADIUS,
            "physical_radius_approx_mm": 2.0,
            "kernel": [BOUNDARY_KERNEL_SIZE] * 3,
            "formula": "mean_per_case(sum(B_r*BCEWithLogits(z_ET_refined,Y_ET))/(sum(B_r)+1e-8))",
            "computed_after_spatial_crop_and_flip": True,
            "FP32_reduction": True,
            "empty_ET_boundary_loss": 0.0,
        },
        "gradient_probe": gradients,
        "normal_segmentation_exposures_per_epoch": 792,
        "lambda_temporal": 0.0,
        "lambda_hierarchy": 0.0,
        "longitudinal_pair_manifests_read": False,
        "validation_used_for_lambda_selection": False,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "integrity.json", integrity)
    b1.write_json(RESULT_ROOT / "environment.json", b1.environment_report())
    b1.write_json(RESULT_ROOT / "seed_initialization.json", b1.seed_everything())
    b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
    b1.write_json(RESULT_ROOT / "initialization_equivalence.json", equivalence)
    b1.write_json(RESULT_ROOT / "boundary_gradient_preflight.json", gradients)
    b1.write_json(RESULT_ROOT / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)



def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    preflight = RESULT_ROOT / "preflight.json"
    if not preflight.is_file() or json.loads(preflight.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B4 preflight is required before calibration")
    if CALIBRATION_PATH.exists():
        raise RuntimeError("Refusing to overwrite B4 lambda calibration")
    b1.seed_everything()
    train_data, train_rows = b1.load_split("train")
    calibration_data, calibration_rows, full_volume_et_counts = training_calibration_scans(
        "train", train_data, train_rows, CALIBRATION_SCANS
    )
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cuda").train()
    model.record_diagnostics = False
    criterion = b1.loss_function()
    segmentation_losses: list[float] = []
    boundary_losses: list[float] = []
    boundary_counts: list[float] = []
    transformed_et_counts: list[int] = []
    boundaries = np.linspace(0, len(calibration_data), args.ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(
                calibration_data, train_transform,
                boundaries[chunk], boundaries[chunk + 1],
                args.num_workers, False,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                with torch.amp.autocast("cuda"):
                    logits = model(image)
                    segmentation = criterion(logits, target)
                    boundary = et_boundary_loss(logits[:, 0:1], target[:, 0:1])
                segmentation_losses.append(float(segmentation.detach()))
                boundary_losses.append(float(boundary.detach()))
                boundary_counts.extend(
                    float(value) for value in boundary_voxel_counts(target[:, 0:1])
                )
                transformed_et_counts.extend(
                    int(value) for value in target[:, 0:1].sum(dim=(1, 2, 3, 4))
                )
    raw_lambda, statistics = calculate_lambda_boundary(
        segmentation_losses, boundary_losses
    )
    payload = {
        "status": "completed",
        "experiment": "B4 run_001",
        "calibration_source": "TRAIN ONLY",
        "selection": "64 evenly spaced ranks after sorting all TRAIN scans by full-volume ET voxel count, tie-broken by scan ID",
        "number_of_calibration_scans": len(calibration_data),
        "scan_ids": [row["scan_id"] for row in calibration_rows],
        "selected_full_volume_ET_voxel_counts": full_volume_et_counts,
        "selected_transformed_ET_voxel_counts": transformed_et_counts,
        "boundary_radius_voxels": BOUNDARY_RADIUS,
        "boundary_physical_radius_approx_mm": 2.0,
        "boundary_kernel": [BOUNDARY_KERNEL_SIZE] * 3,
        **statistics,
        "raw_calculated_lambda": raw_lambda,
        "final_lambda": raw_lambda,
        "target_initial_weighted_boundary_fraction": 0.10,
        "observed_median_weighted_boundary_fraction": (
            raw_lambda * statistics["median_L_boundary"] / statistics["median_L_seg"]
        ),
        "median_boundary_voxel_count": float(np.median(boundary_counts)),
        "mean_boundary_voxel_count": float(np.mean(boundary_counts)),
        "zero_boundary_cases": int(sum(count == 0 for count in boundary_counts)),
        "lambda_safety_maximum": 10.0,
        "lambda_clamped": False,
        "validation_scans_used": 0,
        "validation_used_for_lambda_selection": False,
        "longitudinal_pair_manifests_read": False,
        "test_samples_accessed": 0,
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "frozen_split_sha256": SPLIT_SHA256,
        "seed": SEED,
    }
    b1.write_json(CALIBRATION_PATH, payload)
    print(json.dumps(payload, indent=2), flush=True)
    return payload



def history_fields() -> list[str]:
    return [
        "epoch", "train_total_loss", "train_segmentation_loss",
        "train_boundary_loss", "weighted_boundary_contribution",
        "boundary_voxels_mean", "boundary_voxels_median",
        "zero_boundary_scan_count",
        "validation_loss", "validation_et_dice", "validation_tc_dice",
        "validation_wt_dice", "validation_mean_dice",
        "gamma", "tanh_gamma", "residual_mean", "residual_std",
        "residual_abs_mean", "residual_max_abs",
        "lambda_temporal", "lambda_hierarchy", "lambda_boundary", "learning_rate",
        "epoch_time_seconds", "peak_allocated_vram_bytes",
        "peak_reserved_vram_bytes", "amp_initial_scale", "amp_minimum_scale",
        "amp_maximum_scale", "amp_final_scale", "amp_overflow_steps",
        "optimizer_steps_skipped", "nonfinite_loss_steps",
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
        "format": "LETR-Seg-B4-v1",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(),
        "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "best_validation_metrics": best_metrics,
        "lambda_temporal": 0.0,
        "lambda_hierarchy": 0.0,
        "lambda_boundary": config["lambda_boundary"],
        "boundary_radius_voxels": BOUNDARY_RADIUS,
        "boundary_kernel_size": BOUNDARY_KERNEL_SIZE,
        "boundary_optimization_term": "ET ground-truth symmetric boundary-band BCE",
        "config": config,
        "B0_checkpoint": str(b1.DEFAULT_BASELINE_CHECKPOINT),
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "B1_reference_checkpoint_sha256": B1_CHECKPOINT_SHA256,
        "B2_reference_checkpoint_sha256": B2_CHECKPOINT_SHA256,
        "B3_reference_checkpoint_sha256": B3_CHECKPOINT_SHA256,
        "frozen_split_sha256": SPLIT_SHA256,
        "consecutive_amp_overflows": consecutive_overflows,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "pytorch_cpu": torch.get_rng_state(),
            "pytorch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "longitudinal_pair_manifests_read": False,
        "test_samples_accessed": 0,
    }


def save_b4_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)



def load_b4_checkpoint(
    path: str | Path,
    model: LETRSeg,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B4-v1":
        raise RuntimeError("Unsupported B4 checkpoint format")
    if payload.get("B0_checkpoint_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("B4 checkpoint references wrong B0")
    if payload.get("frozen_split_sha256") != SPLIT_SHA256:
        raise RuntimeError("B4 checkpoint references wrong split")
    if payload.get("lambda_temporal") != 0.0 or payload.get("lambda_hierarchy") != 0.0:
        raise RuntimeError("B4 checkpoint has forbidden temporal/hierarchy supervision")
    if payload.get("boundary_radius_voxels") != BOUNDARY_RADIUS:
        raise RuntimeError("B4 checkpoint has the wrong boundary radius")
    if payload.get("boundary_optimization_term") != "ET ground-truth symmetric boundary-band BCE":
        raise RuntimeError("B4 checkpoint has the wrong boundary term")
    model.load_state_dict(payload["model_state_dict"])
    model.freeze_backbone_for_b1()
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_b4_rng_state(payload: dict[str, Any]) -> None:
    state = payload.get("rng_state")
    if state is None:
        raise RuntimeError("Exact B4 resume requires complete RNG state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])



def load_frozen_calibration() -> dict[str, Any]:
    if not CALIBRATION_PATH.is_file():
        raise RuntimeError("TRAIN-only B4 lambda calibration is missing")
    calibration = json.loads(CALIBRATION_PATH.read_text())
    if calibration.get("status") != "completed":
        raise RuntimeError("B4 calibration is not completed")
    if calibration.get("calibration_source") != "TRAIN ONLY":
        raise RuntimeError("B4 calibration source is not TRAIN ONLY")
    if calibration.get("validation_used_for_lambda_selection") is not False:
        raise RuntimeError("Validation entered B4 lambda selection")
    if calibration.get("number_of_calibration_scans") != CALIBRATION_SCANS:
        raise RuntimeError("B4 calibration scan count changed")
    if calibration.get("boundary_radius_voxels") != BOUNDARY_RADIUS:
        raise RuntimeError("B4 boundary radius changed after calibration")
    if calibration.get("boundary_kernel") != [BOUNDARY_KERNEL_SIZE] * 3:
        raise RuntimeError("B4 boundary kernel changed after calibration")
    value = float(calibration["final_lambda"])
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("Frozen lambda_boundary is invalid")
    if value > 10:
        raise RuntimeError("Frozen lambda_boundary exceeds predeclared limit 10")
    return calibration


def train_b4(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = RESULT_ROOT / "preflight.json"
    if not preflight_path.is_file() or json.loads(preflight_path.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B4 preflight is required")
    calibration = load_frozen_calibration()
    lambda_boundary = float(calibration["final_lambda"])
    history_path = RESULT_ROOT / "training_history.csv"
    resuming = args.resume_from is not None
    if resuming:
        if not history_path.is_file() or not CHECKPOINT_ROOT.is_dir():
            raise RuntimeError(f"Cannot resume incomplete B4 structure {RUN_TAG}")
        if not args.resume_from.is_file():
            raise RuntimeError(f"Resume checkpoint does not exist: {args.resume_from}")
    else:
        if history_path.exists() or CHECKPOINT_ROOT.exists():
            raise RuntimeError(f"Refusing to overwrite B4 training {RUN_TAG}")
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)

    b1.seed_everything()
    train_data, _ = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cuda")
    optimizer = b1.create_b1_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = b1.loss_function()
    config = b4_config(lambda_boundary, args.num_workers, args.ministep)
    parameters = b1.parameter_report(model, optimizer)
    if config["lambda_temporal"] != 0.0 or config["lambda_hierarchy"] != 0.0:
        raise RuntimeError("Temporal and hierarchy supervision must remain off in B4")
    if float(model.gamma.detach()) != 0.0 and not resuming:
        raise RuntimeError("Fresh B4 gamma is not zero")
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
        payload = load_b4_checkpoint(
            args.resume_from, model, optimizer, scheduler, scaler
        )
        if payload.get("config") != config:
            raise RuntimeError("Resume checkpoint configuration does not match B4")
        if float(payload["lambda_boundary"]) != lambda_boundary:
            raise RuntimeError("Resume attempted with changed lambda_boundary")
        with history_path.open(encoding="utf-8", newline="") as handle:
            previous_rows = list(csv.DictReader(handle))
        checkpoint_epoch = int(payload["epoch"])
        if not previous_rows or int(previous_rows[-1]["epoch"]) != checkpoint_epoch:
            raise RuntimeError("B4 checkpoint epoch does not match history")
        start_epoch = checkpoint_epoch + 1
        if start_epoch > MAX_EPOCHS:
            raise RuntimeError("B4 checkpoint already reached maximum epoch")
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
        restore_b4_rng_state(payload)
        message = (
            f"resuming checkpoint={args.resume_from} completed_epoch={checkpoint_epoch} "
            f"next_epoch={start_epoch} lambda_boundary={lambda_boundary:.12g}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    else:
        b1.write_json(RESULT_ROOT / "config.json", config)
        b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
        message = (
            f"starting B4 epoch=1 scans=792 lambda_temporal=0 lambda_hierarchy=0 "
            f"lambda_boundary={lambda_boundary:.12g} boundary_radius=2 kernel=5"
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
            raise RuntimeError("B4 module modes are incorrect")
        total_sum = 0.0
        segmentation_sum = 0.0
        boundary_sum = 0.0
        epoch_boundary_counts: list[float] = []
        zero_boundary_scan_count = 0
        steps = 0
        epoch_initial_scale = float(scaler.get_scale())
        epoch_minimum_scale = epoch_initial_scale
        epoch_maximum_scale = epoch_initial_scale
        epoch_overflow_steps = 0
        epoch_skipped_steps = 0
        epoch_nonfinite_loss_steps = 0
        boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)

        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(
                train_data, train_transform, boundaries[chunk], boundaries[chunk + 1],
                args.num_workers, True,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(image)
                    segmentation = criterion(logits, target)
                    boundary = et_boundary_loss(
                        logits[:, 0:1], target[:, 0:1], radius=BOUNDARY_RADIUS
                    )
                    total = combine_b4_losses(
                        segmentation, boundary, lambda_boundary
                    )
                counts = boundary_voxel_counts(target[:, 0:1], radius=BOUNDARY_RADIUS)
                if not torch.isfinite(total):
                    epoch_nonfinite_loss_steps += 1
                    nonfinite_loss_steps_total += 1
                    raise RuntimeError(f"Non-finite B4 loss at epoch {epoch}, step {steps + 1}")
                scaler.scale(total).backward()
                if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                    raise RuntimeError("Frozen B0 backbone received B4 gradients")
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
                boundary_sum += float(boundary.detach())
                epoch_boundary_counts.extend(float(value) for value in counts)
                zero_boundary_scan_count += sum(float(value) == 0 for value in counts)
                steps += 1

        if steps != 792:
            raise RuntimeError(f"Expected 792 B4 scan exposures, got {steps}")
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
        row = {
            "epoch": epoch,
            "train_total_loss": total_sum / steps,
            "train_segmentation_loss": segmentation_sum / steps,
            "train_boundary_loss": boundary_sum / steps,
            "weighted_boundary_contribution": lambda_boundary * boundary_sum / steps,
            "boundary_voxels_mean": float(np.mean(epoch_boundary_counts)),
            "boundary_voxels_median": float(np.median(epoch_boundary_counts)),
            "zero_boundary_scan_count": zero_boundary_scan_count,
            **validation,
            "gamma": float(model.gamma.detach()),
            "tanh_gamma": float(torch.tanh(model.gamma.detach())),
            "lambda_temporal": 0.0,
            "lambda_hierarchy": 0.0,
            "lambda_boundary": lambda_boundary,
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
        save_b4_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved:
            save_b4_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (
            f"epoch={epoch} total={row['train_total_loss']:.8f} "
            f"seg={row['train_segmentation_loss']:.8f} "
            f"boundary={row['train_boundary_loss']:.8f} "
            f"weighted_boundary={row['weighted_boundary_contribution']:.8f} "
            f"boundary_voxels_mean={row['boundary_voxels_mean']:.1f} "
            f"zero_boundary={row['zero_boundary_scan_count']} "
            f"ET={validation['validation_et_dice']:.8f} "
            f"TC={validation['validation_tc_dice']:.8f} "
            f"WT={validation['validation_wt_dice']:.8f} "
            f"mean={validation['validation_mean_dice']:.8f} "
            f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} "
            f"lambda_B={lambda_boundary:.8g} amp_scale={row['amp_final_scale']:.0f} "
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
        "final_train_boundary_loss": row["train_boundary_loss"],
        "final_weighted_boundary_contribution": row["weighted_boundary_contribution"],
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
        "lambda_temporal": 0.0,
        "lambda_hierarchy": 0.0,
        "lambda_boundary": lambda_boundary,
        "boundary_radius_voxels": BOUNDARY_RADIUS,
        "normal_segmentation_exposures_per_epoch": 792,
        "longitudinal_pair_manifests_read": False,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "training_summary.json", summary)
    return summary


def load_b1_reference_model(device: str = "cuda") -> LETRSeg:
    if b1.sha256(B1_CHECKPOINT) != B1_CHECKPOINT_SHA256:
        raise RuntimeError("Frozen B1 checkpoint changed before B4 validation")
    model = b1.build_b1_model(device)
    b1.load_b1_checkpoint(B1_CHECKPOINT, model)
    model.eval()
    model.record_diagnostics = False
    return model


def train_et_volume_tertiles(train_rows: list[dict[str, str]]) -> dict[str, float | int]:
    volumes: list[int] = []
    for row in train_rows:
        path = Path(b1.resolve(row["seg_path"]))
        label = np.asanyarray(nib.load(path).dataobj)
        count = int(np.count_nonzero(label == 3))
        if count > 0:
            volumes.append(count)
    if not volumes:
        raise RuntimeError("No positive ET volumes in TRAIN split")
    lower, upper = np.quantile(np.asarray(volumes, dtype=np.float64), [1 / 3, 2 / 3])
    return {
        "source": "TRAIN ground-truth ET volumes only",
        "positive_train_scans": len(volumes),
        "small_upper_voxels": float(lower),
        "medium_upper_voxels": float(upper),
        "validation_used_for_thresholds": False,
    }


def assign_et_volume_group(voxels: int, thresholds: dict[str, float | int]) -> str:
    if voxels <= 0:
        return "empty"
    if voxels <= float(thresholds["small_upper_voxels"]):
        return "small"
    if voxels <= float(thresholds["medium_upper_voxels"]):
        return "medium"
    return "large"



def detailed_b4_validation(
    b4_model: LETRSeg,
    b1_model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    workers: int,
    ministep: int,
    thresholds: dict[str, float | int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metric_keys = ("B0", "B1", "B4")
    metrics = {
        key: DiceMetric(include_background=True, reduction="mean_batch")
        for key in metric_keys
    }
    confusion = {key: {"TP": 0, "FP": 0, "FN": 0} for key in metric_keys}
    surfaces: dict[str, dict[str, list[float]]] = {
        key: {"HD95_mm": [], "Surface_Dice_2mm": []} for key in ("B1", "B4")
    }
    rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    b4_model.eval()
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
                b4_model.record_diagnostics = case_index < 12
                logits = {
                    "B4": inference(image, "cuda", b4_model),
                    "B1": inference(image, "cuda", b1_model),
                    "B0": inference(image, "cuda", b4_model.backbone),
                }
                predictions = {
                    key: [post_transform(item) for item in decollate_batch(value)]
                    for key, value in logits.items()
                }
                for key in metric_keys:
                    metrics[key](y_pred=predictions[key], y=target)
                target_et = target[0, 0].cpu().bool()
                predicted_et = {
                    key: predictions[key][0][0].cpu().bool() for key in metric_keys
                }
                case_dice = {
                    key: b1.binary_dice(value, target_et)
                    for key, value in predicted_et.items()
                }
                for key, prediction in predicted_et.items():
                    confusion[key]["TP"] += int((prediction & target_et).sum())
                    confusion[key]["FP"] += int((prediction & ~target_et).sum())
                    confusion[key]["FN"] += int((~prediction & target_et).sum())
                gt_voxels = int(target_et.sum())
                boundary_band = et_boundary_band(
                    target_et[None, None].float(), radius=BOUNDARY_RADIUS
                )[0, 0].bool()
                case_surface: dict[str, dict[str, float]] = {}
                for key in ("B1", "B4"):
                    if gt_voxels > 0:
                        prediction_metric = predicted_et[key][None, None]
                        target_metric = target_et[None, None]
                        hd95 = float(compute_hausdorff_distance(
                            prediction_metric,
                            target_metric,
                            include_background=True,
                            percentile=95,
                            spacing=1.0,
                        )[0, 0])
                        surface_dice = float(compute_surface_dice(
                            prediction_metric,
                            target_metric,
                            class_thresholds=[2.0],
                            include_background=True,
                            spacing=1.0,
                        )[0, 0])
                        surfaces[key]["HD95_mm"].append(hd95)
                        surfaces[key]["Surface_Dice_2mm"].append(surface_dice)
                    else:
                        hd95 = float("nan")
                        surface_dice = float("nan")
                    case_surface[key] = {
                        "HD95_mm": hd95,
                        "Surface_Dice_2mm": surface_dice,
                    }
                rows.append({
                    "subject": subject,
                    "ET_present": bool(target_et.any()),
                    "GT_ET_voxels": gt_voxels,
                    "GT_ET_boundary_voxels": int(boundary_band.sum()),
                    "ET_volume_group": assign_et_volume_group(gt_voxels, thresholds),
                    "B0_ET_predicted_voxels": int(predicted_et["B0"].sum()),
                    "B1_ET_predicted_voxels": int(predicted_et["B1"].sum()),
                    "B4_ET_predicted_voxels": int(predicted_et["B4"].sum()),
                    "B0_ET_Dice": case_dice["B0"],
                    "B1_ET_Dice": case_dice["B1"],
                    "B4_ET_Dice": case_dice["B4"],
                    "B4_minus_B1_ET_Dice": (
                        case_dice["B4"] - case_dice["B1"]
                        if np.isfinite(case_dice["B4"]) and np.isfinite(case_dice["B1"])
                        else float("nan")
                    ),
                    "B1_ET_boundary_error_voxels": int(
                        ((predicted_et["B1"] ^ target_et) & boundary_band).sum()
                    ),
                    "B4_ET_boundary_error_voxels": int(
                        ((predicted_et["B4"] ^ target_et) & boundary_band).sum()
                    ),
                    "B1_ET_HD95_mm": case_surface["B1"]["HD95_mm"],
                    "B4_ET_HD95_mm": case_surface["B4"]["HD95_mm"],
                    "B1_ET_Surface_Dice_2mm": case_surface["B1"]["Surface_Dice_2mm"],
                    "B4_ET_Surface_Dice_2mm": case_surface["B4"]["Surface_Dice_2mm"],
                })
                if case_index < 12:
                    residual_rows.append(b4_model.diagnostics().copy())
                case_index += 1
    b4_model.record_diagnostics = False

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
    precision_recall: dict[str, dict[str, float | int]] = {}
    for key, values in confusion.items():
        tp, fp, fn = values["TP"], values["FP"], values["FN"]
        precision_recall[key] = {
            **values,
            "ET_precision": tp / (tp + fp) if tp + fp else float("nan"),
            "ET_recall": tp / (tp + fn) if tp + fn else float("nan"),
        }
    surface_metrics: dict[str, dict[str, float | int]] = {}
    for key, values in surfaces.items():
        hd = np.asarray(values["HD95_mm"], dtype=np.float64)
        sd = np.asarray(values["Surface_Dice_2mm"], dtype=np.float64)
        surface_metrics[key] = {
            "ET_HD95_mm": float(np.mean(hd[np.isfinite(hd)])),
            "ET_HD95_nonfinite_cases": int((~np.isfinite(hd)).sum()),
            "ET_Surface_Dice_2mm": float(np.mean(sd[np.isfinite(sd)])),
            "ET_Surface_Dice_nonfinite_cases": int((~np.isfinite(sd)).sum()),
            "evaluated_ET_present_cases": int(len(hd)),
        }
    final = {
        "validation_scans": len(rows),
        **aggregate,
        "reported_frozen_B0": B0_METRICS,
        "reported_frozen_B1": B1_METRICS,
        "reported_frozen_B2": B2_METRICS,
        "reported_frozen_B3": B3_METRICS,
        "ET_precision_recall_secondary": precision_recall,
        "ET_boundary_metrics_secondary": surface_metrics,
        "surface_dice_tolerance_mm": 2.0,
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
        "validation_inference": "official ordinary single-scan only",
        "validation_used_for_checkpoint_selection_only": True,
        "surface_metrics_used_for_checkpoint_selection": False,
        "test_samples_accessed": 0,
    }
    return final, rows



def et_volume_group_diagnostics(
    rows: list[dict[str, Any]], thresholds: dict[str, float | int]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "secondary_analysis_only": True,
        "thresholds": thresholds,
    }
    for group in ("small", "medium", "large"):
        subset = [row for row in rows if row["ET_volume_group"] == group]
        result[group] = {
            "validation_scans": len(subset),
            **{
                key: float(np.mean([
                    float(row[f"{key}_ET_Dice"]) for row in subset
                    if np.isfinite(float(row[f"{key}_ET_Dice"]))
                ]))
                for key in ("B0", "B1", "B4")
            },
        }
    return result


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)



def select_b4_qualitative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = [
        row for row in rows
        if row["ET_present"] and np.isfinite(row["B4_minus_B1_ET_Dice"])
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

    add(sorted(present, key=lambda row: row["B4_minus_B1_ET_Dice"], reverse=True),
        "largest B4 improvement over B1", 3)
    add(sorted(present, key=lambda row: row["B4_minus_B1_ET_Dice"]),
        "largest B4 deterioration versus B1", 3)
    add([row for row in present if row["ET_volume_group"] == "small"],
        "small ET", 1)
    add([row for row in present if row["ET_volume_group"] == "large"],
        "large ET", 1)
    add(sorted(present, key=lambda row: row["B1_ET_boundary_error_voxels"], reverse=True),
        "high B1 boundary error", 2)
    median = float(np.median([row["B4_minus_B1_ET_Dice"] for row in present]))
    add(sorted(present, key=lambda row: abs(row["B4_minus_B1_ET_Dice"] - median)),
        "representative", 2)
    if len(selected) < 12:
        add(sorted(present, key=lambda row: row["subject"]), "systematic fill", 12 - len(selected))
    return selected[:12]



def create_b4_qualitative(
    b4_model: LETRSeg,
    b1_model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    selected: list[dict[str, Any]],
) -> None:
    output = RESULT_ROOT / "qualitative"
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "selection.csv", selected)
    index = {item["subject"]: item for item in val_data}
    b4_model.eval()
    b1_model.eval()
    b4_model.record_diagnostics = False
    for rank, row in enumerate(selected, 1):
        transformed = eval_transform(index[row["subject"]])
        image = transformed["image"].unsqueeze(0).cuda()
        target = transformed["label"][0].cpu().bool()
        target_boundary = et_boundary_band(
            target[None, None].float(), radius=BOUNDARY_RADIUS
        )[0, 0].bool()
        with torch.no_grad():
            b4_et = post_transform(inference(image, "cuda", b4_model)[0])[0].cpu().bool()
            b1_et = post_transform(inference(image, "cuda", b1_model)[0])[0].cpu().bool()
            b0_et = post_transform(inference(image, "cuda", b4_model.backbone)[0])[0].cpu().bool()
        union = target | b0_et | b1_et | b4_et
        z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        mri = b1.normalize_slice(image[0, 0, :, :, z].float().cpu().numpy())
        panels = [
            (mri, "T1c MRI", "gray"),
            (target_boundary[:, :, z], "Ground-truth ET boundary", "Reds"),
            (b0_et[:, :, z], "B0 ET", "Blues"),
            (b1_et[:, :, z], "B1 ET", "Greens"),
            (b4_et[:, :, z], "B4 ET", "Purples"),
            ((b0_et ^ target)[:, :, z], "B0 ET error", "magma"),
            ((b1_et ^ target)[:, :, z], "B1 ET error", "magma"),
            ((b4_et ^ target)[:, :, z], "B4 ET error", "magma"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for axis, (panel, title, cmap) in zip(axes.flat, panels):
            axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"{row['subject']} | {row['criterion']} | "
            f"B0={row['B0_ET_Dice']:.4f} B1={row['B1_ET_Dice']:.4f} "
            f"B4={row['B4_ET_Dice']:.4f}"
        )
        fig.tight_layout()
        fig.savefig(output / f"{rank:02d}_{row['subject']}.png", dpi=140)
        plt.close(fig)



def final_report_markdown(summary: dict[str, Any]) -> str:
    initialization = json.loads((RESULT_ROOT / "initialization_equivalence.json").read_text())
    calibration = json.loads((RESULT_ROOT / "lambda_calibration.json").read_text())
    config = json.loads((RESULT_ROOT / "config.json").read_text())
    parameters = json.loads((RESULT_ROOT / "trainable_parameters.json").read_text())
    b4_metrics = summary["final_validation"]["B4"]
    diagnostic = summary["final_validation"]["ET_precision_recall_secondary"]
    surface = summary["final_validation"]["ET_boundary_metrics_secondary"]
    groups = summary["ET_volume_group_diagnostics"]
    tests = summary["tests"]
    boundary_quality_improved = summary["boundary_quality_improved"]
    recall_improved = diagnostic["B4"]["ET_recall"] > diagnostic["B1"]["ET_recall"]
    return f"""## A. Integrity

B0 checkpoint verified: YES
B0 SHA256: {EXPECTED_BASELINE_SHA256}
B1 preserved: YES
B2 preserved: YES
B3 preserved: YES
B4 backbone tensors identical to B0: YES
Concurrent B4-B0 TC difference: {summary['TC_difference_from_concurrent_B0']}
Concurrent B4-B0 WT difference: {summary['WT_difference_from_concurrent_B0']}
Historical aggregate TC drift: {summary['TC_difference_from_reported_B0']}
Historical aggregate WT drift: {summary['WT_difference_from_reported_B0']}
Frozen split verified: YES
Split SHA256: {SPLIT_SHA256}
Test samples accessed: 0

## B. B4 method

Backbone: frozen B0 SegResNet
Trainable parameters: {parameters['trainable_parameters']}
Boundary radius: {config['boundary_radius_voxels']} voxels
Physical approximate radius: {config['boundary_physical_radius_approx_mm']} mm
Boundary kernel: {config['boundary_kernel']}
Boundary loss formula: {config['boundary_loss']}
Boundary constructed after transformed ET crop/flip: YES

## C. Calibration

Source: TRAIN ONLY
Calibration scans: {calibration['number_of_calibration_scans']}
Selection: {calibration['selection']}
Median L_seg: {calibration['median_L_seg']}
Median L_boundary: {calibration['median_L_boundary']}
Mean L_seg: {calibration['mean_L_seg']}
Mean L_boundary: {calibration['mean_L_boundary']}
Calculated lambda_boundary: {calibration['raw_calculated_lambda']}
Final lambda_boundary: {calibration['final_lambda']}
Median boundary voxel count: {calibration['median_boundary_voxel_count']}
Mean boundary voxel count: {calibration['mean_boundary_voxel_count']}
Zero-boundary calibration scans: {calibration['zero_boundary_cases']}
Validation used: NO

## D. Training configuration

Optimizer: Adam
LR: 0.0001
Weight decay: 0.00001
Scheduler: CosineAnnealingLR(T_max=100)
Batch size: 1
Max epochs: 100
Early stopping: patience 10
Precision: CUDA AMP with corrected overflow handling
Seed: 3
lambda_boundary: {config['lambda_boundary']}
lambda_temporal: 0
lambda_hierarchy: 0

## E. Training outcome

Completed epochs: {summary['epochs_completed']}
Best epoch: {summary['best_epoch']}
Final total loss: {summary['final_train_total_loss']}
Final seg loss: {summary['final_train_segmentation_loss']}
Final boundary loss: {summary['final_train_boundary_loss']}
Initial gamma: 0.0
Best gamma: {summary['best_epoch_gamma']}
Best gate: {summary['best_epoch_tanh_gamma']}
AMP overflows: {summary['amp_overflow_steps']}
Skipped steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## F. Main results

| Metric | B0 | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|---:|
| ET Dice | {B0_METRICS['ET_Dice']:.6f} | {B1_METRICS['ET_Dice']:.6f} | {B2_METRICS['ET_Dice']:.6f} | {B3_METRICS['ET_Dice']:.6f} | {b4_metrics['ET_Dice']:.6f} |
| TC Dice | {B0_METRICS['TC_Dice']:.6f} | {B1_METRICS['TC_Dice']:.6f} | {B2_METRICS['TC_Dice']:.6f} | {B3_METRICS['TC_Dice']:.6f} | {b4_metrics['TC_Dice']:.6f} |
| WT Dice | {B0_METRICS['WT_Dice']:.6f} | {B1_METRICS['WT_Dice']:.6f} | {B2_METRICS['WT_Dice']:.6f} | {B3_METRICS['WT_Dice']:.6f} | {b4_metrics['WT_Dice']:.6f} |
| Mean Dice | {B0_METRICS['Mean_Dice']:.6f} | {B1_METRICS['Mean_Dice']:.6f} | {B2_METRICS['Mean_Dice']:.6f} | {B3_METRICS['Mean_Dice']:.6f} | {b4_metrics['Mean_Dice']:.6f} |

B4-B1 ET: {summary['B4_minus_B1_ET']}
B4-B0 ET: {summary['B4_minus_B0_ET']}
B4-B1 mean: {summary['B4_minus_B1_mean']}
B4-B0 mean: {summary['B4_minus_B0_mean']}
Gap to ET=0.900: {summary['gap_to_ET_0.900']}

## G. Boundary diagnostics

B1 precision: {diagnostic['B1']['ET_precision']}
B4 precision: {diagnostic['B4']['ET_precision']}
B1 recall: {diagnostic['B1']['ET_recall']}
B4 recall: {diagnostic['B4']['ET_recall']}
B1 ET HD95: {surface['B1']['ET_HD95_mm']} mm
B4 ET HD95: {surface['B4']['ET_HD95_mm']} mm
B1 Surface Dice at 2 mm: {surface['B1']['ET_Surface_Dice_2mm']}
B4 Surface Dice at 2 mm: {surface['B4']['ET_Surface_Dice_2mm']}
Boundary quality improved on both predefined metrics: {'YES' if boundary_quality_improved else 'NO'}

## H. Size-stratified analysis

Small ET ({groups['small']['validation_scans']} scans): B0={groups['small']['B0']}, B1={groups['small']['B1']}, B4={groups['small']['B4']}
Medium ET ({groups['medium']['validation_scans']} scans): B0={groups['medium']['B0']}, B1={groups['medium']['B1']}, B4={groups['medium']['B4']}
Large ET ({groups['large']['validation_scans']} scans): B0={groups['large']['B0']}, B1={groups['large']['B1']}, B4={groups['large']['B4']}

Threshold source: TRAIN ground-truth ET-volume tertiles only.

## I. Mathematical consistency

Expected B4-B1 mean = ΔET/3: {summary['expected_B4_minus_B1_mean']}
Observed: {summary['B4_minus_B1_mean']}
Expected B4-B0 mean = ΔET/3: {summary['expected_B4_minus_B0_mean']}
Observed: {summary['B4_minus_B0_mean']}

## J. Checkpoints

Best: {summary['best_checkpoint']}
SHA256: {summary['best_checkpoint_sha256']}
Last: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## K. Tests

Total: {tests.get('total', tests.get('full_suite', {}).get('passed', 0) + tests.get('full_suite', {}).get('failed', 0))}
Passed: {tests.get('passed', tests.get('full_suite', {}).get('passed', 0))}
Failed: {tests.get('failed', tests.get('full_suite', {}).get('failed', 0))}

## L. Scientific conclusion

Did boundary supervision beat B1 ET Dice? {'YES' if summary['B4_minus_B1_ET'] > 0 else 'NO'}
Did it improve ET boundary quality? {'YES' if boundary_quality_improved else 'NO'}
Did it improve recall without severely reducing precision? {'YES' if recall_improved and diagnostic['B4']['ET_precision'] >= diagnostic['B1']['ET_precision'] else 'NO; see the reported precision and recall changes'}
Were TC and WT preserved? {'YES' if summary['TC_WT_invariant_within_1e-6'] else 'NO'}
Did mean Dice improve? {'YES' if summary['B4_minus_B1_mean'] > 0 else 'NO'}
Did ET reach 0.900? {'YES' if b4_metrics['ET_Dice'] >= 0.900 else 'NO'}
Should boundary-aware refinement replace B1? {'YES' if summary['B4_minus_B1_ET'] > 0 and summary['TC_WT_invariant_within_1e-6'] else 'NO based on the predefined primary criterion'}

Test Dice computed: NO
Next experiment started: NO
"""



def finalize_b4(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    b1.seed_everything()
    _, train_rows = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    thresholds = train_et_volume_tertiles(train_rows)
    b1.write_json(RESULT_ROOT / "train_et_volume_tertiles.json", thresholds)
    _, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    b4_model = b1.build_b1_model("cuda")
    payload = load_b4_checkpoint(CHECKPOINT_ROOT / "best.pth", b4_model)
    b4_model.eval()
    b1_model = load_b1_reference_model("cuda")
    final, rows = detailed_b4_validation(
        b4_model, b1_model, val_data, eval_transform, post_transform,
        args.num_workers, args.ministep, thresholds,
    )
    write_rows(RESULT_ROOT / "validation_per_case.csv", rows)
    volume_groups = et_volume_group_diagnostics(rows, thresholds)
    b1.write_json(RESULT_ROOT / "et_volume_group_diagnostics.json", volume_groups)
    selection = select_b4_qualitative(rows)
    create_b4_qualitative(
        b4_model, b1_model, val_data, eval_transform, post_transform, selection
    )

    b4_metrics = final["B4"]
    delta_b0_et = b4_metrics["ET_Dice"] - B0_METRICS["ET_Dice"]
    delta_b1_et = b4_metrics["ET_Dice"] - B1_METRICS["ET_Dice"]
    delta_b0_mean = b4_metrics["Mean_Dice"] - B0_METRICS["Mean_Dice"]
    delta_b1_mean = b4_metrics["Mean_Dice"] - B1_METRICS["Mean_Dice"]
    expected_b0_mean = delta_b0_et / 3.0
    expected_b1_mean = delta_b1_et / 3.0
    concurrent_b0 = final["B0"]
    tc_difference = b4_metrics["TC_Dice"] - concurrent_b0["TC_Dice"]
    wt_difference = b4_metrics["WT_Dice"] - concurrent_b0["WT_Dice"]
    reported_tc_difference = b4_metrics["TC_Dice"] - B0_METRICS["TC_Dice"]
    reported_wt_difference = b4_metrics["WT_Dice"] - B0_METRICS["WT_Dice"]
    invariant = abs(tc_difference) <= 1e-6 and abs(wt_difference) <= 1e-6
    if not invariant:
        raise RuntimeError(
            "B4 TC/WT outputs differ from concurrently evaluated frozen B0: "
            f"TC={tc_difference}, WT={wt_difference}"
        )
    # The historical published aggregate can drift by a few 1e-6 from a fresh
    # GPU/MONAI reduction even when every frozen backbone tensor and every
    # concurrent B0/B4 TC/WT prediction is identical.
    if abs(delta_b0_mean - expected_b0_mean) > 5e-6:
        raise RuntimeError("B4-versus-reported-B0 mean consistency failed")
    if abs(delta_b1_mean - expected_b1_mean) > 1e-6:
        raise RuntimeError("B4-versus-B1 mean consistency failed")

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
    surface = final["ET_boundary_metrics_secondary"]
    boundary_quality_improved = bool(
        surface["B4"]["ET_HD95_mm"] < surface["B1"]["ET_HD95_mm"]
        and surface["B4"]["ET_Surface_Dice_2mm"]
        > surface["B1"]["ET_Surface_Dice_2mm"]
    )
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
        "ET_volume_group_diagnostics": volume_groups,
        "B4_minus_B1_ET": delta_b1_et,
        "B4_minus_B1_ET_relative_percentage": 100.0 * delta_b1_et / B1_METRICS["ET_Dice"],
        "B4_minus_B0_ET": delta_b0_et,
        "B4_minus_B1_mean": delta_b1_mean,
        "B4_minus_B0_mean": delta_b0_mean,
        "expected_B4_minus_B0_mean": expected_b0_mean,
        "expected_B4_minus_B1_mean": expected_b1_mean,
        "B4_minus_B0_mean_consistency_error": delta_b0_mean - expected_b0_mean,
        "B4_minus_B1_mean_consistency_error": delta_b1_mean - expected_b1_mean,
        "gap_to_ET_0.900": 0.900000 - b4_metrics["ET_Dice"],
        "TC_difference_from_concurrent_B0": tc_difference,
        "WT_difference_from_concurrent_B0": wt_difference,
        "TC_difference_from_reported_B0": reported_tc_difference,
        "WT_difference_from_reported_B0": reported_wt_difference,
        "historical_aggregate_drift_tolerance": 5e-6,
        "B0_backbone_tensors_exactly_identical": True,
        "TC_WT_invariant_within_1e-6": invariant,
        "checkpoint_mean_ET_ranking_equivalent": checkpoint_ranking_equivalent,
        "boundary_quality_improved": boundary_quality_improved,
        "B4_minus_B1_ET_HD95_mm": (
            surface["B4"]["ET_HD95_mm"] - surface["B1"]["ET_HD95_mm"]
        ),
        "B4_minus_B1_ET_Surface_Dice_2mm": (
            surface["B4"]["ET_Surface_Dice_2mm"]
            - surface["B1"]["ET_Surface_Dice_2mm"]
        ),
        "best_epoch_gamma": float(best_row["gamma"]),
        "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]),
        "best_epoch_boundary_diagnostics": {
            "train_boundary_loss": float(best_row["train_boundary_loss"]),
            "weighted_boundary_contribution": float(best_row["weighted_boundary_contribution"]),
            "boundary_voxels_mean": float(best_row["boundary_voxels_mean"]),
            "boundary_voxels_median": float(best_row["boundary_voxels_median"]),
            "zero_boundary_scan_count": int(best_row["zero_boundary_scan_count"]),
        },
        "best_checkpoint": str(CHECKPOINT_ROOT / "best.pth"),
        "best_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "best.pth"),
        "last_checkpoint": str(CHECKPOINT_ROOT / "last.pth"),
        "last_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "last.pth"),
        "qualitative_cases": len(selection),
        "tests": tests,
        "B0_modified": False,
        "B1_modified": False,
        "B2_modified": False,
        "B3_modified": False,
        "longitudinal_pair_manifests_read": False,
        "test_samples_accessed": 0,
        "test_dice_computed": False,
        "next_experiment_started": False,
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
    training = train_b4(args)
    finalize_b4(args, training)


if __name__ == "__main__":
    main()


