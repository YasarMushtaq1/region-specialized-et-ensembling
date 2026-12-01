"""Train B3: frozen B0 plus ET refinement and ET-to-TC hierarchy regularization."""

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
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.hierarchy_loss import (
    et_tc_hierarchy_loss,
    et_tc_violation_statistics,
)
from src.proposed.letr_seg import EXPECTED_BASELINE_SHA256, LETRSeg

SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
B1_CHECKPOINT_SHA256 = "68e10e51ccac4e2b5ce6a661849c7003c4a94f6fb9d4406b439c94457445406a"
B2_CHECKPOINT_SHA256 = "899fa5349b6806a4574a3d97101b8a6cc3ba76106a400ade7e537c203b5b2868"
B1_SUMMARY_SHA256 = "bbe33f54745e324574a6dea4a5334b42ed3b42cb3d8c6ab3284e672ef74c1ba5"
B2_SUMMARY_SHA256 = "4d2dd8bb98122b4b60a4131bb503c11ef0c6fd736beed45c8149da1180e035df"
RUN_001_CALIBRATION_SHA256 = "0a0e0e4c17282be6d1a1c2240fb514ca5e19b593f870102169ba24b8c5db4feb"
RUN_001_STOP_SHA256 = "0115accddc1d92f0123c6259f1cbbb8b8df4a8cc6a78063f100b51f2a55a4fd3"
RUN_001_CALIBRATION = PROJECT / "results/proposed_method/b3_hierarchy/run_001/lambda_calibration.json"
RUN_001_STOP = PROJECT / "results/proposed_method/b3_hierarchy/run_001/CALIBRATION_STOP.json"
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
MAX_EPOCHS = 100
EARLY_STOPPING = 10
CALIBRATION_SCANS = 64
SEED = 3
RUN_TAG = "run_002"
RESULT_ROOT = PROJECT / "results/proposed_method/b3_hierarchy/run_002"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b3_hierarchy/run_002"
CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "calibrate", "full"))
    parser.add_argument("--run-tag", default="run_002")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def configure_run_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT, CALIBRATION_PATH
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b3_hierarchy" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b3_hierarchy" / run_tag
    CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"


def training_calibration_scans(
    split_name: str, train_data: list[dict[str, Any]], count: int = CALIBRATION_SCANS
) -> list[dict[str, Any]]:
    if split_name != "train":
        raise RuntimeError("Hierarchy lambda calibration is TRAIN ONLY")
    if count < 64 or len(train_data) < count:
        raise RuntimeError("B3 calibration requires at least 64 fixed TRAIN scans")
    return train_data[:count]


def combine_b3_losses(
    segmentation_loss: torch.Tensor,
    hierarchy_loss: torch.Tensor,
    lambda_hierarchy: float,
) -> torch.Tensor:
    if not math.isfinite(lambda_hierarchy) or lambda_hierarchy <= 0:
        raise ValueError("lambda_hierarchy must be finite and positive")
    return segmentation_loss + lambda_hierarchy * hierarchy_loss


def calculate_lambda_hierarchy(
    segmentation_losses: list[float], hierarchy_losses: list[float], epsilon: float = 1e-8
) -> tuple[float, dict[str, float]]:
    if not segmentation_losses or len(segmentation_losses) != len(hierarchy_losses):
        raise ValueError("Calibration losses must be non-empty and paired")
    segmentation = np.asarray(segmentation_losses, dtype=np.float64)
    hierarchy = np.asarray(hierarchy_losses, dtype=np.float64)
    if not np.isfinite(segmentation).all() or not np.isfinite(hierarchy).all():
        raise RuntimeError("Non-finite TRAIN hierarchy calibration loss")
    median_hierarchy = float(np.median(hierarchy))
    if median_hierarchy <= 0:
        raise RuntimeError(
            "Median TRAIN normalized ET-to-TC hierarchy loss is zero; "
            "B3 has no effective hierarchy signal"
        )
    raw_lambda = 0.10 * float(np.median(segmentation)) / (median_hierarchy + epsilon)
    if not math.isfinite(raw_lambda) or raw_lambda <= 0:
        raise RuntimeError(f"Invalid calculated lambda_hierarchy: {raw_lambda}")
    if raw_lambda > 10:
        raise RuntimeError(
            f"Calculated lambda_hierarchy {raw_lambda} exceeds predeclared limit 10; "
            "stopping B3 without clamping"
        )
    statistics = {
        "median_L_seg": float(np.median(segmentation)),
        "mean_L_seg": float(np.mean(segmentation)),
        "median_L_hier": median_hierarchy,
        "mean_L_hier": float(np.mean(hierarchy)),
        "P25_L_hier": float(np.percentile(hierarchy, 25)),
        "P75_L_hier": float(np.percentile(hierarchy, 75)),
    }
    return raw_lambda, statistics


def b3_config(lambda_hierarchy: float, num_workers: int, ministep: int) -> dict[str, Any]:
    return {
        "experiment": "B3 — ET Residual Refinement plus ET-to-TC Hierarchy",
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
        "optimized_hierarchy": "mean_per_case(sum(ReLU(P_ET-P_TC)) / (sum(P_ET)+1e-8))",
        "TC_to_WT_optimization_term_included": False,
        "hierarchy_reduction": "FP32",
        "optimizer": "Adam",
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "optimizer_scope": "gamma and et_refinement only",
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": MAX_EPOCHS,
        "precision": "CUDA AMP plus corrected GradScaler handling",
        "lambda_temporal": 0.0,
        "lambda_hierarchy": lambda_hierarchy,
        "longitudinal_data_used": False,
        "normal_segmentation_exposures_per_epoch": 792,
        "num_workers": num_workers,
        "cache_ministep": ministep,
        "test_access": False,
    }


def verify_b3_integrity() -> dict[str, Any]:
    base = b1.verify_integrity()
    if base["frozen_split_sha256"] != SPLIT_SHA256:
        raise RuntimeError("Frozen split changed")
    expected = {
        B1_CHECKPOINT: B1_CHECKPOINT_SHA256,
        B2_CHECKPOINT: B2_CHECKPOINT_SHA256,
        B1_SUMMARY: B1_SUMMARY_SHA256,
        B2_SUMMARY: B2_SUMMARY_SHA256,
        RUN_001_CALIBRATION: RUN_001_CALIBRATION_SHA256,
        RUN_001_STOP: RUN_001_STOP_SHA256,
    }
    observed = {str(path): b1.sha256(path) for path in expected}
    for path, digest in expected.items():
        if observed[str(path)] != digest:
            raise RuntimeError(f"Frozen artifact changed: {path}")
    b1_metrics = json.loads(B1_SUMMARY.read_text())["final_validation"]["B1"]
    b2_metrics = json.loads(B2_SUMMARY.read_text())["final_validation"]["B2"]
    if abs(b1_metrics["ET_Dice"] - B1_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B1 result changed")
    if abs(b2_metrics["ET_Dice"] - B2_METRICS["ET_Dice"]) > 1e-9:
        raise RuntimeError("Frozen B2 result changed")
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
        "B3_run_001_calibration_preserved": True,
        "B3_run_001_calibration_sha256": RUN_001_CALIBRATION_SHA256,
        "B3_run_001_stop_record_sha256": RUN_001_STOP_SHA256,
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
        raise RuntimeError(f"B3 initialization is not B0-equivalent: {payload}")
    del model, image, baseline, proposed
    torch.cuda.empty_cache()
    return payload


def hierarchy_gradient_probe(train_data: list[dict[str, Any]], transform: Any) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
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
        hierarchy = et_tc_hierarchy_loss(torch.sigmoid(logits))
        hierarchy.backward()
        gamma_gradient = float(model.gamma.grad.detach())
        adapter_gradient = float(sum(
            parameter.grad.detach().abs().sum()
            for parameter in model.et_refinement.parameters()
            if parameter.grad is not None
        ))
        steps.append({
            "step": step + 1,
            "hierarchy_loss": float(hierarchy.detach()),
            "gamma_gradient_abs": abs(gamma_gradient),
            "adapter_gradient_abs_sum": adapter_gradient,
        })
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("ET-to-TC hierarchy created frozen-backbone gradients")
        if step == 0:
            if not math.isfinite(gamma_gradient) or gamma_gradient == 0:
                raise RuntimeError("ET-to-TC hierarchy did not reach gamma")
            with torch.no_grad():
                model.gamma.add_(-1e-3 * gamma_gradient)
    if steps[1]["adapter_gradient_abs_sum"] <= 0:
        raise RuntimeError("ET-to-TC hierarchy did not reach adapter after gate opened")
    with torch.no_grad():
        after = model(image)
    tc_wt_unchanged = bool(
        torch.equal(tc_before, after[:, 1]) and torch.equal(wt_before, after[:, 2])
    )
    if not tc_wt_unchanged:
        raise RuntimeError("B3 hierarchy probe changed TC/WT")
    del model, image, after
    torch.cuda.empty_cache()
    return {
        "subject": batch["subject"][0],
        "steps": steps,
        "backbone_gradients": False,
        "TC_WT_unchanged": True,
        "passed": True,
    }


def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B3 {RUN_TAG}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything()
    integrity = verify_b3_integrity()
    train_data, _ = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cpu")
    optimizer = b1.create_b1_optimizer(model)
    parameters = b1.parameter_report(model, optimizer)
    parameters["backbone_mode_during_B3_training"] = "eval"
    parameters["adapter_mode_during_B3_training"] = "train"
    equivalence = initialization_equivalence(val_data, eval_transform)
    gradients = hierarchy_gradient_probe(train_data, train_transform)
    payload = {
        "status": "passed",
        "integrity": integrity,
        "parameters": parameters,
        "initialization_equivalence": equivalence,
        "protocol_revision": "run_002 after run_001 stopped with zero optimizer updates",
        "hierarchy_formulation": {
            "optimized_term": "normalized ET subset TC violation mass",
            "formula": "mean_per_case(sum(ReLU(P_ET-P_TC)) / (sum(P_ET)+1e-8))",
            "TC_subset_WT_optimization_term_included": False,
            "reason": "TC and WT are frozen; TC-to-WT has no trainable adapter path",
            "FP32_reduction": True,
        },
        "gradient_probe": gradients,
        "normal_segmentation_exposures_per_epoch": 792,
        "lambda_temporal": 0.0,
        "longitudinal_pair_manifests_read": False,
        "validation_used_for_lambda_selection": False,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "integrity.json", integrity)
    b1.write_json(RESULT_ROOT / "environment.json", b1.environment_report())
    b1.write_json(RESULT_ROOT / "seed_initialization.json", b1.seed_everything())
    b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
    b1.write_json(RESULT_ROOT / "initialization_equivalence.json", equivalence)
    b1.write_json(RESULT_ROOT / "hierarchy_gradient_preflight.json", gradients)
    b1.write_json(RESULT_ROOT / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    preflight = RESULT_ROOT / "preflight.json"
    if not preflight.is_file() or json.loads(preflight.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B3 preflight is required before calibration")
    if CALIBRATION_PATH.exists():
        raise RuntimeError("Refusing to overwrite B3 lambda calibration")
    b1.seed_everything()
    train_data, train_rows = b1.load_split("train")
    calibration_data = training_calibration_scans("train", train_data, CALIBRATION_SCANS)
    calibration_rows = train_rows[:CALIBRATION_SCANS]
    run_001_calibration = json.loads(RUN_001_CALIBRATION.read_text())
    run_001_scan_ids = run_001_calibration.get("scan_ids")
    run_002_scan_ids = [row["scan_id"] for row in calibration_rows]
    if run_002_scan_ids != run_001_scan_ids:
        raise RuntimeError("run_002 calibration scans differ from fixed run_001 TRAIN scans")
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cuda").train()
    model.record_diagnostics = False
    criterion = b1.loss_function()
    segmentation_losses: list[float] = []
    hierarchy_losses: list[float] = []
    violation_counts: list[int] = []
    total_voxels: list[int] = []
    positive_sums: list[float] = []
    max_violations: list[float] = []
    scans_with_violations = 0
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
                    probabilities = torch.sigmoid(logits)
                    hierarchy = et_tc_hierarchy_loss(probabilities)
                diagnostics = et_tc_violation_statistics(probabilities)
                segmentation_losses.append(float(segmentation.detach()))
                hierarchy_losses.append(float(hierarchy.detach()))
                count = int(diagnostics["violating_voxels"])
                violation_counts.append(count)
                total_voxels.append(int(diagnostics["total_voxels"]))
                positive_sums.append(
                    count * float(diagnostics["mean_positive_violation"])
                )
                max_violations.append(float(diagnostics["max_violation"]))
                scans_with_violations += int(count > 0)
    raw_lambda, statistics = calculate_lambda_hierarchy(
        segmentation_losses, hierarchy_losses
    )
    total_violating = sum(violation_counts)
    initial_violations = {
        "ET_gt_TC_violating_voxels": total_violating,
        "total_voxels": sum(total_voxels),
        "ET_gt_TC_violating_voxel_fraction": total_violating / sum(total_voxels),
        "mean_positive_violation": (
            sum(positive_sums) / total_violating if total_violating else 0.0
        ),
        "max_ET_minus_TC_violation": max(max_violations),
        "scans_with_at_least_one_violation": scans_with_violations,
    }
    payload = {
        "status": "completed",
        "protocol_revision": "run_002 normalized ET-violating probability mass",
        "loss_formula": "mean_per_case(sum(ReLU(P_ET-P_TC)) / (sum(P_ET)+1e-8))",
        "supersedes_run_001_lambda": 895.5267631400541,
        "run_001_status": "STOPPED before training: poor whole-volume normalization",
        "B3_optimizer_updates_before_revision": 0,
        "lambda_safety_maximum": 10.0,
        "lambda_clamped": False,
        "calibration_source": "TRAIN ONLY",
        "number_of_calibration_scans": len(calibration_data),
        "scan_ids": [row["scan_id"] for row in calibration_rows],
        **statistics,
        "raw_calculated_lambda": raw_lambda,
        "final_lambda": raw_lambda,
        "target_initial_weighted_hierarchy_fraction": 0.10,
        "observed_median_weighted_hierarchy_fraction": (
            raw_lambda * statistics["median_L_hier"] / statistics["median_L_seg"]
        ),
        "initial_violation_statistics": initial_violations,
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
        "train_hierarchy_loss", "weighted_hierarchy_contribution",
        "ET_gt_TC_violating_voxel_fraction", "mean_positive_ET_TC_violation",
        "max_ET_TC_violation", "scans_with_ET_TC_violation",
        "validation_loss", "validation_et_dice", "validation_tc_dice",
        "validation_wt_dice", "validation_mean_dice",
        "gamma", "tanh_gamma", "residual_mean", "residual_std",
        "residual_abs_mean", "residual_max_abs",
        "lambda_temporal", "lambda_hierarchy", "learning_rate",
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
        "format": "LETR-Seg-B3-v1",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(),
        "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "best_validation_metrics": best_metrics,
        "lambda_temporal": 0.0,
        "lambda_hierarchy": config["lambda_hierarchy"],
        "hierarchy_optimization_term": "normalized ET subset TC violation mass",
        "config": config,
        "B0_checkpoint": str(b1.DEFAULT_BASELINE_CHECKPOINT),
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "B1_reference_checkpoint_sha256": B1_CHECKPOINT_SHA256,
        "B2_reference_checkpoint_sha256": B2_CHECKPOINT_SHA256,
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


def save_b3_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_b3_checkpoint(
    path: str | Path,
    model: LETRSeg,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B3-v1":
        raise RuntimeError("Unsupported B3 checkpoint format")
    if payload.get("B0_checkpoint_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("B3 checkpoint references wrong B0")
    if payload.get("frozen_split_sha256") != SPLIT_SHA256:
        raise RuntimeError("B3 checkpoint references wrong split")
    if payload.get("lambda_temporal") != 0.0:
        raise RuntimeError("B3 checkpoint has temporal supervision enabled")
    if payload.get("hierarchy_optimization_term") != "normalized ET subset TC violation mass":
        raise RuntimeError("B3 checkpoint has the wrong hierarchy term")
    model.load_state_dict(payload["model_state_dict"])
    model.freeze_backbone_for_b1()
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_b3_rng_state(payload: dict[str, Any]) -> None:
    state = payload.get("rng_state")
    if state is None:
        raise RuntimeError("Exact B3 resume requires complete RNG state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def load_frozen_calibration() -> dict[str, Any]:
    if not CALIBRATION_PATH.is_file():
        raise RuntimeError("TRAIN-only B3 lambda calibration is missing")
    calibration = json.loads(CALIBRATION_PATH.read_text())
    if calibration.get("status") != "completed":
        raise RuntimeError("B3 calibration is not completed")
    if calibration.get("protocol_revision") != "run_002 normalized ET-violating probability mass":
        raise RuntimeError("B3 calibration uses the wrong hierarchy normalization")
    if calibration.get("calibration_source") != "TRAIN ONLY":
        raise RuntimeError("B3 calibration source is not TRAIN ONLY")
    if calibration.get("validation_used_for_lambda_selection") is not False:
        raise RuntimeError("Validation entered B3 lambda selection")
    if calibration.get("number_of_calibration_scans") != CALIBRATION_SCANS:
        raise RuntimeError("B3 calibration scan count changed")
    run_001_scan_ids = json.loads(RUN_001_CALIBRATION.read_text()).get("scan_ids")
    if calibration.get("scan_ids") != run_001_scan_ids:
        raise RuntimeError("B3 run_002 calibration scans differ from fixed run_001 scans")
    value = float(calibration["final_lambda"])
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("Frozen lambda_hierarchy is invalid")
    if value > 10:
        raise RuntimeError("Frozen lambda_hierarchy exceeds predeclared limit 10")
    return calibration


def train_b3(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = RESULT_ROOT / "preflight.json"
    if not preflight_path.is_file() or json.loads(preflight_path.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B3 preflight is required")
    calibration = load_frozen_calibration()
    lambda_hierarchy = float(calibration["final_lambda"])
    history_path = RESULT_ROOT / "training_history.csv"
    resuming = args.resume_from is not None
    if resuming:
        if not history_path.is_file() or not CHECKPOINT_ROOT.is_dir():
            raise RuntimeError(f"Cannot resume incomplete B3 structure {RUN_TAG}")
        if not args.resume_from.is_file():
            raise RuntimeError(f"Resume checkpoint does not exist: {args.resume_from}")
    else:
        if history_path.exists() or CHECKPOINT_ROOT.exists():
            raise RuntimeError(f"Refusing to overwrite B3 training {RUN_TAG}")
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
    config = b3_config(lambda_hierarchy, args.num_workers, args.ministep)
    parameters = b1.parameter_report(model, optimizer)
    if config["lambda_temporal"] != 0.0:
        raise RuntimeError("Temporal supervision must remain off in B3")
    if float(model.gamma.detach()) != 0.0 and not resuming:
        raise RuntimeError("Fresh B3 gamma is not zero")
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
        payload = load_b3_checkpoint(
            args.resume_from, model, optimizer, scheduler, scaler
        )
        if payload.get("config") != config:
            raise RuntimeError("Resume checkpoint configuration does not match B3")
        if float(payload["lambda_hierarchy"]) != lambda_hierarchy:
            raise RuntimeError("Resume attempted with changed lambda_hierarchy")
        with history_path.open(encoding="utf-8", newline="") as handle:
            previous_rows = list(csv.DictReader(handle))
        checkpoint_epoch = int(payload["epoch"])
        if not previous_rows or int(previous_rows[-1]["epoch"]) != checkpoint_epoch:
            raise RuntimeError("B3 checkpoint epoch does not match history")
        start_epoch = checkpoint_epoch + 1
        if start_epoch > MAX_EPOCHS:
            raise RuntimeError("B3 checkpoint already reached maximum epoch")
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
        restore_b3_rng_state(payload)
        message = (
            f"resuming checkpoint={args.resume_from} completed_epoch={checkpoint_epoch} "
            f"next_epoch={start_epoch} lambda_hierarchy={lambda_hierarchy:.12g}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    else:
        b1.write_json(RESULT_ROOT / "config.json", config)
        b1.write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
        message = (
            f"starting B3 epoch=1 scans=792 lambda_temporal=0 "
            f"lambda_hierarchy={lambda_hierarchy:.12g} hierarchy=ET_subset_TC_only"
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
            raise RuntimeError("B3 module modes are incorrect")
        total_sum = 0.0
        segmentation_sum = 0.0
        hierarchy_sum = 0.0
        violating_voxels = 0
        observed_voxels = 0
        positive_violation_sum = 0.0
        max_violation = 0.0
        scans_with_violation = 0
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
                    probabilities = torch.sigmoid(logits)
                    hierarchy = et_tc_hierarchy_loss(probabilities)
                    total = combine_b3_losses(
                        segmentation, hierarchy, lambda_hierarchy
                    )
                diagnostics = et_tc_violation_statistics(probabilities)
                if not torch.isfinite(total):
                    epoch_nonfinite_loss_steps += 1
                    nonfinite_loss_steps_total += 1
                    raise RuntimeError(f"Non-finite B3 loss at epoch {epoch}, step {steps + 1}")
                scaler.scale(total).backward()
                if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                    raise RuntimeError("Frozen B0 backbone received B3 gradients")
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
                count = int(diagnostics["violating_voxels"])
                total_sum += float(total.detach())
                segmentation_sum += float(segmentation.detach())
                hierarchy_sum += float(hierarchy.detach())
                violating_voxels += count
                observed_voxels += int(diagnostics["total_voxels"])
                positive_violation_sum += (
                    count * float(diagnostics["mean_positive_violation"])
                )
                max_violation = max(max_violation, float(diagnostics["max_violation"]))
                scans_with_violation += int(count > 0)
                steps += 1

        if steps != 792:
            raise RuntimeError(f"Expected 792 B3 scan exposures, got {steps}")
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
            "train_hierarchy_loss": hierarchy_sum / steps,
            "weighted_hierarchy_contribution": lambda_hierarchy * hierarchy_sum / steps,
            "ET_gt_TC_violating_voxel_fraction": violating_voxels / observed_voxels,
            "mean_positive_ET_TC_violation": (
                positive_violation_sum / violating_voxels if violating_voxels else 0.0
            ),
            "max_ET_TC_violation": max_violation,
            "scans_with_ET_TC_violation": scans_with_violation,
            **validation,
            "gamma": float(model.gamma.detach()),
            "tanh_gamma": float(torch.tanh(model.gamma.detach())),
            "lambda_temporal": 0.0,
            "lambda_hierarchy": lambda_hierarchy,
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
        save_b3_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved:
            save_b3_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (
            f"epoch={epoch} total={row['train_total_loss']:.8f} "
            f"seg={row['train_segmentation_loss']:.8f} "
            f"hier={row['train_hierarchy_loss']:.8f} "
            f"weighted_hier={row['weighted_hierarchy_contribution']:.8f} "
            f"violation_fraction={row['ET_gt_TC_violating_voxel_fraction']:.8g} "
            f"ET={validation['validation_et_dice']:.8f} "
            f"TC={validation['validation_tc_dice']:.8f} "
            f"WT={validation['validation_wt_dice']:.8f} "
            f"mean={validation['validation_mean_dice']:.8f} "
            f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} "
            f"lambda_H={lambda_hierarchy:.8g} amp_scale={row['amp_final_scale']:.0f} "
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
        "final_train_hierarchy_loss": row["train_hierarchy_loss"],
        "final_weighted_hierarchy_contribution": row["weighted_hierarchy_contribution"],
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
        "lambda_hierarchy": lambda_hierarchy,
        "normal_segmentation_exposures_per_epoch": 792,
        "longitudinal_pair_manifests_read": False,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "training_summary.json", summary)
    return summary


def load_b1_reference_model(device: str = "cuda") -> LETRSeg:
    if b1.sha256(B1_CHECKPOINT) != B1_CHECKPOINT_SHA256:
        raise RuntimeError("Frozen B1 checkpoint changed before B3 validation")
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


def detailed_b3_validation(
    b3_model: LETRSeg,
    b1_model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    workers: int,
    ministep: int,
    thresholds: dict[str, float | int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metrics = {
        "B0": DiceMetric(include_background=True, reduction="mean_batch"),
        "B1": DiceMetric(include_background=True, reduction="mean_batch"),
        "B3": DiceMetric(include_background=True, reduction="mean_batch"),
    }
    confusion = {
        key: {"TP": 0, "FP": 0, "FN": 0}
        for key in ("B0", "B1", "B3")
    }
    violations = {
        key: {
            "violating_voxels": 0,
            "total_voxels": 0,
            "positive_sum": 0.0,
            "max_violation": 0.0,
            "scans_with_violations": 0,
        }
        for key in ("B1", "B3")
    }
    rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    b3_model.eval()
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
                b3_model.record_diagnostics = case_index < 12
                logits = {
                    "B3": inference(image, "cuda", b3_model),
                    "B1": inference(image, "cuda", b1_model),
                    "B0": inference(image, "cuda", b3_model.backbone),
                }
                probabilities = {
                    key: torch.sigmoid(value) for key, value in logits.items()
                }
                predictions = {
                    key: [post_transform(item) for item in decollate_batch(value)]
                    for key, value in logits.items()
                }
                for key in ("B0", "B1", "B3"):
                    metrics[key](y_pred=predictions[key], y=target)
                target_et = target[0, 0].cpu().bool()
                predicted_et = {
                    key: predictions[key][0][0].cpu().bool()
                    for key in ("B0", "B1", "B3")
                }
                case_dice = {
                    key: b1.binary_dice(value, target_et)
                    for key, value in predicted_et.items()
                }
                for key, prediction in predicted_et.items():
                    confusion[key]["TP"] += int((prediction & target_et).sum())
                    confusion[key]["FP"] += int((prediction & ~target_et).sum())
                    confusion[key]["FN"] += int((~prediction & target_et).sum())
                case_violations: dict[str, int] = {}
                for key in ("B1", "B3"):
                    diagnostic = et_tc_violation_statistics(probabilities[key])
                    count = int(diagnostic["violating_voxels"])
                    case_violations[key] = count
                    violations[key]["violating_voxels"] += count
                    violations[key]["total_voxels"] += int(diagnostic["total_voxels"])
                    violations[key]["positive_sum"] += (
                        count * float(diagnostic["mean_positive_violation"])
                    )
                    violations[key]["max_violation"] = max(
                        violations[key]["max_violation"],
                        float(diagnostic["max_violation"]),
                    )
                    violations[key]["scans_with_violations"] += int(count > 0)
                gt_voxels = int(target_et.sum())
                rows.append({
                    "subject": subject,
                    "ET_present": bool(target_et.any()),
                    "GT_ET_voxels": gt_voxels,
                    "ET_volume_group": assign_et_volume_group(gt_voxels, thresholds),
                    "B0_ET_predicted_voxels": int(predicted_et["B0"].sum()),
                    "B1_ET_predicted_voxels": int(predicted_et["B1"].sum()),
                    "B3_ET_predicted_voxels": int(predicted_et["B3"].sum()),
                    "B0_ET_Dice": case_dice["B0"],
                    "B1_ET_Dice": case_dice["B1"],
                    "B3_ET_Dice": case_dice["B3"],
                    "B3_minus_B1_ET_Dice": (
                        case_dice["B3"] - case_dice["B1"]
                        if np.isfinite(case_dice["B3"]) and np.isfinite(case_dice["B1"])
                        else float("nan")
                    ),
                    "B1_ET_gt_TC_violating_voxels": case_violations["B1"],
                    "B3_ET_gt_TC_violating_voxels": case_violations["B3"],
                })
                if case_index < 12:
                    residual_rows.append(b3_model.diagnostics().copy())
                case_index += 1
    b3_model.record_diagnostics = False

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

    hierarchy_effect: dict[str, dict[str, float | int]] = {}
    for key, values in violations.items():
        count = int(values["violating_voxels"])
        hierarchy_effect[key] = {
            "ET_gt_TC_violating_voxel_fraction": (
                count / int(values["total_voxels"])
            ),
            "mean_positive_violation": (
                float(values["positive_sum"]) / count if count else 0.0
            ),
            "max_violation": float(values["max_violation"]),
            "scans_with_violations": int(values["scans_with_violations"]),
        }

    precision_recall: dict[str, dict[str, float | int]] = {}
    for key, values in confusion.items():
        tp, fp, fn = values["TP"], values["FP"], values["FN"]
        precision_recall[key] = {
            **values,
            "ET_precision": tp / (tp + fp) if tp + fp else float("nan"),
            "ET_recall": tp / (tp + fn) if tp + fn else float("nan"),
        }

    final = {
        "validation_scans": len(rows),
        **aggregate,
        "reported_frozen_B0": B0_METRICS,
        "reported_frozen_B1": B1_METRICS,
        "reported_frozen_B2": B2_METRICS,
        "hierarchy_effect_secondary": hierarchy_effect,
        "ET_precision_recall_secondary": precision_recall,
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
                for key in ("B0", "B1", "B3")
            },
        }
    return result


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_b3_qualitative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = [
        row for row in rows
        if row["ET_present"] and np.isfinite(row["B3_minus_B1_ET_Dice"])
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

    add(sorted(present, key=lambda row: row["B3_minus_B1_ET_Dice"], reverse=True),
        "largest B3 improvement over B1", 3)
    add(sorted(present, key=lambda row: row["B3_minus_B1_ET_Dice"]),
        "largest B3 deterioration versus B1", 3)
    add([row for row in present if row["ET_volume_group"] == "small"],
        "small ET", 2)
    add(sorted(present, key=lambda row: row["B1_ET_gt_TC_violating_voxels"], reverse=True),
        "B1 ET-outside-TC violation", 2)
    median = float(np.median([row["B3_minus_B1_ET_Dice"] for row in present]))
    add(sorted(present, key=lambda row: abs(row["B3_minus_B1_ET_Dice"] - median)),
        "representative", 2)
    if len(selected) < 12:
        add(sorted(present, key=lambda row: row["subject"]), "systematic fill", 12 - len(selected))
    return selected[:12]


def create_b3_qualitative(
    b3_model: LETRSeg,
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
    b3_model.eval()
    b1_model.eval()
    b3_model.record_diagnostics = False
    for rank, row in enumerate(selected, 1):
        transformed = eval_transform(index[row["subject"]])
        image = transformed["image"].unsqueeze(0).cuda()
        target = transformed["label"][0].cpu().bool()
        with torch.no_grad():
            b3_et = post_transform(inference(image, "cuda", b3_model)[0])[0].cpu().bool()
            b1_et = post_transform(inference(image, "cuda", b1_model)[0])[0].cpu().bool()
            b0_et = post_transform(inference(image, "cuda", b3_model.backbone)[0])[0].cpu().bool()
        union = target | b0_et | b1_et | b3_et
        z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        mri = b1.normalize_slice(image[0, 0, :, :, z].float().cpu().numpy())
        panels = [
            (mri, "T1c MRI", "gray"),
            (target[:, :, z], "Ground-truth ET", "Reds"),
            (b0_et[:, :, z], "B0 ET", "Blues"),
            (b1_et[:, :, z], "B1 ET", "Greens"),
            (b3_et[:, :, z], "B3 ET", "Purples"),
            ((b0_et ^ target)[:, :, z], "B0 error", "magma"),
            ((b1_et ^ target)[:, :, z], "B1 error", "magma"),
            ((b3_et ^ target)[:, :, z], "B3 error", "magma"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for axis, (panel, title, cmap) in zip(axes.flat, panels):
            axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"{row['subject']} | {row['criterion']} | "
            f"B0={row['B0_ET_Dice']:.4f} B1={row['B1_ET_Dice']:.4f} "
            f"B3={row['B3_ET_Dice']:.4f}"
        )
        fig.tight_layout()
        fig.savefig(output / f"{rank:02d}_{row['subject']}.png", dpi=140)
        plt.close(fig)


def final_report_markdown(summary: dict[str, Any]) -> str:
    initialization = json.loads((RESULT_ROOT / "initialization_equivalence.json").read_text())
    calibration = json.loads((RESULT_ROOT / "lambda_calibration.json").read_text())
    config = json.loads((RESULT_ROOT / "config.json").read_text())
    parameters = json.loads((RESULT_ROOT / "trainable_parameters.json").read_text())
    b3_metrics = summary["final_validation"]["B3"]
    hierarchy = summary["final_validation"]["hierarchy_effect_secondary"]
    diagnostic = summary["final_validation"]["ET_precision_recall_secondary"]
    initial = calibration["initial_violation_statistics"]
    tests = summary["tests"]
    conclusion_yes = (
        summary["B3_minus_B1_ET"] > 0
        and summary["hierarchy_violation_fraction_change_B3_minus_B1"] < 0
        and summary["TC_WT_invariant_within_1e-6"]
    )
    return f"""## Protocol revision before B3 training

B3 run_001: calibration only; old whole-volume mean produced lambda_H=895.526763.
Status: STOPPED because normalization diluted sparse violations by the full volume size.
Optimizer updates: 0. Validation scans used for lambda selection: 0. Test scans accessed: 0.

B3 run_002: predeclared normalized ET-subset-TC violating probability mass; TRAIN-only recalibration on the identical fixed 64 cases; lambda frozen before training with the zero-signal and lambda>10 safety gates.

B1 remains the model to beat: ET Dice=0.8851708173751831.

## A. Integrity

B0 checkpoint verified: YES
B0 SHA256: {EXPECTED_BASELINE_SHA256}
B1 result preserved: YES
B2 result preserved: YES
Frozen split verified: YES
Split SHA256: {SPLIT_SHA256}
Test samples accessed: 0

## B. Initialization

Backbone source: checkpoints/segresnet_baseline/run_004/SegResNet_best.pth
Adapter initialization: fresh
Gamma initialization: 0.0
Baseline equivalence: PASSED
ET max diff: {initialization['ET_max_absolute_logit_difference']}
TC max diff: {initialization['TC_max_absolute_logit_difference']}
WT max diff: {initialization['WT_max_absolute_logit_difference']}

## C. Hierarchy formulation

Optimized hierarchy: ET subset TC only
Formula: mean_per_case(sum(ReLU(P_ET-P_TC)) / (sum(P_ET)+1e-8))
TC subset WT optimization term included: NO
Reason: TC and WT frozen; no gradient path to trainable adapter.

## D. Lambda calibration

Source: TRAIN ONLY
Calibration scans: {calibration['number_of_calibration_scans']}
Median L_seg: {calibration['median_L_seg']}
Mean L_seg: {calibration['mean_L_seg']}
Median L_hier: {calibration['median_L_hier']}
Mean L_hier: {calibration['mean_L_hier']}
Calculated lambda: {calibration['raw_calculated_lambda']}
Final lambda: {calibration['final_lambda']}
Validation used: NO
Safety maximum: 10
Lambda clamped: NO

## E. Initial violation statistics

ET>TC violating voxel fraction: {initial['ET_gt_TC_violating_voxel_fraction']}
Mean positive violation: {initial['mean_positive_violation']}
Scans with violations: {initial['scans_with_at_least_one_violation']}

## F. Training configuration

Trainable parameters: {parameters['trainable_parameters']}
Frozen parameters: {parameters['frozen_parameters']}
Optimizer: Adam
LR: 0.0001
Weight decay: 0.00001
Scheduler: CosineAnnealingLR(T_max=100)
Batch: 1
Max epochs: 100
Early stopping: patience 10
Precision: CUDA AMP with corrected overflow handling
Seed: 3
lambda_temporal: 0
lambda_hierarchy: {config['lambda_hierarchy']}

## G. Training outcome

Completed epochs: {summary['epochs_completed']}
Best epoch: {summary['best_epoch']}
Final train loss: {summary['final_train_total_loss']}
Final segmentation loss: {summary['final_train_segmentation_loss']}
Final hierarchy loss: {summary['final_train_hierarchy_loss']}
Initial gamma: 0.0
Best gamma: {summary['best_epoch_gamma']}
Best gate: {summary['best_epoch_tanh_gamma']}
AMP overflows: {summary['amp_overflow_steps']}
Skipped optimizer steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## H. Main validation comparison

| Metric | B0 | B1 | B2 | B3 |
|---|---:|---:|---:|---:|
| ET Dice | {B0_METRICS['ET_Dice']:.6f} | {B1_METRICS['ET_Dice']:.6f} | {B2_METRICS['ET_Dice']:.6f} | {b3_metrics['ET_Dice']:.6f} |
| TC Dice | {B0_METRICS['TC_Dice']:.6f} | {B1_METRICS['TC_Dice']:.6f} | {B2_METRICS['TC_Dice']:.6f} | {b3_metrics['TC_Dice']:.6f} |
| WT Dice | {B0_METRICS['WT_Dice']:.6f} | {B1_METRICS['WT_Dice']:.6f} | {B2_METRICS['WT_Dice']:.6f} | {b3_metrics['WT_Dice']:.6f} |
| Mean Dice | {B0_METRICS['Mean_Dice']:.6f} | {B1_METRICS['Mean_Dice']:.6f} | {B2_METRICS['Mean_Dice']:.6f} | {b3_metrics['Mean_Dice']:.6f} |

B3-B1 ET: {summary['B3_minus_B1_ET']}
B3-B0 ET: {summary['B3_minus_B0_ET']}
B3-B1 Mean: {summary['B3_minus_B1_mean']}
B3-B0 Mean: {summary['B3_minus_B0_mean']}
Gap to ET=0.900: {summary['gap_to_ET_0.900']}

## I. Hierarchy effect

B1 ET>TC violation fraction: {hierarchy['B1']['ET_gt_TC_violating_voxel_fraction']}
B3 ET>TC violation fraction: {hierarchy['B3']['ET_gt_TC_violating_voxel_fraction']}
B1 mean violation: {hierarchy['B1']['mean_positive_violation']}
B3 mean violation: {hierarchy['B3']['mean_positive_violation']}
Anatomical consistency improved: {'YES' if summary['hierarchy_violation_fraction_change_B3_minus_B1'] < 0 else 'NO'}

## J. Precision/recall diagnostic

B1 ET precision: {diagnostic['B1']['ET_precision']}
B1 ET recall: {diagnostic['B1']['ET_recall']}
B3 ET precision: {diagnostic['B3']['ET_precision']}
B3 ET recall: {diagnostic['B3']['ET_recall']}

## K. Mathematical consistency

Expected B3-B1 mean = ΔET/3: {summary['expected_B3_minus_B1_mean']}
Observed: {summary['B3_minus_B1_mean']}
Expected B3-B0 mean = ΔET/3: {summary['expected_B3_minus_B0_mean']}
Observed: {summary['B3_minus_B0_mean']}

## L. Checkpoints

Best checkpoint: {summary['best_checkpoint']}
SHA256: {summary['best_checkpoint_sha256']}
Last checkpoint: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## M. Tests

Total: {tests.get('total', tests.get('full_suite', {}).get('passed', 0) + tests.get('full_suite', {}).get('failed', 0))}
Passed: {tests.get('passed', tests.get('full_suite', {}).get('passed', 0))}
Failed: {tests.get('failed', tests.get('full_suite', {}).get('failed', 0))}

## N. Scientific conclusion

Did hierarchy improve ET beyond B1? {'YES' if summary['B3_minus_B1_ET'] > 0 else 'NO'}
Did hierarchy reduce ET subset TC violations? {'YES' if summary['hierarchy_violation_fraction_change_B3_minus_B1'] < 0 else 'NO'}
Were TC and WT preserved? {'YES' if summary['TC_WT_invariant_within_1e-6'] else 'NO'}
Did mean Dice improve? {'YES' if summary['B3_minus_B1_mean'] > 0 else 'NO'}
How far is ET from 0.900? {summary['gap_to_ET_0.900']}
Does hierarchy deserve inclusion in the final method? {'YES' if conclusion_yes else 'NO based on the predefined validation criterion'}

Test Dice computed: NO
"""


def finalize_b3(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    b1.seed_everything()
    train_data, train_rows = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    thresholds = train_et_volume_tertiles(train_rows)
    b1.write_json(RESULT_ROOT / "train_et_volume_tertiles.json", thresholds)
    _, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    b3_model = b1.build_b1_model("cuda")
    payload = load_b3_checkpoint(CHECKPOINT_ROOT / "best.pth", b3_model)
    b3_model.eval()
    b1_model = load_b1_reference_model("cuda")
    final, rows = detailed_b3_validation(
        b3_model, b1_model, val_data, eval_transform, post_transform,
        args.num_workers, args.ministep, thresholds,
    )
    write_rows(RESULT_ROOT / "validation_per_case.csv", rows)
    volume_groups = et_volume_group_diagnostics(rows, thresholds)
    b1.write_json(RESULT_ROOT / "et_volume_group_diagnostics.json", volume_groups)
    selection = select_b3_qualitative(rows)
    create_b3_qualitative(
        b3_model, b1_model, val_data, eval_transform, post_transform, selection
    )

    b3_metrics = final["B3"]
    delta_b0_et = b3_metrics["ET_Dice"] - B0_METRICS["ET_Dice"]
    delta_b1_et = b3_metrics["ET_Dice"] - B1_METRICS["ET_Dice"]
    delta_b0_mean = b3_metrics["Mean_Dice"] - B0_METRICS["Mean_Dice"]
    delta_b1_mean = b3_metrics["Mean_Dice"] - B1_METRICS["Mean_Dice"]
    expected_b0_mean = delta_b0_et / 3.0
    expected_b1_mean = delta_b1_et / 3.0
    tc_difference = b3_metrics["TC_Dice"] - B0_METRICS["TC_Dice"]
    wt_difference = b3_metrics["WT_Dice"] - B0_METRICS["WT_Dice"]
    invariant = abs(tc_difference) <= 1e-6 and abs(wt_difference) <= 1e-6
    if not invariant:
        raise RuntimeError(
            f"B3 TC/WT invariance failed: TC={tc_difference}, WT={wt_difference}"
        )
    if abs(delta_b0_mean - expected_b0_mean) > 1e-6:
        raise RuntimeError("B3-versus-B0 mean consistency failed")
    if abs(delta_b1_mean - expected_b1_mean) > 1e-6:
        raise RuntimeError("B3-versus-B1 mean consistency failed")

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
    hierarchy = final["hierarchy_effect_secondary"]
    violation_change = (
        hierarchy["B3"]["ET_gt_TC_violating_voxel_fraction"]
        - hierarchy["B1"]["ET_gt_TC_violating_voxel_fraction"]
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
        "B3_minus_B1_ET": delta_b1_et,
        "B3_minus_B1_ET_relative_percentage": 100.0 * delta_b1_et / B1_METRICS["ET_Dice"],
        "B3_minus_B0_ET": delta_b0_et,
        "B3_minus_B1_mean": delta_b1_mean,
        "B3_minus_B0_mean": delta_b0_mean,
        "expected_B3_minus_B0_mean": expected_b0_mean,
        "expected_B3_minus_B1_mean": expected_b1_mean,
        "B3_minus_B0_mean_consistency_error": delta_b0_mean - expected_b0_mean,
        "B3_minus_B1_mean_consistency_error": delta_b1_mean - expected_b1_mean,
        "gap_to_ET_0.900": 0.900000 - b3_metrics["ET_Dice"],
        "TC_difference_from_B0": tc_difference,
        "WT_difference_from_B0": wt_difference,
        "TC_WT_invariant_within_1e-6": invariant,
        "checkpoint_mean_ET_ranking_equivalent": checkpoint_ranking_equivalent,
        "hierarchy_violation_fraction_change_B3_minus_B1": violation_change,
        "best_epoch_gamma": float(best_row["gamma"]),
        "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]),
        "best_epoch_hierarchy_diagnostics": {
            key: float(best_row[key]) if key != "scans_with_ET_TC_violation" else int(best_row[key])
            for key in (
                "train_hierarchy_loss", "weighted_hierarchy_contribution",
                "ET_gt_TC_violating_voxel_fraction",
                "mean_positive_ET_TC_violation", "max_ET_TC_violation",
                "scans_with_ET_TC_violation",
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
        "B2_modified": False,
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
    training = train_b3(args)
    finalize_b3(args, training)


if __name__ == "__main__":
    main()


