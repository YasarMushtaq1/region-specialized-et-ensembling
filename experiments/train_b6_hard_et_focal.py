"""Train B6: exact B1 architecture with TRAIN-calibrated hard-ET focal loss."""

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
from src.proposed.focal_loss import (
    FOCAL_ALPHA,
    FOCAL_EPSILON,
    FOCAL_GAMMA,
    WT_ROI_KERNEL_SIZE,
    WT_ROI_RADIUS,
    binary_focal_with_logits,
    et_focal_loss,
    wt_dilated_roi,
)
from src.proposed.letr_seg import EXPECTED_BASELINE_SHA256, LETRSeg

MAX_EPOCHS = 100
EARLY_STOPPING = 10
CALIBRATION_SCANS = 64
SEED = 3
SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b6_hard_et_focal/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b6_hard_et_focal/run_001"
CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"

REFERENCE_ARTIFACTS = {
    "B1_checkpoint": (
        PROJECT / "checkpoints/proposed_method/b1_et_refinement/run_002_amp_fixed/best.pth",
        "68e10e51ccac4e2b5ce6a661849c7003c4a94f6fb9d4406b439c94457445406a",
    ),
    "B1_summary": (
        PROJECT / "results/proposed_method/b1_et_refinement/run_002_amp_fixed/summary.json",
        "bbe33f54745e324574a6dea4a5334b42ed3b42cb3d8c6ab3284e672ef74c1ba5",
    ),
    "B2_checkpoint": (
        PROJECT / "checkpoints/proposed_method/b2_longitudinal/run_001/best.pth",
        "899fa5349b6806a4574a3d97101b8a6cc3ba76106a400ade7e537c203b5b2868",
    ),
    "B2_summary": (
        PROJECT / "results/proposed_method/b2_longitudinal/run_001/summary.json",
        "4d2dd8bb98122b4b60a4131bb503c11ef0c6fd736beed45c8149da1180e035df",
    ),
    "B3_checkpoint": (
        PROJECT / "checkpoints/proposed_method/b3_hierarchy/run_002/best.pth",
        "fec7151c700b6bcae48f595eb7c7eb1908a4cd2793f720f8c34a2115f080bf34",
    ),
    "B3_summary": (
        PROJECT / "results/proposed_method/b3_hierarchy/run_002/summary.json",
        "c4ce3c703eff50218c8738b7714bd9ad6ebfc51684af726937d5d5ca7399aad1",
    ),
    "B4_checkpoint": (
        PROJECT / "checkpoints/proposed_method/b4_boundary/run_001/best.pth",
        "caf0ceff4ae025e3c2070cdea3b0755abbe4f9abef7bb3f1b6195d2c58c78058",
    ),
    "B4_summary": (
        PROJECT / "results/proposed_method/b4_boundary/run_001/summary.json",
        "b0934d7285424a27895ecb8d06d993d25a88ca12b44a1de12212e7f18cd077bc",
    ),
    "B5_checkpoint": (
        PROJECT / "checkpoints/proposed_method/b5_t1ce_guided/run_001/best.pth",
        "452308beb2fa890a6ad69342bb3e9a30c753aa3d1df87d17f5eb07e126f0fcf3",
    ),
    "B5_summary": (
        PROJECT / "results/proposed_method/b5_t1ce_guided/run_001/summary.json",
        "cfa747628090216636523bacdded9100d40a2dfc73928c0ab920721b5585e538",
    ),
}

HISTORICAL = {
    "B0": 0.8789223432540894,
    "B1": 0.8851708173751831,
    "B2": 0.8847302794456482,
    "B3": 0.8817824125289917,
    "B4": 0.8839850425720215,
    "B5": 0.8820981979370117,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "calibrate", "amp-smoke", "full"))
    parser.add_argument("--run-tag", default="run_001")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def configure_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT, CALIBRATION_PATH
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b6_hard_et_focal" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b6_hard_et_focal" / run_tag
    CALIBRATION_PATH = RESULT_ROOT / "lambda_calibration.json"


def verify_integrity() -> dict[str, Any]:
    base = b1.verify_integrity()
    if base["frozen_split_sha256"] != SPLIT_SHA256:
        raise RuntimeError("Frozen split changed")
    observed = {}
    for name, (path, expected) in REFERENCE_ARTIFACTS.items():
        actual = b1.sha256(path)
        if actual != expected:
            raise RuntimeError(f"Frozen {name} changed: {actual}")
        observed[name] = actual
    return {
        **base,
        "B0_sha256": EXPECTED_BASELINE_SHA256,
        "B1_preserved": True, "B2_preserved": True, "B3_preserved": True,
        "B4_preserved": True, "B5_preserved": True,
        "reference_sha256": observed,
        "test_manifest_read": False, "test_samples_accessed": 0,
    }


def b6_config(lambda_focal: float, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": "B6 — Hard-ET focal supervision in WT-dilated ROI",
        "architecture": "exact B1; frozen B0 plus fresh 19-channel-input ET adapter and gamma=0",
        "loss": "official MONAI DiceLoss plus lambda_F times ET focal loss",
        "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "focal_class_weighting": "symmetric",
        "roi_source": "transformed ground-truth WT", "roi_radius_voxels": WT_ROI_RADIUS,
        "roi_kernel": [WT_ROI_KERNEL_SIZE] * 3, "focal_reduction": "FP32 per case",
        "lambda_focal": lambda_focal,
        "lambda_temporal": 0.0, "lambda_hierarchy": 0.0, "lambda_boundary": 0.0,
        "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 1e-5,
        "optimizer_scope": "gamma and ET adapter only",
        "scheduler": "CosineAnnealingLR", "scheduler_t_max": 100,
        "batch_size": 1, "epochs_maximum": 100, "early_stopping_patience": 10,
        "precision": "CUDA AMP with corrected GradScaler; focal reduction FP32",
        "seed": SEED, "crop": [224, 224, 144], "validation_roi": [240, 240, 160],
        "validation_overlap": 0.5, "train_scans": 792, "validation_scans": 204,
        "num_workers": args.num_workers, "cache_ministep": args.ministep,
        "test_access": False,
    }


def combine_losses(segmentation: torch.Tensor, focal: torch.Tensor, lambda_focal: float) -> torch.Tensor:
    if not math.isfinite(lambda_focal) or not 0 < lambda_focal <= 10:
        raise ValueError("lambda_F must be finite and in (0,10]")
    return segmentation.float() + lambda_focal * focal.float()


def calculate_lambda_focal(
    segmentation_losses: list[float], focal_losses: list[float], epsilon: float = 1e-8
) -> tuple[float, dict[str, float]]:
    if not segmentation_losses or len(segmentation_losses) != len(focal_losses):
        raise ValueError("Calibration losses must be non-empty and paired")
    segmentation = np.asarray(segmentation_losses, dtype=np.float64)
    focal = np.asarray(focal_losses, dtype=np.float64)
    if not np.isfinite(segmentation).all() or not np.isfinite(focal).all():
        raise RuntimeError("Non-finite TRAIN focal calibration loss")
    median_focal = float(np.median(focal))
    if median_focal <= 0:
        raise RuntimeError("Median TRAIN focal loss is zero; B6 has no focal signal")
    value = 0.10 * float(np.median(segmentation)) / (median_focal + epsilon)
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Invalid lambda_F: {value}")
    if value > 10:
        raise RuntimeError(f"Calculated lambda_F {value} exceeds predeclared limit 10")
    return value, {
        "median_L_seg": float(np.median(segmentation)), "mean_L_seg": float(np.mean(segmentation)),
        "median_L_focal": median_focal, "mean_L_focal": float(np.mean(focal)),
        "P25_L_focal": float(np.percentile(focal, 25)),
        "P75_L_focal": float(np.percentile(focal, 75)),
    }


def calibration_selection(
    train_data: list[dict[str, Any]], train_rows: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[int]]:
    if len(train_data) != 792 or len(train_rows) != 792:
        raise RuntimeError("B6 calibration requires the frozen 792-scan TRAIN split")
    ranked = []
    for item, row in zip(train_data, train_rows):
        label = np.asanyarray(nib.load(item["label"]).dataobj)
        ranked.append((int(np.count_nonzero(label == 3)), row["scan_id"], item, row))
    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    indices = np.linspace(0, len(ranked) - 1, CALIBRATION_SCANS, dtype=int)
    selected = [ranked[int(index)] for index in indices]
    return [item[2] for item in selected], [item[3] for item in selected], [item[0] for item in selected]


def initialization_equivalence(val_data: list[dict[str, Any]], transform: Any) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(val_data, transform, 0, 1, 0, False)))
    image = batch["image"].cuda(); model = b1.build_b1_model("cuda").eval()
    with torch.no_grad():
        baseline = inference(image, "cuda", model.backbone)
        proposed = inference(image, "cuda", model)
    differences = (proposed - baseline).abs().flatten(start_dim=2).amax(dim=2)[0]
    result = {
        "subject": batch["subject"][0], "gamma": float(model.gamma),
        "ET_max_absolute_logit_difference": float(differences[0]),
        "TC_max_absolute_logit_difference": float(differences[1]),
        "WT_max_absolute_logit_difference": float(differences[2]),
        "tolerance": 1e-6, "passed": bool(torch.all(differences <= 1e-6)),
    }
    if not result["passed"]: raise RuntimeError(f"B6 B0-equivalence failed: {result}")
    del model, image, baseline, proposed; torch.cuda.empty_cache()
    return result


def focal_gradient_probe(train_data: list[dict[str, Any]], transform: Any) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image, target = batch["image"].cuda(), batch["label"].cuda()
    model = b1.build_b1_model("cuda").train(); model.record_diagnostics = False
    model.zero_grad(set_to_none=True)
    focal = et_focal_loss(model(image)[:, 0:1], target[:, 0:1], target[:, 2:3])
    focal.backward(); gamma_first = float(model.gamma.grad)
    with torch.no_grad(): model.gamma.add_(-1e-3 * model.gamma.grad)
    model.zero_grad(set_to_none=True)
    focal_open = et_focal_loss(model(image)[:, 0:1], target[:, 0:1], target[:, 2:3])
    focal_open.backward()
    adapter_gradient = float(sum(p.grad.abs().sum() for p in model.et_refinement.parameters() if p.grad is not None))
    report = {
        "subject": batch["subject"][0], "focal_loss": float(focal),
        "focal_loss_finite": bool(torch.isfinite(focal)),
        "gamma_gradient_first_step": gamma_first,
        "gamma_gradient_nonzero_finite": math.isfinite(gamma_first) and gamma_first != 0,
        "adapter_gradient_after_gate_abs_sum": adapter_gradient,
        "adapter_gradient_nonzero_finite": math.isfinite(adapter_gradient) and adapter_gradient > 0,
        "backbone_gradients_all_none": all(p.grad is None for p in model.backbone.parameters()),
    }
    if not all(report[key] for key in ("focal_loss_finite", "gamma_gradient_nonzero_finite",
                                       "adapter_gradient_nonzero_finite", "backbone_gradients_all_none")):
        raise RuntimeError(f"B6 gradient probe failed: {report}")
    del model, image, target; torch.cuda.empty_cache()
    return report


def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B6 {RUN_TAG}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False); b1.seed_everything(SEED)
    integrity = verify_integrity(); train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model(); optimizer = b1.create_b1_optimizer(model)
    parameters = b1.parameter_report(model, optimizer)
    equivalence = initialization_equivalence(val_data, eval_transform)
    gradients = focal_gradient_probe(train_data, train_transform)
    payload = {
        "status": "passed", "integrity": integrity, "parameters": parameters,
        "initialization_equivalence": equivalence, "focal_gradient_probe": gradients,
        "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "roi_radius": WT_ROI_RADIUS, "roi_kernel": [WT_ROI_KERNEL_SIZE] * 3,
        "validation_used_for_calibration": False, "test_samples_accessed": 0,
    }
    for name, value in (("integrity.json", integrity), ("environment.json", b1.environment_report()),
                        ("seed_initialization.json", b1.seed_everything(SEED)),
                        ("trainable_parameters.json", parameters),
                        ("initialization_equivalence.json", equivalence),
                        ("focal_gradient_preflight.json", gradients), ("preflight.json", payload)):
        b1.write_json(RESULT_ROOT / name, value)
    print(json.dumps(payload, indent=2), flush=True)


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    if not (RESULT_ROOT / "preflight.json").is_file(): raise RuntimeError("B6 preflight required")
    if CALIBRATION_PATH.exists(): raise RuntimeError("Refusing to overwrite B6 calibration")
    b1.seed_everything(SEED); train_data, train_rows = b1.load_split("train")
    selected, selected_rows, full_et = calibration_selection(train_data, train_rows)
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cuda").eval(); criterion = b1.loss_function()
    seg_losses, focal_losses, roi_counts, et_counts = [], [], [], []
    boundaries = np.linspace(0, len(selected), args.ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(selected, train_transform, boundaries[chunk], boundaries[chunk + 1], 0, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda()
                logits = model(image)
                segmentation = criterion(logits, target)
                roi = wt_dilated_roi(target[:, 2:3])
                focal_voxels = binary_focal_with_logits(logits[:, 0:1], target[:, 0:1])
                focal = (focal_voxels.float() * roi.float()).sum() / (roi.float().sum() + FOCAL_EPSILON)
                seg_losses.append(float(segmentation)); focal_losses.append(float(focal))
                roi_counts.append(float(roi.sum())); et_counts.append(float(target[:, 0:1].sum()))
    value, statistics = calculate_lambda_focal(seg_losses, focal_losses)
    payload = {
        "status": "calibrated_and_frozen", "calibration_source": "TRAIN ONLY",
        "number_of_calibration_scans": CALIBRATION_SCANS,
        "selection": "deterministic evenly spaced ranks across TRAIN full-volume ET counts",
        "selected_scan_ids": [row["scan_id"] for row in selected_rows],
        "selected_full_volume_ET_voxels": full_et, **statistics,
        "median_ROI_voxels": float(np.median(roi_counts)), "mean_ROI_voxels": float(np.mean(roi_counts)),
        "median_ET_voxels": float(np.median(et_counts)), "mean_ET_voxels": float(np.mean(et_counts)),
        "raw_calculated_lambda": value, "final_lambda": value,
        "formula": "0.10*median(L_seg)/(median(L_focal)+1e-8)",
        "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "roi_radius_voxels": WT_ROI_RADIUS, "roi_kernel": [WT_ROI_KERNEL_SIZE] * 3,
        "optimizer_updates": 0, "validation_used": False, "test_samples_accessed": 0,
    }
    b1.write_json(CALIBRATION_PATH, payload); b1.write_json(RESULT_ROOT / "config.json", b6_config(value, args))
    print(json.dumps(payload, indent=2), flush=True); return payload


def load_calibration() -> dict[str, Any]:
    if not CALIBRATION_PATH.is_file(): raise RuntimeError("Frozen B6 calibration required")
    value = json.loads(CALIBRATION_PATH.read_text())
    if value.get("calibration_source") != "TRAIN ONLY" or value.get("validation_used") is not False:
        raise RuntimeError("Invalid B6 calibration source")
    if value.get("number_of_calibration_scans") != 64: raise RuntimeError("B6 calibration count changed")
    if value.get("focal_gamma") != 2.0 or value.get("focal_alpha") != 0.5:
        raise RuntimeError("B6 focal protocol changed after calibration")
    if value.get("roi_radius_voxels") != 5 or value.get("roi_kernel") != [11, 11, 11]:
        raise RuntimeError("B6 ROI protocol changed after calibration")
    lambda_focal = float(value["final_lambda"])
    if not math.isfinite(lambda_focal) or not 0 < lambda_focal <= 10:
        raise RuntimeError("Frozen B6 lambda is unsafe")
    return value


def run_amp_smoke(args: argparse.Namespace) -> None:
    calibration = load_calibration(); lambda_focal = float(calibration["final_lambda"])
    b1.seed_everything(SEED); train_data, _ = b1.load_split("train")
    transform, _, _, _ = get_transformations((224, 224, 144))
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image, target = batch["image"].cuda(), batch["label"].cuda()
    model = b1.build_b1_model("cuda"); optimizer = b1.create_b1_optimizer(model)
    scaler = torch.amp.GradScaler("cuda"); criterion = b1.loss_function()
    def step(inject: bool = False) -> tuple[float, dict[str, Any]]:
        model.train(); optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = model(image); segmentation = criterion(logits, target)
        focal = et_focal_loss(logits[:, 0:1], target[:, 0:1], target[:, 2:3])
        total = combine_losses(segmentation, focal, lambda_focal)
        scaler.scale(total).backward()
        if inject: model.gamma.grad.fill_(float("inf"))
        return float(total), b1.finish_amp_optimizer_step(model, optimizer, scaler)
    first, normal = step(); before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    _, overflow = step(True)
    unchanged = all(torch.equal(before[name], p) for name, p in model.named_parameters() if p.requires_grad)
    recovered_loss, recovered = step()
    report = {
        "status": "passed", "normal_loss": first, "normal_step_finite": not normal["amp_overflow"],
        "overflow_induced": overflow["amp_overflow"], "overflow_step_skipped": overflow["optimizer_step_skipped"],
        "overflow_parameters_unchanged": unchanged,
        "scaler_reduced": overflow["scale_after"] < overflow["scale_before"],
        "recovered_loss": recovered_loss, "next_step_succeeded": not recovered["amp_overflow"],
        "parameters_finite": b1.parameters_are_finite(model),
        "optimizer_state_finite": b1.optimizer_state_is_finite(optimizer),
        "backbone_gradients_all_none": all(p.grad is None for p in model.backbone.parameters()),
        "lambda_focal": lambda_focal, "test_samples_accessed": 0,
    }
    if not all(report[key] for key in ("normal_step_finite", "overflow_induced", "overflow_step_skipped",
                                       "overflow_parameters_unchanged", "scaler_reduced", "next_step_succeeded",
                                       "parameters_finite", "optimizer_state_finite", "backbone_gradients_all_none")):
        report["status"] = "failed"; raise RuntimeError(f"B6 AMP smoke failed: {report}")
    b1.write_json(RESULT_ROOT / "amp_smoke.json", report); print(json.dumps(report, indent=2), flush=True)


def checkpoint_payload(
    model: LETRSeg, optimizer: torch.optim.Optimizer, scheduler: Any, scaler: Any,
    epoch: int, best: dict[str, float], config: dict[str, Any], lambda_focal: float,
    consecutive: int,
) -> dict[str, Any]:
    return {
        "format": "LETR-Seg-B6-v1", "epoch": epoch, "model_state_dict": model.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(), "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(), "best_validation_metrics": best,
        "lambda_focal": lambda_focal, "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
        "roi_radius_voxels": WT_ROI_RADIUS, "roi_kernel": [WT_ROI_KERNEL_SIZE] * 3,
        "config": config, "seed": SEED, "B0_checkpoint_reference": str(b1.DEFAULT_BASELINE_CHECKPOINT),
        "B0_checkpoint_sha256": EXPECTED_BASELINE_SHA256, "frozen_split_sha256": SPLIT_SHA256,
        "backbone_frozen": True, "consecutive_amp_overflows": consecutive,
        "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                      "pytorch_cpu": torch.get_rng_state(), "pytorch_cuda_all": torch.cuda.get_rng_state_all()},
        "test_samples_accessed": 0,
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(".pth.tmp")
    torch.save(payload, temporary); temporary.replace(path)


def load_checkpoint(path: Path, model: LETRSeg, optimizer=None, scheduler=None, scaler=None) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B6-v1" or payload.get("B0_checkpoint_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Invalid B6 checkpoint")
    if payload.get("focal_gamma") != 2.0 or payload.get("focal_alpha") != 0.5 or payload.get("roi_radius_voxels") != 5:
        raise RuntimeError("B6 checkpoint focal protocol mismatch")
    model.load_state_dict(payload["model_state_dict"]); model.freeze_backbone_for_b1()
    if optimizer is not None: optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None: scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None: scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_rng(payload: dict[str, Any]) -> None:
    state = payload["rng_state"]; random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"]); torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def validate_epoch(model, val_data, transform, post, criterion, workers, ministep) -> dict[str, float]:
    official = DiceMetric(include_background=True, reduction="mean")
    regions = DiceMetric(include_background=True, reduction="mean_batch")
    loss_sum = 0.0; count = tp = fp = fn = 0; diagnostics = []
    model.eval(); boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); model.record_diagnostics = count < 4
                logits = inference(image, "cuda", model); loss_sum += float(criterion(logits, target))
                prediction = [post(item) for item in decollate_batch(logits)]
                official(y_pred=prediction, y=target); regions(y_pred=prediction, y=target)
                pred_et, target_et = prediction[0][0].bool(), target[0, 0].bool()
                tp += int((pred_et & target_et).sum()); fp += int((pred_et & ~target_et).sum()); fn += int((~pred_et & target_et).sum())
                if count < 4: diagnostics.append(model.diagnostics().copy())
                count += 1
    channels = [float(value) for value in regions.aggregate()]
    result = {
        "validation_loss": loss_sum / count, "validation_official_mean_dice": float(official.aggregate()),
        "validation_arithmetic_mean_dice": float(np.mean(channels)),
        "validation_et_dice": channels[0], "validation_tc_dice": channels[1], "validation_wt_dice": channels[2],
        "validation_et_precision": tp / (tp + fp), "validation_et_recall": tp / (tp + fn),
        "residual_mean": float(np.mean([row["et_residual_mean"] for row in diagnostics])),
        "residual_std": float(np.mean([row["et_residual_std"] for row in diagnostics])),
        "residual_abs_mean": float(np.mean([row["et_residual_abs_mean"] for row in diagnostics])),
        "residual_max_abs": float(np.max([row["et_residual_max_abs"] for row in diagnostics])),
    }
    model.record_diagnostics = False; official.reset(); regions.reset(); return result


def history_fields() -> list[str]:
    return ["epoch", "train_total_loss", "train_segmentation_loss", "train_focal_loss",
            "weighted_focal_loss", "roi_voxels_mean", "roi_voxels_median", "et_voxels_mean",
            "et_voxels_median", "validation_loss", "validation_et_dice", "validation_tc_dice",
            "validation_wt_dice", "validation_official_mean_dice", "validation_arithmetic_mean_dice",
            "validation_et_precision", "validation_et_recall", "gamma", "tanh_gamma", "residual_mean",
            "residual_std", "residual_abs_mean", "residual_max_abs", "learning_rate", "amp_initial_scale",
            "amp_minimum_scale", "amp_maximum_scale", "amp_final_scale", "amp_overflow_steps",
            "optimizer_steps_skipped", "nonfinite_loss_steps", "epoch_time_seconds",
            "peak_allocated_vram_bytes", "peak_reserved_vram_bytes"]


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists: writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> dict[str, Any]:
    if json.loads((RESULT_ROOT / "preflight.json").read_text()).get("status") != "passed": raise RuntimeError("B6 preflight required")
    if json.loads((RESULT_ROOT / "amp_smoke.json").read_text()).get("status") != "passed": raise RuntimeError("B6 AMP smoke required")
    calibration = load_calibration(); lambda_focal = float(calibration["final_lambda"])
    history_path, log_path = RESULT_ROOT / "training_history.csv", RESULT_ROOT / "training.log"
    resuming = args.resume_from is not None
    if not resuming and (history_path.exists() or CHECKPOINT_ROOT.exists()): raise RuntimeError("Refusing to overwrite B6 training")
    if not resuming: CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything(SEED); train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, post = get_transformations((224, 224, 144))
    model = b1.build_b1_model("cuda"); optimizer = b1.create_b1_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda"); criterion = b1.loss_function(); config = b6_config(lambda_focal, args)
    torch.backends.cudnn.benchmark = True
    start, best_epoch, best_metric, best = 1, 0, -math.inf, {}; times = []
    peak_allocated = peak_reserved = total_overflows = total_skips = total_nonfinite = consecutive = 0
    initial_scale = minimum_scale = maximum_scale = float(scaler.get_scale())
    if resuming:
        payload = load_checkpoint(args.resume_from, model, optimizer, scheduler, scaler)
        if payload["config"] != config or float(payload["lambda_focal"]) != lambda_focal: raise RuntimeError("B6 resume mismatch")
        rows = list(csv.DictReader(history_path.open())); start = int(payload["epoch"]) + 1
        if not rows or int(rows[-1]["epoch"]) != start - 1: raise RuntimeError("B6 resume history mismatch")
        best = payload["best_validation_metrics"]; best_epoch = int(best["epoch"]); best_metric = float(best["Official_Mean_Dice"])
        times = [float(row["epoch_time_seconds"]) for row in rows]
        peak_allocated = max(int(row["peak_allocated_vram_bytes"]) for row in rows); peak_reserved = max(int(row["peak_reserved_vram_bytes"]) for row in rows)
        initial_scale = float(rows[0]["amp_initial_scale"]); minimum_scale = min(float(row["amp_minimum_scale"]) for row in rows)
        maximum_scale = max(float(row["amp_maximum_scale"]) for row in rows)
        total_overflows = sum(int(row["amp_overflow_steps"]) for row in rows); total_skips = sum(int(row["optimizer_steps_skipped"]) for row in rows)
        total_nonfinite = sum(int(row["nonfinite_loss_steps"]) for row in rows); consecutive = int(payload["consecutive_amp_overflows"])
        restore_rng(payload); message = f"resuming B6 completed_epoch={start-1} next_epoch={start} lambda_F={lambda_focal:.12g}"
    else: message = f"starting B6 epoch=1 scans=792 lambda_F={lambda_focal:.12g} focal_gamma=2 alpha=0.5 WT_ROI_radius=5"
    print(message, flush=True)
    with log_path.open("a") as handle: handle.write(message + "\n")
    for epoch in range(start, MAX_EPOCHS + 1):
        began = time.perf_counter(); lr = optimizer.param_groups[0]["lr"]; torch.cuda.reset_peak_memory_stats(); model.train()
        total_sum = seg_sum = focal_sum = 0.0; roi_counts = []; et_counts = []; steps = overflows = skips = nonfinite = 0
        epoch_initial = epoch_min = epoch_max = float(scaler.get_scale())
        boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(train_data, train_transform, boundaries[chunk], boundaries[chunk + 1], args.num_workers, True)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(image); segmentation = criterion(logits, target)
                roi = wt_dilated_roi(target[:, 2:3])
                focal_voxels = binary_focal_with_logits(logits[:, 0:1], target[:, 0:1])
                focal = (focal_voxels.float() * roi.float()).sum() / (roi.float().sum() + FOCAL_EPSILON)
                total = combine_losses(segmentation, focal, lambda_focal)
                if not torch.isfinite(total): nonfinite += 1; total_nonfinite += 1; raise RuntimeError(f"Non-finite B6 loss epoch={epoch} step={steps+1}")
                scaler.scale(total).backward()
                if any(p.grad is not None for p in model.backbone.parameters()): raise RuntimeError("B6 gradient reached frozen B0")
                amp = b1.finish_amp_optimizer_step(model, optimizer, scaler, consecutive_overflows=consecutive); consecutive = amp["consecutive_overflows"]
                epoch_min = min(epoch_min, amp["scale_after"]); epoch_max = max(epoch_max, amp["scale_after"])
                minimum_scale = min(minimum_scale, amp["scale_after"]); maximum_scale = max(maximum_scale, amp["scale_after"])
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"])
                total_overflows += int(amp["amp_overflow"]); total_skips += int(amp["optimizer_step_skipped"])
                total_sum += float(total); seg_sum += float(segmentation); focal_sum += float(focal)
                roi_counts.append(float(roi.sum())); et_counts.append(float(target[:, 0:1].sum())); steps += 1
        if steps != 792: raise RuntimeError(f"Expected 792 B6 exposures, got {steps}")
        scheduler.step(); validation = validate_epoch(model, val_data, eval_transform, post, criterion, args.num_workers, args.ministep)
        seconds = time.perf_counter() - began; times.append(seconds); allocated = torch.cuda.max_memory_allocated(); reserved = torch.cuda.max_memory_reserved()
        peak_allocated, peak_reserved = max(peak_allocated, allocated), max(peak_reserved, reserved)
        row = {"epoch": epoch, "train_total_loss": total_sum / steps, "train_segmentation_loss": seg_sum / steps,
               "train_focal_loss": focal_sum / steps, "weighted_focal_loss": lambda_focal * focal_sum / steps,
               "roi_voxels_mean": float(np.mean(roi_counts)), "roi_voxels_median": float(np.median(roi_counts)),
               "et_voxels_mean": float(np.mean(et_counts)), "et_voxels_median": float(np.median(et_counts)), **validation,
               "gamma": float(model.gamma), "tanh_gamma": float(torch.tanh(model.gamma)), "learning_rate": lr,
               "amp_initial_scale": epoch_initial, "amp_minimum_scale": epoch_min, "amp_maximum_scale": epoch_max,
               "amp_final_scale": float(scaler.get_scale()), "amp_overflow_steps": overflows,
               "optimizer_steps_skipped": skips, "nonfinite_loss_steps": nonfinite, "epoch_time_seconds": seconds,
               "peak_allocated_vram_bytes": allocated, "peak_reserved_vram_bytes": reserved}
        append_csv(history_path, history_fields(), row)
        improved = validation["validation_official_mean_dice"] > best_metric
        if improved:
            best_metric, best_epoch = validation["validation_official_mean_dice"], epoch
            best = {"epoch": epoch, "ET_Dice": validation["validation_et_dice"], "TC_Dice": validation["validation_tc_dice"],
                    "WT_Dice": validation["validation_wt_dice"], "Official_Mean_Dice": validation["validation_official_mean_dice"],
                    "Arithmetic_Mean_Dice": validation["validation_arithmetic_mean_dice"]}
        payload = checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best, config, lambda_focal, consecutive)
        save_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved: save_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (f"epoch={epoch} total={row['train_total_loss']:.8f} seg={row['train_segmentation_loss']:.8f} "
                   f"focal={row['train_focal_loss']:.8f} weighted_focal={row['weighted_focal_loss']:.8f} "
                   f"ET={validation['validation_et_dice']:.8f} TC={validation['validation_tc_dice']:.8f} "
                   f"WT={validation['validation_wt_dice']:.8f} arithmetic_mean={validation['validation_arithmetic_mean_dice']:.8f} "
                   f"precision={validation['validation_et_precision']:.8f} recall={validation['validation_et_recall']:.8f} "
                   f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} amp_scale={row['amp_final_scale']:.0f} "
                   f"overflows={overflows} seconds={seconds:.1f} best_epoch={best_epoch}")
        print(message, flush=True)
        with log_path.open("a") as handle: handle.write(message + "\n")
        if epoch - best_epoch == EARLY_STOPPING:
            print(f"early_stopping epoch={epoch}", flush=True)
            with log_path.open("a") as handle: handle.write(f"early_stopping epoch={epoch}\n")
            break
    summary = {"status": "training_completed", "epochs_completed": epoch, "best_epoch": best_epoch,
               "early_stopping_triggered": epoch < MAX_EPOCHS, "final_train_total_loss": row["train_total_loss"],
               "final_train_segmentation_loss": row["train_segmentation_loss"], "final_train_focal_loss": row["train_focal_loss"],
               "final_weighted_focal_loss": row["weighted_focal_loss"], "final_gamma": row["gamma"],
               "final_tanh_gamma": row["tanh_gamma"], "training_time_seconds": float(sum(times)),
               "mean_epoch_seconds": float(np.mean(times)), "peak_allocated_vram_bytes": peak_allocated,
               "peak_reserved_vram_bytes": peak_reserved, "amp_overflow_steps": total_overflows,
               "optimizer_steps_skipped": total_skips, "nonfinite_loss_steps": total_nonfinite,
               "nan_count": 0, "inf_count": 0, "initial_amp_scale": initial_scale,
               "minimum_amp_scale": minimum_scale, "maximum_amp_scale": maximum_scale,
               "final_amp_scale": float(scaler.get_scale()), "best_validation_during_training": best,
               "lambda_focal": lambda_focal, "test_samples_accessed": 0}
    b1.write_json(RESULT_ROOT / "training_summary.json", summary); return summary


def load_b1_reference() -> LETRSeg:
    path, expected = REFERENCE_ARTIFACTS["B1_checkpoint"]
    if b1.sha256(path) != expected: raise RuntimeError("B1 changed")
    model = b1.build_b1_model("cuda"); payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"]); model.freeze_backbone_for_b1(); model.eval(); model.record_diagnostics = False
    return model


def train_tertiles(rows: list[dict[str, str]]) -> dict[str, Any]:
    volumes = []
    for row in rows:
        label = np.asanyarray(nib.load(b1.resolve(row["seg_path"])).dataobj); count = int(np.count_nonzero(label == 3))
        if count > 0: volumes.append(count)
    lower, upper = np.quantile(np.asarray(volumes, dtype=np.float64), [1 / 3, 2 / 3])
    return {"source": "TRAIN ground-truth ET volumes only", "small_upper_voxels": float(lower),
            "medium_upper_voxels": float(upper), "positive_train_scans": len(volumes), "validation_used": False}


def volume_group(voxels: int, thresholds: dict[str, Any]) -> str:
    if voxels <= 0: return "empty"
    if voxels <= thresholds["small_upper_voxels"]: return "small"
    if voxels <= thresholds["medium_upper_voxels"]: return "medium"
    return "large"


def detailed_validation(model, b1_model, val_data, transform, post, workers, ministep, thresholds):
    metrics = {key: DiceMetric(include_background=True, reduction="mean_batch") for key in ("B0", "B1", "B6")}
    confusion = {key: {"TP": 0, "FP": 0, "FN": 0} for key in metrics}; rows = []; boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); subject = batch["subject"][0]
                logits = {"B6": inference(image, "cuda", model), "B1": inference(image, "cuda", b1_model),
                          "B0": inference(image, "cuda", model.backbone)}
                predictions = {key: [post(item) for item in decollate_batch(value)] for key, value in logits.items()}
                for key in metrics: metrics[key](y_pred=predictions[key], y=target)
                target_et = target[0, 0].cpu().bool(); gt = int(target_et.sum()); predicted = {key: value[0][0].cpu().bool() for key, value in predictions.items()}
                case = {key: b1.binary_dice(value, target_et) for key, value in predicted.items()}; per_case_pr = {}
                for key, value in predicted.items():
                    tp, fp, fn = int((value & target_et).sum()), int((value & ~target_et).sum()), int((~value & target_et).sum())
                    confusion[key]["TP"] += tp; confusion[key]["FP"] += fp; confusion[key]["FN"] += fn
                    per_case_pr[key] = (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"))
                rows.append({"case_ID": subject, "ET_volume": gt, "ET_volume_group": volume_group(gt, thresholds),
                             "B0_ET_Dice": case["B0"], "B1_ET_Dice": case["B1"], "B6_ET_Dice": case["B6"],
                             "B6_minus_B1_ET_difference": case["B6"] - case["B1"] if np.isfinite(case["B6"]) and np.isfinite(case["B1"]) else float("nan"),
                             "B1_precision": per_case_pr["B1"][0], "B1_recall": per_case_pr["B1"][1],
                             "B6_precision": per_case_pr["B6"][0], "B6_recall": per_case_pr["B6"][1]})
    aggregate = {}
    for key, metric in metrics.items():
        values = [float(value) for value in metric.aggregate()]; aggregate[key] = {"ET_Dice": values[0], "TC_Dice": values[1],
                                                                                   "WT_Dice": values[2], "Mean_Dice": float(np.mean(values))}; metric.reset()
    pr = {}
    for key, values in confusion.items():
        tp, fp, fn = values["TP"], values["FP"], values["FN"]
        pr[key] = {**values, "ET_precision": tp / (tp + fp), "ET_recall": tp / (tp + fn)}
    deltas = [row["B6_minus_B1_ET_difference"] for row in rows if np.isfinite(row["B6_minus_B1_ET_difference"])]
    return {"validation_scans": len(rows), **aggregate, "ET_precision_recall": pr,
            "B6_vs_B1_per_case": {"wins": sum(x > 1e-12 for x in deltas), "losses": sum(x < -1e-12 for x in deltas),
                                  "ties": sum(abs(x) <= 1e-12 for x in deltas), "mean_delta": float(np.mean(deltas)),
                                  "median_delta": float(np.median(deltas))}, "test_samples_accessed": 0}, rows


def group_analysis(rows, thresholds):
    result = {"thresholds": thresholds, "secondary_only": True}
    for group in ("small", "medium", "large"):
        subset = [row for row in rows if row["ET_volume_group"] == group]
        result[group] = {"validation_scans": len(subset), **{key: float(np.mean([row[f"{key}_ET_Dice"] for row in subset
                                                                                if np.isfinite(row[f"{key}_ET_Dice"])]))
                                                                 for key in ("B0", "B1", "B6")}}
    return result


def select_qualitative(rows):
    present = [row for row in rows if row["ET_volume"] > 0 and np.isfinite(row["B6_minus_B1_ET_difference"])]; selected = []; used = set()
    def add(candidates, criterion, count):
        added = 0
        for row in candidates:
            if row["case_ID"] in used: continue
            selected.append({"criterion": criterion, **row}); used.add(row["case_ID"]); added += 1
            if added == count: break
    add(sorted(present, key=lambda row: row["B6_minus_B1_ET_difference"], reverse=True), "largest improvement", 3)
    add(sorted(present, key=lambda row: row["B6_minus_B1_ET_difference"]), "largest deterioration", 3)
    for group in ("small", "medium", "large"): add([row for row in present if row["ET_volume_group"] == group], f"{group} ET", 1)
    add(sorted(present, key=lambda row: row["case_ID"]), "systematic fill", 12 - len(selected)); return selected[:12]


def qualitative(model, b1_model, val_data, transform, post, selected):
    output = RESULT_ROOT / "qualitative"; output.mkdir(parents=True, exist_ok=True); index = {item["subject"]: item for item in val_data}
    with (output / "selection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0].keys())); writer.writeheader(); writer.writerows(selected)
    for rank, row in enumerate(selected, 1):
        transformed = transform(index[row["case_ID"]]); image = transformed["image"].unsqueeze(0).cuda(); target = transformed["label"][0].cpu().bool()
        with torch.no_grad():
            b1_et = post(inference(image, "cuda", b1_model)[0])[0].cpu().bool(); b6_et = post(inference(image, "cuda", model)[0])[0].cpu().bool()
        union = target | b1_et | b6_et; z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        panels = [(b1.normalize_slice(image[0, 0, :, :, z].cpu().numpy()), "MRI", "gray"), (target[:, :, z], "GT ET", "Reds"),
                  (b1_et[:, :, z], "B1", "Greens"), (b6_et[:, :, z], "B6", "Purples"),
                  ((b1_et ^ target)[:, :, z], "B1 error", "magma"), ((b6_et ^ target)[:, :, z], "B6 error", "magma")]
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        for axis, (panel, title, cmap) in zip(axes.flat, panels): axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap); axis.set_title(title); axis.axis("off")
        fig.suptitle(f"{row['case_ID']} | {row['criterion']} | B1={row['B1_ET_Dice']:.4f} B6={row['B6_ET_Dice']:.4f}")
        fig.tight_layout(); fig.savefig(output / f"{rank:02d}_{row['case_ID']}.png", dpi=140); plt.close(fig)


def final_report(summary: dict[str, Any]) -> str:
    calibration = json.loads(CALIBRATION_PATH.read_text()); params = json.loads((RESULT_ROOT / "trainable_parameters.json").read_text())
    final, groups, pr, tests = summary["final_validation"], summary["ET_volume_analysis"], summary["final_validation"]["ET_precision_recall"], summary["tests"]
    table = "\n".join(f"| {key} | {HISTORICAL[key]:.6f} |" for key in ("B0", "B1", "B2", "B3", "B4", "B5")) + f"\n| B6 | {final['B6']['ET_Dice']:.6f} |"
    return f"""## A. Integrity

B0 hash: {EXPECTED_BASELINE_SHA256}
B1 preserved: YES
B2 preserved: YES
B3 preserved: YES
B4 preserved: YES
B5 preserved: YES
Split SHA256: {SPLIT_SHA256}
Test samples accessed: 0

## B. B6 formulation

Architecture: identical to B1
Focal gamma: 2
Focal alpha: 0.5
ROI: WT-dilated
ROI radius: 5 voxels
Kernel: 11×11×11

## C. Calibration

Source: TRAIN ONLY
Calibration scans: 64
Median L_seg: {calibration['median_L_seg']}
Mean L_seg: {calibration['mean_L_seg']}
Median L_focal: {calibration['median_L_focal']}
Mean L_focal: {calibration['mean_L_focal']}
Calculated lambda_F: {calibration['raw_calculated_lambda']}
Final lambda_F: {calibration['final_lambda']}
Validation used: NO

## D. Training

Trainable parameters: {params['trainable_parameters']}
Frozen parameters: {params['frozen_parameters']}
Optimizer: Adam; LR: 0.0001; weight decay: 0.00001
Scheduler: CosineAnnealingLR(T_max=100)
Batch: 1; max epochs: 100; patience: 10
Precision: corrected CUDA AMP; focal reduction FP32
Seed: 3
lambda_F: {summary['lambda_focal']}

## E. Outcome

Completed epochs: {summary['epochs_completed']}
Best epoch: {summary['best_epoch']}
Final total loss: {summary['final_train_total_loss']}
Final Dice loss: {summary['final_train_segmentation_loss']}
Final focal loss: {summary['final_train_focal_loss']}
Gamma: {summary['best_epoch_gamma']}
Gate: {summary['best_epoch_tanh_gamma']}
AMP overflows: {summary['amp_overflow_steps']}
Skipped steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## F. Main comparison

| Model | ET Dice |
|---|---:|
{table}

B6-B1: {summary['B6_minus_B1_ET']}
B6-B0: {summary['B6_minus_B0_ET']}
Gap to 0.900: {summary['gap_to_0.900']}

## G. Precision / recall

B1 precision: {pr['B1']['ET_precision']}
B1 recall: {pr['B1']['ET_recall']}
B6 precision: {pr['B6']['ET_precision']}
B6 recall: {pr['B6']['ET_recall']}

## H. ET-volume analysis

Small: B0={groups['small']['B0']}, B1={groups['small']['B1']}, B6={groups['small']['B6']}
Medium: B0={groups['medium']['B0']}, B1={groups['medium']['B1']}, B6={groups['medium']['B6']}
Large: B0={groups['large']['B0']}, B1={groups['large']['B1']}, B6={groups['large']['B6']}

## I. Invariance

TC difference: {summary['TC_difference_from_B0']}
WT difference: {summary['WT_difference_from_B0']}
Backbone bit-identical to B0: {'YES' if summary['backbone_bit_identical'] else 'NO'}

## J. Checkpoints

Best: {summary['best_checkpoint']}
SHA256: {summary['best_checkpoint_sha256']}
Last: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## K. Tests

Total: {tests['total']}
Passed: {tests['passed']}
Failed: {tests['failed']}

## L. Scientific conclusion

Did hard-ET focal supervision beat B1? {'YES' if summary['B6_minus_B1_ET'] > 0 else 'NO'}
How large was the gain/loss? {summary['B6_minus_B1_ET']}
Did it improve small ET? {'YES' if groups['small']['B6'] > groups['small']['B1'] else 'NO'}
Did precision improve? {'YES' if pr['B6']['ET_precision'] > pr['B1']['ET_precision'] else 'NO'}
Did recall improve? {'YES' if pr['B6']['ET_recall'] > pr['B1']['ET_recall'] else 'NO'}
Were TC/WT preserved? {'YES' if abs(summary['TC_difference_from_B0']) <= 1e-6 and abs(summary['WT_difference_from_B0']) <= 1e-6 else 'NO'}
Did ET reach 0.900? {'YES' if final['B6']['ET_Dice'] >= 0.9 else 'NO'}
Should B6 replace B1? {'YES' if summary['B6_minus_B1_ET'] > 0 else 'NO under the predefined primary criterion'}

Test Dice computed: NO
Next experiment started: NO
"""


def finalize(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    b1.seed_everything(SEED); _, train_rows = b1.load_split("train"); val_data, _ = b1.load_split("val")
    thresholds = train_tertiles(train_rows); b1.write_json(RESULT_ROOT / "train_et_volume_tertiles.json", thresholds)
    _, transform, _, post = get_transformations((224, 224, 144)); model = b1.build_b1_model("cuda")
    payload = load_checkpoint(CHECKPOINT_ROOT / "best.pth", model); model.eval(); model.record_diagnostics = False
    b1_model = load_b1_reference(); final, rows = detailed_validation(model, b1_model, val_data, transform, post, args.num_workers, args.ministep, thresholds)
    with (RESULT_ROOT / "validation_per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    groups = group_analysis(rows, thresholds); b1.write_json(RESULT_ROOT / "et_volume_analysis.json", groups)
    selected = select_qualitative(rows); qualitative(model, b1_model, val_data, transform, post, selected)
    history = list(csv.DictReader((RESULT_ROOT / "training_history.csv").open())); best_row = next(row for row in history if int(row["epoch"]) == training["best_epoch"])
    max_et = max(history, key=lambda row: float(row["validation_et_dice"])); ranking = int(max_et["epoch"]) == training["best_epoch"] or abs(float(max_et["validation_et_dice"]) - float(best_row["validation_et_dice"])) <= 1e-6
    if not ranking: raise RuntimeError("B6 validation mean and ET ranking differ")
    b6m, b0m = final["B6"], final["B0"]; tc_diff, wt_diff = b6m["TC_Dice"] - b0m["TC_Dice"], b6m["WT_Dice"] - b0m["WT_Dice"]
    if abs(tc_diff) > 1e-6 or abs(wt_diff) > 1e-6: raise RuntimeError("B6 changed TC/WT")
    reference = torch.load(b1.DEFAULT_BASELINE_CHECKPOINT, map_location="cpu", weights_only=True)
    identical = all(torch.equal(value.cpu(), reference[key]) for key, value in model.backbone.state_dict().items())
    if not identical: raise RuntimeError("B6 backbone changed")
    tests = json.loads((RESULT_ROOT / "tests_summary.json").read_text())
    summary = {**training, "status": "completed", "best_checkpoint_epoch": payload["epoch"], "final_validation": final,
               "ET_volume_analysis": groups, "B6_minus_B1_ET": b6m["ET_Dice"] - HISTORICAL["B1"],
               "B6_minus_B0_ET": b6m["ET_Dice"] - HISTORICAL["B0"], "gap_to_0.900": 0.9 - b6m["ET_Dice"],
               "TC_difference_from_B0": tc_diff, "WT_difference_from_B0": wt_diff, "backbone_bit_identical": identical,
               "checkpoint_mean_ET_ranking_equivalent": ranking, "best_epoch_gamma": float(best_row["gamma"]),
               "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]), "best_checkpoint": str(CHECKPOINT_ROOT / "best.pth"),
               "best_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "best.pth"), "last_checkpoint": str(CHECKPOINT_ROOT / "last.pth"),
               "last_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "last.pth"), "tests": tests, "qualitative_cases": len(selected),
               "test_samples_accessed": 0, "test_dice_computed": False, "next_experiment_started": False}
    b1.write_json(RESULT_ROOT / "final_validation.json", final); b1.write_json(RESULT_ROOT / "summary.json", summary)
    (RESULT_ROOT / "final_report.md").write_text(final_report(summary)); print(json.dumps(summary, indent=2), flush=True); return summary


def main() -> None:
    args = parse_args(); configure_paths(args.run_tag)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    if args.stage == "preflight": run_preflight(args); return
    if args.stage == "calibrate": run_calibration(args); return
    if args.stage == "amp-smoke": run_amp_smoke(args); return
    training = train(args); finalize(args, training)


if __name__ == "__main__":
    main()
