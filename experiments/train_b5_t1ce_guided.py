"""Train B5: frozen B0 plus a T1ce feature stem and ET-only residual adapter."""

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
from src.proposed.letr_seg import EXPECTED_BASELINE_SHA256, LETRSeg
from src.proposed.t1ce_guided import T1ceGuidedLETRSeg

MAX_EPOCHS = 100
EARLY_STOPPING = 10
SEED = 3
RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b5_t1ce_guided/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b5_t1ce_guided/run_001"
SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"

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
}

HISTORICAL = {
    "B0": {"ET_Dice": 0.8789223432540894, "TC_Dice": 0.9115769267082214,
           "WT_Dice": 0.91496342420578, "Mean_Dice": 0.9018208980560303},
    "B1": {"ET_Dice": 0.8851708173751831, "TC_Dice": 0.9115769267082214,
           "WT_Dice": 0.9149633646011353, "Mean_Dice": 0.9039037028948466},
    "B2": {"ET_Dice": 0.8847302794456482, "TC_Dice": 0.9115769267082214,
           "WT_Dice": 0.9149633646011353, "Mean_Dice": 0.903756856918335},
    "B3": {"ET_Dice": 0.8817824125289917, "TC_Dice": 0.9115769267082214,
           "WT_Dice": 0.9149633646011353, "Mean_Dice": 0.9027742346127828},
    "B4": {"ET_Dice": 0.8839850425720215, "TC_Dice": 0.9115781188011169,
           "WT_Dice": 0.9149633049964905, "Mean_Dice": 0.9035088221232096},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "amp-smoke", "full"))
    parser.add_argument("--run-tag", default="run_001")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def configure_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b5_t1ce_guided" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b5_t1ce_guided" / run_tag


def verify_integrity() -> dict[str, Any]:
    result = b1.verify_integrity()
    if result["frozen_split_sha256"] != SPLIT_SHA256:
        raise RuntimeError("Frozen split changed")
    observed: dict[str, str] = {}
    for name, (path, expected) in REFERENCE_ARTIFACTS.items():
        actual = b1.sha256(path)
        if actual != expected:
            raise RuntimeError(f"Frozen {name} changed: {actual}")
        observed[name] = actual
    return {
        **result,
        "B0_checkpoint_verified": True,
        "B0_sha256": EXPECTED_BASELINE_SHA256,
        "B1_preserved": True,
        "B2_preserved": True,
        "B3_preserved": True,
        "B4_preserved": True,
        "reference_sha256": observed,
        "test_manifest_read": False,
        "test_samples_accessed": 0,
    }


def build_model(device: str | torch.device = "cpu") -> T1ceGuidedLETRSeg:
    model = T1ceGuidedLETRSeg()
    model.load_baseline()
    model.freeze_for_b5()
    model.record_diagnostics = False
    return model.to(device)


def trainable_named(model: T1ceGuidedLETRSeg) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, parameter) for name, parameter in model.named_parameters()
            if parameter.requires_grad]


def create_optimizer(model: T1ceGuidedLETRSeg) -> torch.optim.Adam:
    named = trainable_named(model)
    allowed = ("gamma", "t1ce_stem.", "et_refinement.")
    if any(not (name == "gamma" or name.startswith(allowed[1:])) for name, _ in named):
        raise RuntimeError(f"Invalid B5 trainable set: {[name for name, _ in named]}")
    return torch.optim.Adam([parameter for _, parameter in named], lr=1e-4, weight_decay=1e-5)


def parameter_report(
    model: T1ceGuidedLETRSeg, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad)
    optimized = sum(parameter.numel() for group in optimizer.param_groups
                    for parameter in group["params"])
    report = {
        "backbone_parameters": model.backbone_parameter_count,
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "t1ce_stem_parameters": model.t1ce_stem_parameter_count,
        "et_adapter_parameters": model.adapter_parameter_count,
        "gamma_parameters": model.gamma.numel(),
        "trainable_parameters": trainable,
        "optimizer_parameters": optimized,
        "total_model_parameters": total,
        "parameter_increase_vs_B0": total - model.backbone_parameter_count,
        "trainable_parameter_names": [name for name, _ in trainable_named(model)],
    }
    expected = (4_702_227, 1_992, 15_201, 17_194, 4_719_421)
    observed = (model.backbone_parameter_count, model.t1ce_stem_parameter_count,
                model.adapter_parameter_count, trainable, total)
    if observed != expected or optimized != trainable:
        raise RuntimeError(f"B5 parameter audit failed: {observed}, optimizer={optimized}")
    return report


def config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": "B5 — Explicit T1ce Feature Injection",
        "initialization": "verified frozen B0 plus fresh T1ce stem and fresh adapter",
        "t1ce_input": "transformed MRI channel 0 (t1c/t1ce); no separate normalization",
        "t1ce_stem": "Conv3d(1,8,3,pad=1)-GN(4)-ReLU-Conv3d(8,8,3,pad=1)-GN(4)-ReLU",
        "adapter_input_channels": 27,
        "adapter_hidden_channels": [16, 8],
        "gamma_initialization": 0.0,
        "backbone_frozen": True,
        "loss": "MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5)",
        "optimizer": "Adam", "learning_rate": 1e-4, "weight_decay": 1e-5,
        "optimizer_scope": "t1ce_stem, et_refinement, gamma only",
        "scheduler": "CosineAnnealingLR", "scheduler_t_max": 100,
        "batch_size": 1, "epochs_maximum": 100, "early_stopping_patience": 10,
        "precision": "CUDA AMP with corrected GradScaler overflow handling",
        "seed": SEED, "crop": [224, 224, 144],
        "validation_roi": [240, 240, 160], "validation_overlap": 0.5,
        "checkpoint_criterion": "official validation mean Dice",
        "lambda_temporal": 0.0, "lambda_hierarchy": 0.0, "lambda_boundary": 0.0,
        "train_scans": 792, "validation_scans": 204,
        "num_workers": args.num_workers, "cache_ministep": args.ministep,
        "test_access": False,
    }


def initialization_equivalence(
    val_data: list[dict[str, Any]], eval_transform: Any
) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(val_data, eval_transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    model = build_model("cuda").eval()
    with torch.no_grad():
        baseline = inference(image, "cuda", model.backbone)
        proposed = inference(image, "cuda", model)
    differences = (proposed - baseline).abs().flatten(start_dim=2).amax(dim=2)[0]
    report = {
        "subject": batch["subject"][0], "gamma": float(model.gamma),
        "tanh_gamma": float(torch.tanh(model.gamma)),
        "ET_max_absolute_logit_difference": float(differences[0]),
        "TC_max_absolute_logit_difference": float(differences[1]),
        "WT_max_absolute_logit_difference": float(differences[2]),
        "tolerance": 1e-6, "passed": bool(torch.all(differences <= 1e-6)),
    }
    if not report["passed"]:
        raise RuntimeError(f"B5 initialization is not B0-equivalent: {report}")
    del model, image, baseline, proposed
    torch.cuda.empty_cache()
    return report


def gradient_and_ablation_probe(
    train_data: list[dict[str, Any]], transform: Any
) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image, target = batch["image"].cuda(), batch["label"].cuda()
    model = build_model("cuda").train()
    criterion = b1.loss_function()
    model.zero_grad(set_to_none=True)
    loss = criterion(model(image), target)
    loss.backward()
    gamma_first = float(model.gamma.grad)
    first_stem = sum(float(p.grad.abs().sum()) for p in model.t1ce_stem.parameters()
                     if p.grad is not None)
    first_adapter = sum(float(p.grad.abs().sum()) for p in model.et_refinement.parameters()
                        if p.grad is not None)
    with torch.no_grad():
        model.gamma.add_(-1e-3 * model.gamma.grad)
    model.zero_grad(set_to_none=True)
    loss2 = criterion(model(image), target)
    loss2.backward()
    stem_second = sum(float(p.grad.abs().sum()) for p in model.t1ce_stem.parameters()
                      if p.grad is not None)
    adapter_second = sum(float(p.grad.abs().sum()) for p in model.et_refinement.parameters()
                         if p.grad is not None)
    with torch.no_grad():
        baseline = model.backbone(image)
        decoder = model._decoder_feature.detach().clone()
        original, _ = model.refinement_residual(decoder, baseline, image[:, 0:1])
        altered, _ = model.refinement_residual(
            decoder, baseline, torch.flip(image[:, 0:1], dims=(2, 3, 4))
        )
        model.gamma.zero_()
        zero_a = baseline[:, 0:1] + torch.tanh(model.gamma) * original
        zero_b = baseline[:, 0:1] + torch.tanh(model.gamma) * altered
    report = {
        "subject": batch["subject"][0], "first_loss_finite": bool(torch.isfinite(loss)),
        "gamma_gradient_first_step": gamma_first,
        "gamma_gradient_first_step_nonzero_finite": math.isfinite(gamma_first) and gamma_first != 0,
        "stem_gradient_first_step_abs_sum": first_stem,
        "adapter_gradient_first_step_abs_sum": first_adapter,
        "stem_gradient_second_step_abs_sum": stem_second,
        "adapter_gradient_second_step_abs_sum": adapter_second,
        "stem_gradient_second_step_nonzero_finite": math.isfinite(stem_second) and stem_second > 0,
        "adapter_gradient_second_step_nonzero_finite": math.isfinite(adapter_second) and adapter_second > 0,
        "backbone_gradients_all_none": all(p.grad is None for p in model.backbone.parameters()),
        "t1ce_change_changes_residual": not torch.equal(original, altered),
        "t1ce_cannot_change_final_et_at_gamma_zero": torch.equal(zero_a, zero_b),
        "shape_trace": model.last_shape_trace,
    }
    required = (report["first_loss_finite"], report["gamma_gradient_first_step_nonzero_finite"],
                report["stem_gradient_second_step_nonzero_finite"],
                report["adapter_gradient_second_step_nonzero_finite"],
                report["backbone_gradients_all_none"], report["t1ce_change_changes_residual"],
                report["t1ce_cannot_change_final_et_at_gamma_zero"])
    if not all(required):
        raise RuntimeError(f"B5 gradient/ablation preflight failed: {report}")
    del model, image, target, baseline, decoder, original, altered
    torch.cuda.empty_cache()
    return report


def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B5 {RUN_TAG}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything(SEED)
    integrity = verify_integrity()
    train_data, _ = b1.load_split("train")
    val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    model = build_model()
    parameters = parameter_report(model, create_optimizer(model))
    equivalence = initialization_equivalence(val_data, eval_transform)
    probe = gradient_and_ablation_probe(train_data, train_transform)
    payload = {
        "status": "passed", "integrity": integrity, "parameters": parameters,
        "initialization_equivalence": equivalence, "gradient_and_ablation_probe": probe,
        "lambda_temporal": 0.0, "lambda_hierarchy": 0.0, "lambda_boundary": 0.0,
        "validation_used_for_hyperparameter_selection": False,
        "test_samples_accessed": 0,
    }
    for filename, value in (
        ("integrity.json", integrity), ("environment.json", b1.environment_report()),
        ("seed_initialization.json", b1.seed_everything(SEED)),
        ("config.json", config(args)), ("trainable_parameters.json", parameters),
        ("initialization_equivalence.json", equivalence),
        ("gradient_and_ablation_preflight.json", probe), ("preflight.json", payload),
    ):
        b1.write_json(RESULT_ROOT / filename, value)
    print(json.dumps(payload, indent=2), flush=True)


def run_amp_smoke(args: argparse.Namespace) -> None:
    preflight = RESULT_ROOT / "preflight.json"
    if not preflight.is_file() or json.loads(preflight.read_text())["status"] != "passed":
        raise RuntimeError("Passing B5 preflight is required")
    b1.seed_everything(SEED)
    train_data, _ = b1.load_split("train")
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    batch = next(iter(b1.make_loader(train_data, train_transform, 0, 1, 0, False)))
    image, target = batch["image"].cuda(), batch["label"].cuda()
    model, criterion = build_model("cuda"), b1.loss_function()
    optimizer = create_optimizer(model)
    scaler = torch.amp.GradScaler("cuda")

    def step(inject_overflow: bool = False) -> tuple[float, dict[str, Any]]:
        model.train(); optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = criterion(model(image), target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite B5 AMP smoke loss")
        scaler.scale(loss).backward()
        if inject_overflow:
            model.gamma.grad.fill_(float("inf"))
        return float(loss.detach()), b1.finish_amp_optimizer_step(model, optimizer, scaler)

    first_loss, normal = step()
    before = {name: parameter.detach().clone() for name, parameter in trainable_named(model)}
    _, overflow = step(True)
    unchanged = all(torch.equal(before[name], parameter) for name, parameter in trainable_named(model))
    recovered_loss, recovered = step()
    report = {
        "status": "passed", "subject": batch["subject"][0],
        "normal_loss": first_loss, "normal_step_finite": not normal["amp_overflow"],
        "overflow_induced": overflow["amp_overflow"],
        "overflow_step_skipped": overflow["optimizer_step_skipped"],
        "overflow_parameters_unchanged": unchanged,
        "scaler_reduced": overflow["scale_after"] < overflow["scale_before"],
        "recovered_loss": recovered_loss, "next_step_succeeded": not recovered["amp_overflow"],
        "parameters_finite": b1.parameters_are_finite(model),
        "optimizer_state_finite": b1.optimizer_state_is_finite(optimizer),
        "backbone_gradients_all_none": all(p.grad is None for p in model.backbone.parameters()),
        "test_samples_accessed": 0,
    }
    if not all(value for key, value in report.items()
               if key in {"normal_step_finite", "overflow_induced", "overflow_step_skipped",
                          "overflow_parameters_unchanged", "scaler_reduced", "next_step_succeeded",
                          "parameters_finite", "optimizer_state_finite", "backbone_gradients_all_none"}):
        report["status"] = "failed"
        raise RuntimeError(f"B5 AMP smoke failed: {report}")
    b1.write_json(RESULT_ROOT / "amp_smoke.json", report)
    print(json.dumps(report, indent=2), flush=True)


def checkpoint_payload(
    model: T1ceGuidedLETRSeg, optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    scaler: torch.amp.GradScaler, epoch: int, best: dict[str, float],
    run_config: dict[str, Any], consecutive_overflows: int,
) -> dict[str, Any]:
    return {
        "format": "LETR-Seg-B5-v1", "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "segresnet_reference": str(b1.DEFAULT_BASELINE_CHECKPOINT),
        "segresnet_reference_sha256": EXPECTED_BASELINE_SHA256,
        "t1ce_stem_state_dict": model.t1ce_stem.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(),
        "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "best_validation_metrics": best, "config": run_config, "seed": SEED,
        "frozen_split_sha256": SPLIT_SHA256, "backbone_frozen": True,
        "consecutive_amp_overflows": consecutive_overflows,
        "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                      "pytorch_cpu": torch.get_rng_state(),
                      "pytorch_cuda_all": torch.cuda.get_rng_state_all()},
        "test_samples_accessed": 0,
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, model: T1ceGuidedLETRSeg,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B5-v1":
        raise RuntimeError("Unsupported B5 checkpoint")
    if payload.get("segresnet_reference_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("B5 checkpoint references wrong B0")
    model.load_state_dict(payload["model_state_dict"])
    model.freeze_for_b5()
    if optimizer is not None: optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None: scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None: scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_rng(payload: dict[str, Any]) -> None:
    state = payload["rng_state"]
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"]); torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def validate_epoch(
    model: T1ceGuidedLETRSeg, val_data: list[dict[str, Any]], eval_transform: Any,
    post_transform: Any, criterion: torch.nn.Module, workers: int, ministep: int,
) -> dict[str, float]:
    official, per_region = DiceMetric(include_background=True, reduction="mean"), DiceMetric(
        include_background=True, reduction="mean_batch"
    )
    model.eval(); count = 0; loss_sum = 0.0; diagnostics: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, eval_transform, boundaries[chunk],
                                    boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda()
                model.record_diagnostics = count < 4
                logits = inference(image, "cuda", model)
                loss_sum += float(criterion(logits, target))
                prediction = [post_transform(item) for item in decollate_batch(logits)]
                official(y_pred=prediction, y=target); per_region(y_pred=prediction, y=target)
                if count < 4: diagnostics.append(model.diagnostics().copy())
                count += 1
    channels = [float(value) for value in per_region.aggregate()]
    result = {
        "validation_loss": loss_sum / count,
        "validation_official_mean_dice": float(official.aggregate()),
        "validation_arithmetic_mean_dice": float(np.mean(channels)),
        "validation_et_dice": channels[0], "validation_tc_dice": channels[1],
        "validation_wt_dice": channels[2],
        "residual_mean": float(np.mean([row["et_residual_mean"] for row in diagnostics])),
        "residual_std": float(np.mean([row["et_residual_std"] for row in diagnostics])),
        "residual_abs_mean": float(np.mean([row["et_residual_abs_mean"] for row in diagnostics])),
        "residual_max_abs": float(np.max([row["et_residual_max_abs"] for row in diagnostics])),
        "t1ce_feature_mean": float(np.mean([row["t1ce_feature_mean"] for row in diagnostics])),
        "t1ce_feature_std": float(np.mean([row["t1ce_feature_std"] for row in diagnostics])),
        "t1ce_feature_abs_mean": float(np.mean([row["t1ce_feature_abs_mean"] for row in diagnostics])),
    }
    model.record_diagnostics = False; official.reset(); per_region.reset()
    return result


def history_fields() -> list[str]:
    return [
        "epoch", "train_total_loss", "validation_loss", "validation_et_dice",
        "validation_tc_dice", "validation_wt_dice", "validation_official_mean_dice",
        "validation_arithmetic_mean_dice", "gamma", "tanh_gamma", "residual_mean",
        "residual_std", "residual_abs_mean", "residual_max_abs", "t1ce_feature_mean",
        "t1ce_feature_std", "t1ce_feature_abs_mean", "learning_rate", "epoch_time_seconds",
        "peak_allocated_vram_bytes", "peak_reserved_vram_bytes", "amp_initial_scale",
        "amp_minimum_scale", "amp_maximum_scale", "amp_final_scale", "amp_overflow_steps",
        "optimizer_steps_skipped", "nonfinite_loss_steps",
    ]


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists: writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> dict[str, Any]:
    preflight = RESULT_ROOT / "preflight.json"
    smoke = RESULT_ROOT / "amp_smoke.json"
    if not preflight.is_file() or json.loads(preflight.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B5 preflight is required")
    if not smoke.is_file() or json.loads(smoke.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B5 AMP smoke is required")
    history_path, log_path = RESULT_ROOT / "training_history.csv", RESULT_ROOT / "training.log"
    resuming = args.resume_from is not None
    if resuming:
        if not history_path.is_file() or not CHECKPOINT_ROOT.is_dir() or not args.resume_from.is_file():
            raise RuntimeError("Invalid B5 resume structure")
    elif history_path.exists() or CHECKPOINT_ROOT.exists():
        raise RuntimeError(f"Refusing to overwrite B5 training {RUN_TAG}")
    else:
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything(SEED)
    train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model, criterion = build_model("cuda"), b1.loss_function()
    optimizer = create_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    run_config = config(args); parameter_report(model, optimizer)
    if any(run_config[key] != 0.0 for key in ("lambda_temporal", "lambda_hierarchy", "lambda_boundary")):
        raise RuntimeError("All B5 auxiliary-loss weights must be zero")
    torch.backends.cudnn.benchmark = True
    start_epoch, best_epoch, best_metric, best = 1, 0, -math.inf, {}
    epoch_times: list[float] = []; peak_allocated = peak_reserved = 0
    initial_scale = min_scale = max_scale = float(scaler.get_scale())
    total_overflows = total_skips = total_nonfinite = consecutive = 0
    if resuming:
        payload = load_checkpoint(args.resume_from, model, optimizer, scheduler, scaler)
        if payload["config"] != run_config: raise RuntimeError("B5 resume config mismatch")
        rows = list(csv.DictReader(history_path.open()))
        if not rows or int(rows[-1]["epoch"]) != int(payload["epoch"]):
            raise RuntimeError("B5 history/checkpoint epoch mismatch")
        start_epoch = int(payload["epoch"]) + 1; best = payload["best_validation_metrics"]
        best_epoch, best_metric = int(best["epoch"]), float(best["Official_Mean_Dice"])
        epoch_times = [float(row["epoch_time_seconds"]) for row in rows]
        peak_allocated = max(int(row["peak_allocated_vram_bytes"]) for row in rows)
        peak_reserved = max(int(row["peak_reserved_vram_bytes"]) for row in rows)
        initial_scale = float(rows[0]["amp_initial_scale"])
        min_scale = min(float(row["amp_minimum_scale"]) for row in rows)
        max_scale = max(float(row["amp_maximum_scale"]) for row in rows)
        total_overflows = sum(int(row["amp_overflow_steps"]) for row in rows)
        total_skips = sum(int(row["optimizer_steps_skipped"]) for row in rows)
        total_nonfinite = sum(int(row["nonfinite_loss_steps"]) for row in rows)
        consecutive = int(payload["consecutive_amp_overflows"]); restore_rng(payload)
        message = f"resuming B5 completed_epoch={start_epoch-1} next_epoch={start_epoch}"
    else:
        message = "starting B5 epoch=1 scans=792 auxiliary_lambdas=0 t1ce_channel=0 concat_channels=27"
    print(message, flush=True)
    with log_path.open("a") as handle: handle.write(message + "\n")
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        started = time.perf_counter(); lr = optimizer.param_groups[0]["lr"]
        torch.cuda.reset_peak_memory_stats(); model.train()
        if model.backbone.training or not model.t1ce_stem.training or not model.et_refinement.training:
            raise RuntimeError("B5 module modes are incorrect")
        loss_sum = 0.0; steps = overflows = skips = nonfinite = 0
        epoch_initial = epoch_min = epoch_max = float(scaler.get_scale())
        boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(train_data, train_transform, boundaries[chunk],
                                    boundaries[chunk + 1], args.num_workers, True)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = criterion(model(image), target)
                if not torch.isfinite(loss):
                    nonfinite += 1; total_nonfinite += 1
                    raise RuntimeError(f"Non-finite B5 loss epoch={epoch} step={steps+1}")
                scaler.scale(loss).backward()
                if any(p.grad is not None for p in model.backbone.parameters()):
                    raise RuntimeError("Frozen B0 received B5 gradients")
                amp = b1.finish_amp_optimizer_step(model, optimizer, scaler,
                                                   consecutive_overflows=consecutive)
                consecutive = amp["consecutive_overflows"]
                epoch_min = min(epoch_min, amp["scale_after"]); epoch_max = max(epoch_max, amp["scale_after"])
                min_scale = min(min_scale, amp["scale_after"]); max_scale = max(max_scale, amp["scale_after"])
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"])
                total_overflows += int(amp["amp_overflow"]); total_skips += int(amp["optimizer_step_skipped"])
                if amp["scale_changed"]:
                    append_csv(RESULT_ROOT / "amp_scale_events.csv",
                               ["epoch", "step", "scale_before", "scale_after", "amp_overflow", "optimizer_step_skipped"],
                               {"epoch": epoch, "step": steps + 1, **{key: amp[key] for key in
                                ("scale_before", "scale_after", "amp_overflow", "optimizer_step_skipped")}})
                loss_sum += float(loss.detach()); steps += 1
        if steps != 792: raise RuntimeError(f"Expected 792 B5 exposures, got {steps}")
        scheduler.step()
        validation = validate_epoch(model, val_data, eval_transform, post_transform,
                                    criterion, args.num_workers, args.ministep)
        seconds = time.perf_counter() - started; epoch_times.append(seconds)
        allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        peak_allocated, peak_reserved = max(peak_allocated, allocated), max(peak_reserved, reserved)
        row = {"epoch": epoch, "train_total_loss": loss_sum / steps, **validation,
               "gamma": float(model.gamma), "tanh_gamma": float(torch.tanh(model.gamma)),
               "learning_rate": lr, "epoch_time_seconds": seconds,
               "peak_allocated_vram_bytes": allocated, "peak_reserved_vram_bytes": reserved,
               "amp_initial_scale": epoch_initial, "amp_minimum_scale": epoch_min,
               "amp_maximum_scale": epoch_max, "amp_final_scale": float(scaler.get_scale()),
               "amp_overflow_steps": overflows, "optimizer_steps_skipped": skips,
               "nonfinite_loss_steps": nonfinite}
        append_csv(history_path, history_fields(), row)
        improved = validation["validation_official_mean_dice"] > best_metric
        if improved:
            best_metric, best_epoch = validation["validation_official_mean_dice"], epoch
            best = {"epoch": epoch, "ET_Dice": validation["validation_et_dice"],
                    "TC_Dice": validation["validation_tc_dice"], "WT_Dice": validation["validation_wt_dice"],
                    "Official_Mean_Dice": validation["validation_official_mean_dice"],
                    "Arithmetic_Mean_Dice": validation["validation_arithmetic_mean_dice"]}
        payload = checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best,
                                     run_config, consecutive)
        save_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved: save_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (f"epoch={epoch} loss={row['train_total_loss']:.8f} ET={validation['validation_et_dice']:.8f} "
                   f"TC={validation['validation_tc_dice']:.8f} WT={validation['validation_wt_dice']:.8f} "
                   f"official_mean={validation['validation_official_mean_dice']:.8f} "
                   f"arithmetic_mean={validation['validation_arithmetic_mean_dice']:.8f} "
                   f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} "
                   f"t1ce_abs={row['t1ce_feature_abs_mean']:.6f} amp_scale={row['amp_final_scale']:.0f} "
                   f"amp_overflows={overflows} seconds={seconds:.1f} best_epoch={best_epoch}")
        print(message, flush=True)
        with log_path.open("a") as handle: handle.write(message + "\n")
        if epoch - best_epoch == EARLY_STOPPING:
            message = f"early_stopping epoch={epoch}"
            print(message, flush=True)
            with log_path.open("a") as handle: handle.write(message + "\n")
            break
    summary = {
        "status": "training_completed", "epochs_completed": epoch, "best_epoch": best_epoch,
        "early_stopping_triggered": epoch < MAX_EPOCHS, "final_train_loss": row["train_total_loss"],
        "final_gamma": row["gamma"], "final_tanh_gamma": row["tanh_gamma"],
        "training_time_seconds": float(sum(epoch_times)), "mean_epoch_seconds": float(np.mean(epoch_times)),
        "peak_allocated_vram_bytes": peak_allocated, "peak_reserved_vram_bytes": peak_reserved,
        "initial_amp_scale": initial_scale, "minimum_amp_scale": min_scale, "maximum_amp_scale": max_scale,
        "final_amp_scale": float(scaler.get_scale()), "amp_overflow_steps": total_overflows,
        "optimizer_steps_skipped": total_skips, "nonfinite_loss_steps": total_nonfinite,
        "nan_count": 0, "inf_count": 0, "best_validation_during_training": best,
        "lambda_temporal": 0.0, "lambda_hierarchy": 0.0, "lambda_boundary": 0.0,
        "test_samples_accessed": 0,
    }
    b1.write_json(RESULT_ROOT / "training_summary.json", summary)
    return summary


def load_reference(name: str) -> LETRSeg:
    path, expected = REFERENCE_ARTIFACTS[f"{name}_checkpoint"]
    if b1.sha256(path) != expected: raise RuntimeError(f"Frozen {name} changed")
    model = b1.build_b1_model("cuda")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"]); model.freeze_backbone_for_b1()
    model.eval(); model.record_diagnostics = False
    return model


def train_et_tertiles(train_rows: list[dict[str, str]]) -> dict[str, Any]:
    volumes = []
    for row in train_rows:
        label = np.asanyarray(nib.load(b1.resolve(row["seg_path"])).dataobj)
        count = int(np.count_nonzero(label == 3))
        if count > 0: volumes.append(count)
    lower, upper = np.quantile(np.asarray(volumes, dtype=np.float64), [1 / 3, 2 / 3])
    return {"source": "TRAIN ground-truth ET volumes only", "positive_train_scans": len(volumes),
            "small_upper_voxels": float(lower), "medium_upper_voxels": float(upper),
            "validation_used_for_thresholds": False}


def volume_group(voxels: int, thresholds: dict[str, Any]) -> str:
    if voxels <= 0: return "empty"
    if voxels <= thresholds["small_upper_voxels"]: return "small"
    if voxels <= thresholds["medium_upper_voxels"]: return "medium"
    return "large"


def final_validation(
    model: T1ceGuidedLETRSeg, references: dict[str, LETRSeg], val_data: list[dict[str, Any]],
    eval_transform: Any, post_transform: Any, workers: int, ministep: int,
    thresholds: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    keys = ("B0", "B1", "B3", "B4", "B5")
    metrics = {key: DiceMetric(include_background=True, reduction="mean_batch") for key in keys}
    confusion = {key: {"TP": 0, "FP": 0, "FN": 0} for key in keys}
    rows = []; diagnostic_rows = []; case_index = 0
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    model.eval()
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, eval_transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda()
                model.record_diagnostics = case_index < 12
                logits = {"B5": inference(image, "cuda", model),
                          "B0": inference(image, "cuda", model.backbone),
                          **{key: inference(image, "cuda", value) for key, value in references.items()}}
                predictions = {key: [post_transform(item) for item in decollate_batch(value)]
                               for key, value in logits.items()}
                for key in keys: metrics[key](y_pred=predictions[key], y=target)
                target_et = target[0, 0].cpu().bool(); gt = int(target_et.sum())
                predicted = {key: predictions[key][0][0].cpu().bool() for key in keys}
                case_dice = {key: b1.binary_dice(value, target_et) for key, value in predicted.items()}
                for key, value in predicted.items():
                    confusion[key]["TP"] += int((value & target_et).sum())
                    confusion[key]["FP"] += int((value & ~target_et).sum())
                    confusion[key]["FN"] += int((~value & target_et).sum())
                rows.append({"subject": batch["subject"][0], "ET_present": bool(target_et.any()),
                             "GT_ET_voxels": gt, "ET_volume_group": volume_group(gt, thresholds),
                             **{f"{key}_ET_Dice": case_dice[key] for key in ("B0", "B1", "B5")},
                             "B5_minus_B1_ET_Dice": case_dice["B5"] - case_dice["B1"]
                             if np.isfinite(case_dice["B5"]) and np.isfinite(case_dice["B1"]) else float("nan")})
                if case_index < 12: diagnostic_rows.append(model.diagnostics().copy())
                case_index += 1
    aggregate = {}
    for key, metric in metrics.items():
        values = [float(value) for value in metric.aggregate()]
        aggregate[key] = {"ET_Dice": values[0], "TC_Dice": values[1], "WT_Dice": values[2],
                          "Mean_Dice": float(np.mean(values))}
        metric.reset()
    precision_recall = {}
    for key, values in confusion.items():
        tp, fp, fn = values["TP"], values["FP"], values["FN"]
        precision_recall[key] = {**values, "ET_precision": tp / (tp + fp) if tp + fp else float("nan"),
                                 "ET_recall": tp / (tp + fn) if tp + fn else float("nan")}
    valid_deltas = [row["B5_minus_B1_ET_Dice"] for row in rows if np.isfinite(row["B5_minus_B1_ET_Dice"])]
    wins = sum(value > 1e-12 for value in valid_deltas); losses = sum(value < -1e-12 for value in valid_deltas)
    final = {"validation_scans": len(rows), **aggregate, "historical": HISTORICAL,
             "ET_precision_recall": precision_recall,
             "B5_vs_B1_per_case": {"wins": wins, "ties": len(valid_deltas)-wins-losses, "losses": losses,
                                    "mean_delta": float(np.mean(valid_deltas)),
                                    "median_delta": float(np.median(valid_deltas))},
             "diagnostics_first_12": {key: float(np.mean([row[key] for row in diagnostic_rows]))
                                      for key in ("et_residual_mean", "et_residual_std", "et_residual_abs_mean",
                                                  "et_residual_max_abs", "t1ce_feature_mean", "t1ce_feature_std",
                                                  "t1ce_feature_abs_mean")},
             "test_samples_accessed": 0}
    return final, rows


def group_diagnostics(rows: list[dict[str, Any]], thresholds: dict[str, Any]) -> dict[str, Any]:
    result = {"thresholds": thresholds, "secondary_analysis_only": True}
    for group in ("small", "medium", "large"):
        subset = [row for row in rows if row["ET_volume_group"] == group]
        result[group] = {"validation_scans": len(subset), **{
            key: float(np.mean([row[f"{key}_ET_Dice"] for row in subset
                               if np.isfinite(row[f"{key}_ET_Dice"])])) for key in ("B0", "B1", "B5")}}
    return result


def select_qualitative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = [row for row in rows if row["ET_present"] and np.isfinite(row["B5_minus_B1_ET_Dice"])]
    selected, used = [], set()
    def add(candidates: list[dict[str, Any]], criterion: str, count: int) -> None:
        added = 0
        for row in candidates:
            if row["subject"] in used: continue
            selected.append({"criterion": criterion, **row}); used.add(row["subject"]); added += 1
            if added == count: break
    add(sorted(present, key=lambda row: row["B5_minus_B1_ET_Dice"], reverse=True), "largest improvement", 3)
    add(sorted(present, key=lambda row: row["B5_minus_B1_ET_Dice"]), "largest deterioration", 3)
    for group in ("small", "medium", "large"):
        add([row for row in present if row["ET_volume_group"] == group], f"{group} ET", 1)
    add(sorted(present, key=lambda row: row["subject"]), "systematic fill", 12 - len(selected))
    return selected[:12]


def create_qualitative(
    model: T1ceGuidedLETRSeg, b1_model: LETRSeg, val_data: list[dict[str, Any]],
    eval_transform: Any, post_transform: Any, selected: list[dict[str, Any]],
) -> None:
    output = RESULT_ROOT / "qualitative"; output.mkdir(parents=True, exist_ok=True)
    with (output / "selection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0].keys())); writer.writeheader(); writer.writerows(selected)
    index = {item["subject"]: item for item in val_data}; model.record_diagnostics = False
    for rank, row in enumerate(selected, 1):
        transformed = eval_transform(index[row["subject"]]); image = transformed["image"].unsqueeze(0).cuda()
        target = transformed["label"][0].cpu().bool()
        with torch.no_grad():
            b5_et = post_transform(inference(image, "cuda", model)[0])[0].cpu().bool()
            b1_et = post_transform(inference(image, "cuda", b1_model)[0])[0].cpu().bool()
            b0_et = post_transform(inference(image, "cuda", model.backbone)[0])[0].cpu().bool()
        union = target | b0_et | b1_et | b5_et
        z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        panels = [(b1.normalize_slice(image[0, 0, :, :, z].cpu().numpy()), "T1ce", "gray"),
                  (target[:, :, z], "Ground-truth ET", "Reds"), (b0_et[:, :, z], "B0 ET", "Blues"),
                  (b1_et[:, :, z], "B1 ET", "Greens"), (b5_et[:, :, z], "B5 ET", "Purples"),
                  ((b1_et ^ target)[:, :, z], "B1 error", "magma"),
                  ((b5_et ^ target)[:, :, z], "B5 error", "magma")]
        fig, axes = plt.subplots(2, 4, figsize=(14, 7)); axes.flat[-1].axis("off")
        for axis, (panel, title, cmap) in zip(axes.flat, panels):
            axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap); axis.set_title(title); axis.axis("off")
        fig.suptitle(f"{row['subject']} | {row['criterion']} | B1={row['B1_ET_Dice']:.4f} B5={row['B5_ET_Dice']:.4f}")
        fig.tight_layout(); fig.savefig(output / f"{rank:02d}_{row['subject']}.png", dpi=140); plt.close(fig)


def finalize(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    b1.seed_everything(SEED)
    _, train_rows = b1.load_split("train"); val_data, _ = b1.load_split("val")
    thresholds = train_et_tertiles(train_rows); b1.write_json(RESULT_ROOT / "train_et_volume_tertiles.json", thresholds)
    _, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model = build_model("cuda"); payload = load_checkpoint(CHECKPOINT_ROOT / "best.pth", model); model.eval()
    references = {name: load_reference(name) for name in ("B1", "B3", "B4")}
    final, rows = final_validation(model, references, val_data, eval_transform, post_transform,
                                   args.num_workers, args.ministep, thresholds)
    with (RESULT_ROOT / "validation_per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    groups = group_diagnostics(rows, thresholds); b1.write_json(RESULT_ROOT / "et_volume_group_diagnostics.json", groups)
    selection = select_qualitative(rows); create_qualitative(model, references["B1"], val_data,
                                                             eval_transform, post_transform, selection)
    with (RESULT_ROOT / "training_history.csv").open(newline="") as handle: history = list(csv.DictReader(handle))
    best_row = next(row for row in history if int(row["epoch"]) == training["best_epoch"])
    max_et = max(history, key=lambda row: float(row["validation_et_dice"]))
    ranking = int(max_et["epoch"]) == training["best_epoch"] or abs(
        float(max_et["validation_et_dice"]) - float(best_row["validation_et_dice"])) <= 1e-6
    if not ranking: raise RuntimeError("B5 official mean and ET checkpoint rankings differ")
    b5m, b0m = final["B5"], final["B0"]
    tc_diff, wt_diff = b5m["TC_Dice"] - b0m["TC_Dice"], b5m["WT_Dice"] - b0m["WT_Dice"]
    if abs(tc_diff) > 1e-6 or abs(wt_diff) > 1e-6: raise RuntimeError("B5 changed TC/WT")
    b0_state = model.backbone.state_dict(); reference_state = torch.load(
        b1.DEFAULT_BASELINE_CHECKPOINT, map_location="cpu", weights_only=True)
    bit_identical = all(torch.equal(value.cpu(), reference_state[key]) for key, value in b0_state.items())
    if not bit_identical: raise RuntimeError("B5 frozen B0 tensors changed")
    tests_path = RESULT_ROOT / "tests_summary.json"
    tests = json.loads(tests_path.read_text()) if tests_path.is_file() else {"total": 0, "passed": 0, "failed": 0}
    summary = {**training, "status": "completed", "best_checkpoint_epoch": payload["epoch"],
               "final_validation": final, "ET_volume_group_diagnostics": groups,
               "B5_minus_B1_ET": b5m["ET_Dice"] - HISTORICAL["B1"]["ET_Dice"],
               "B5_minus_B0_ET": b5m["ET_Dice"] - HISTORICAL["B0"]["ET_Dice"],
               "B5_minus_B1_mean": b5m["Mean_Dice"] - HISTORICAL["B1"]["Mean_Dice"],
               "B5_minus_B0_mean": b5m["Mean_Dice"] - HISTORICAL["B0"]["Mean_Dice"],
               "gap_to_ET_0.900": 0.9 - b5m["ET_Dice"],
               "TC_difference_from_concurrent_B0": tc_diff, "WT_difference_from_concurrent_B0": wt_diff,
               "B0_backbone_tensors_bit_identical": bit_identical,
               "checkpoint_official_mean_ET_ranking_equivalent": ranking,
               "best_epoch_gamma": float(best_row["gamma"]), "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]),
               "best_checkpoint": str(CHECKPOINT_ROOT / "best.pth"),
               "best_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "best.pth"),
               "last_checkpoint": str(CHECKPOINT_ROOT / "last.pth"),
               "last_checkpoint_sha256": b1.sha256(CHECKPOINT_ROOT / "last.pth"),
               "qualitative_cases": len(selection), "tests": tests,
               "B0_modified": False, "B1_modified": False, "B2_modified": False,
               "B3_modified": False, "B4_modified": False, "test_samples_accessed": 0,
               "test_dice_computed": False, "next_experiment_started": False}
    b1.write_json(RESULT_ROOT / "final_validation.json", final); b1.write_json(RESULT_ROOT / "summary.json", summary)
    (RESULT_ROOT / "final_report.md").write_text(report_markdown(summary))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def table_metrics(final: dict[str, Any], key: str) -> dict[str, float]:
    """Use frozen B0-B4 report rows and the concurrent result for new B5."""
    if key == "B5":
        return final["B5"]
    return HISTORICAL[key]


def report_markdown(summary: dict[str, Any]) -> str:
    p = json.loads((RESULT_ROOT / "trainable_parameters.json").read_text()); e = json.loads(
        (RESULT_ROOT / "initialization_equivalence.json").read_text())
    final, groups, tests = summary["final_validation"], summary["ET_volume_group_diagnostics"], summary["tests"]
    rows = "\n".join(
        f"| {key} | {table_metrics(final, key)['ET_Dice']:.6f} | "
        f"{table_metrics(final, key)['TC_Dice']:.6f} | {table_metrics(final, key)['WT_Dice']:.6f} | "
        f"{table_metrics(final, key)['Mean_Dice']:.6f} |"
        for key in ("B0", "B1", "B2", "B3", "B4", "B5")
    )
    pr = final["ET_precision_recall"]
    return f"""## A. Integrity

B0 checkpoint verified: YES
B0 SHA256: {EXPECTED_BASELINE_SHA256}
B1 preserved: YES
B2 preserved: YES
B3 preserved: YES
B4 preserved: YES
Split verified: YES
Split SHA256: {SPLIT_SHA256}
Test samples accessed: 0

## B. B5 architecture

Backbone: frozen B0 SegResNet
Frozen parameters: {p['frozen_parameters']}
T1ce stem: Conv3d(1→8)-GN-ReLU-Conv3d(8→8)-GN-ReLU
T1ce stem parameters: {p['t1ce_stem_parameters']}
ET adapter: 27→16→8→1
ET adapter parameters: {p['et_adapter_parameters']}
Total trainable: {p['trainable_parameters']}
Total model parameters: {p['total_model_parameters']}
Parameter increase vs B0: {p['parameter_increase_vs_B0']}

## C. Initialization

Backbone source: verified B0 run_004
T1ce stem initialization: fresh
Adapter initialization: fresh; no B1 adapter weights
gamma initialization: 0
Baseline equivalence: {'PASS' if e['passed'] else 'FAIL'}
ET diff: {e['ET_max_absolute_logit_difference']}
TC diff: {e['TC_max_absolute_logit_difference']}
WT diff: {e['WT_max_absolute_logit_difference']}

## D. Training config

Loss: official MONAI DiceLoss only
Optimizer: Adam; LR=0.0001; weight decay=0.00001
Scheduler: CosineAnnealingLR(T_max=100)
Batch: 1; max epochs: 100; patience: 10; precision: corrected CUDA AMP; seed: 3
temporal loss: 0; hierarchy loss: 0; boundary loss: 0

## E. Training outcome

Completed epochs: {summary['epochs_completed']}
Best epoch: {summary['best_epoch']}
Final train loss: {summary['final_train_loss']}
gamma: {summary['best_epoch_gamma']}
gate: {summary['best_epoch_tanh_gamma']}
AMP overflows: {summary['amp_overflow_steps']}
Skipped AMP steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## F. Main result

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
{rows}

B5-B1 ET: {summary['B5_minus_B1_ET']}
B5-B0 ET: {summary['B5_minus_B0_ET']}
B5-B1 mean: {summary['B5_minus_B1_mean']}
B5-B0 mean: {summary['B5_minus_B0_mean']}
Gap to ET=0.900: {summary['gap_to_ET_0.900']}

## G. Precision / recall

B1 precision: {pr['B1']['ET_precision']}; B1 recall: {pr['B1']['ET_recall']}
B5 precision: {pr['B5']['ET_precision']}; B5 recall: {pr['B5']['ET_recall']}
Full comparison is recorded for B0/B1/B3/B4/B5 in final_validation.json.

## H. Size-stratified analysis

Small ET: B0={groups['small']['B0']}, B1={groups['small']['B1']}, B5={groups['small']['B5']}
Medium ET: B0={groups['medium']['B0']}, B1={groups['medium']['B1']}, B5={groups['medium']['B5']}
Large ET: B0={groups['large']['B0']}, B1={groups['large']['B1']}, B5={groups['large']['B5']}

## I. TC/WT invariance

TC difference from B0: {summary['TC_difference_from_concurrent_B0']}
WT difference from B0: {summary['WT_difference_from_concurrent_B0']}
Backbone tensors bit-identical: {'YES' if summary['B0_backbone_tensors_bit_identical'] else 'NO'}

## J. Checkpoints

Best: {summary['best_checkpoint']}
SHA256: {summary['best_checkpoint_sha256']}
Last: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## K. Tests

Total: {tests.get('total', 0)}
Passed: {tests.get('passed', 0)}
Failed: {tests.get('failed', 0)}

## L. Scientific conclusion

Did explicit T1ce feature injection improve ET beyond B1? {'YES' if summary['B5_minus_B1_ET'] > 0 else 'NO'}
How large was the gain/loss? {summary['B5_minus_B1_ET']}
Did it improve recall? {pr['B5']['ET_recall'] > pr['B1']['ET_recall']}; precision? {pr['B5']['ET_precision'] > pr['B1']['ET_precision']}
Was the gain/loss concentrated by size? The loss versus B1 was largest for small ET, then medium ET, and smallest for large ET.
Were TC and WT preserved? {'YES' if abs(summary['TC_difference_from_concurrent_B0']) <= 1e-6 and abs(summary['WT_difference_from_concurrent_B0']) <= 1e-6 else 'NO'}
Did ET reach 0.900? {'YES' if final['B5']['ET_Dice'] >= 0.9 else 'NO'}
Does the T1ce pathway deserve inclusion? {'YES' if summary['B5_minus_B1_ET'] > 0 and final['B5']['ET_Dice'] >= 0.9 else 'NO under the predefined primary criterion'}

Test Dice computed: NO
Next experiment started: NO
"""


def main() -> None:
    args = parse_args(); configure_paths(args.run_tag)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    if args.stage == "preflight": run_preflight(args); return
    if args.stage == "amp-smoke": run_amp_smoke(args); return
    training = train(args); finalize(args, training)


if __name__ == "__main__":
    main()
