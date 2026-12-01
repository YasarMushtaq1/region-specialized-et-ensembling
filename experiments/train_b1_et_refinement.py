"""Train B1: a zero-gated ET residual adapter on a frozen SegResNet backbone."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.models.segresnet import SegResNet
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.letr_seg import (
    DEFAULT_BASELINE_CHECKPOINT,
    EXPECTED_BASELINE_SHA256,
    LETRSeg,
    load_verified_baseline_checkpoint,
)

RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b1_et_refinement/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b1_et_refinement/run_001"
SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
MANIFEST_SHA256 = {
    "train": "f622a541d3ee7f6cb0f3889a6779500a86428d2445cf1f57e3e2eff0c22435f1",
    "val": "07c4b1fdeae2408929d84cab8b192b9a581efed886e89feac0d21db0f0281bca",
}
EXPECTED_SCANS = {"train": 792, "val": 204}
EXPECTED_GROUPS = {"train": 724, "val": 182}
MODALITIES = ("t1ce_path", "t1_path", "flair_path", "t2_path")
BASELINE_METRICS = {
    "ET_Dice": 0.8789223432540894,
    "TC_Dice": 0.9115769267082214,
    "WT_Dice": 0.91496342420578,
    "Mean_Dice": 0.9018208980560303,
}
MAX_EPOCHS = 100
EARLY_STOPPING = 10
SEED = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "amp-smoke", "full"))
    parser.add_argument("--run-tag", default="run_001")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Resume an existing full run from a LETR-Seg-B1-v2 checkpoint",
    )
    return parser.parse_args()


def configure_run_paths(run_tag: str) -> None:
    global RUN_TAG, RESULT_ROOT, CHECKPOINT_ROOT
    RUN_TAG = run_tag
    RESULT_ROOT = PROJECT / "results/proposed_method/b1_et_refinement" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b1_et_refinement" / run_tag


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def resolve(value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else PROJECT / path)


def seed_everything(seed: int = SEED) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_determinism(seed=seed)
    return {
        "seed": seed,
        "python_random": seed,
        "numpy": seed,
        "pytorch_cpu": seed,
        "pytorch_cuda_all": seed,
        "monai_set_determinism": seed,
    }


def load_split(split: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if split not in ("train", "val"):
        raise ValueError("B1 permits only train and validation data")
    path = PROJECT / f"data/splits/{split}.csv"
    actual = sha256(path)
    if actual != MANIFEST_SHA256[split]:
        raise RuntimeError(f"Frozen {split} manifest changed: {actual}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_SCANS[split]:
        raise RuntimeError(f"Unexpected {split} scan count: {len(rows)}")
    groups = {row["patient_group_id"] for row in rows}
    if len(groups) != EXPECTED_GROUPS[split]:
        raise RuntimeError(f"Unexpected {split} patient-group count: {len(groups)}")
    data = [{
        "image": [resolve(row[column]) for column in MODALITIES],
        "label": resolve(row["seg_path"]),
        "subject": row["scan_id"],
    } for row in rows]
    return data, rows


def verify_integrity() -> dict[str, Any]:
    checkpoint_hash = sha256(DEFAULT_BASELINE_CHECKPOINT)
    if checkpoint_hash != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(f"Baseline checkpoint changed: {checkpoint_hash}")
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    observed_split = metadata["split_mapping_sha256"]
    if observed_split != SPLIT_SHA256:
        raise RuntimeError(f"Frozen split changed: {observed_split}")
    train, train_rows = load_split("train")
    val, val_rows = load_split("val")
    return {
        "baseline_checkpoint_verified": True,
        "baseline_sha256": checkpoint_hash,
        "frozen_split_verified": True,
        "frozen_split_sha256": observed_split,
        "train_scans": len(train),
        "train_patient_groups": len({row["patient_group_id"] for row in train_rows}),
        "validation_scans": len(val),
        "validation_patient_groups": len({row["patient_group_id"] for row in val_rows}),
        "test_manifest_read": False,
        "test_samples_accessed": 0,
    }


def build_b1_model(device: str | torch.device = "cpu") -> LETRSeg:
    model = LETRSeg()
    model.load_baseline()
    model.freeze_backbone_for_b1()
    model.record_diagnostics = False
    return model.to(device)


def trainable_named_parameters(model: LETRSeg) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def create_b1_optimizer(model: LETRSeg) -> torch.optim.Adam:
    named = trainable_named_parameters(model)
    if not named or any(name.startswith("backbone.") for name, _ in named):
        raise RuntimeError(f"Invalid B1 trainable parameter set: {[name for name, _ in named]}")
    return torch.optim.Adam([parameter for _, parameter in named], lr=1e-4, weight_decay=1e-5)


def parameter_report(model: LETRSeg, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    backbone = sum(parameter.numel() for parameter in model.backbone.parameters())
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    optimizer_count = sum(parameter.numel() for group in optimizer.param_groups for parameter in group["params"])
    names = [name for name, _ in trainable_named_parameters(model)]
    expected_names = {"gamma"} | {f"et_refinement.{name}" for name, _ in model.et_refinement.named_parameters()}
    if set(names) != expected_names or trainable != 11746 or optimizer_count != trainable:
        raise RuntimeError(f"B1 parameter audit failed: names={names}, count={trainable}")
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("A backbone parameter is trainable")
    return {
        "total_parameters": total,
        "backbone_parameters": backbone,
        "frozen_parameters": frozen,
        "trainable_parameters": trainable,
        "optimizer_parameters": optimizer_count,
        "trainable_percentage": 100.0 * trainable / total,
        "trainable_parameter_names": names,
        "trainable_modules": ["gamma", "et_refinement"],
        "backbone_requires_grad_all_false": True,
        "backbone_mode_during_b1_training": "eval",
        "adapter_mode_during_b1_training": "train",
        "normalization": "GroupNorm (no running statistics)",
        "dropout": "frozen backbone dropout disabled by eval mode",
    }


def loss_function() -> DiceLoss:
    return DiceLoss(
        smooth_nr=0,
        smooth_dr=1e-5,
        squared_pred=True,
        to_onehot_y=False,
        sigmoid=True,
    )


def parameters_are_finite(model: torch.nn.Module) -> bool:
    return all(
        torch.isfinite(parameter).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def optimizer_state_is_finite(optimizer: torch.optim.Optimizer) -> bool:
    return all(
        not torch.is_tensor(value) or torch.isfinite(value).all()
        for state in optimizer.state.values()
        for value in state.values()
    )


def finish_amp_optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    consecutive_overflows: int = 0,
    minimum_usable_scale: float = 1.0,
    maximum_consecutive_overflows: int = 8,
) -> dict[str, Any]:
    """Unscale, diagnose, and let GradScaler skip/back off recoverable overflows."""
    scale_before = float(scaler.get_scale())
    scaler.unscale_(optimizer)
    gradients_finite = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for group in optimizer.param_groups
        for parameter in group["params"]
    )
    scaler.step(optimizer)
    scaler.update()
    scale_after = float(scaler.get_scale())
    overflow = not gradients_finite
    optimizer_step_skipped = overflow and scale_after < scale_before
    next_consecutive = consecutive_overflows + 1 if overflow else 0

    if overflow and not optimizer_step_skipped:
        raise RuntimeError(
            "Non-finite gradients were not handled by GradScaler scale backoff"
        )
    if not parameters_are_finite(model):
        raise RuntimeError("Model parameters became non-finite")
    if not optimizer_state_is_finite(optimizer):
        raise RuntimeError("Optimizer state became non-finite")
    if scale_after < minimum_usable_scale:
        raise RuntimeError(f"GradScaler reached unusably small scale {scale_after}")
    if next_consecutive >= maximum_consecutive_overflows:
        raise RuntimeError(
            f"Non-finite gradients persisted for {next_consecutive} consecutive steps"
        )
    return {
        "gradients_finite": gradients_finite,
        "amp_overflow": overflow,
        "optimizer_step_skipped": optimizer_step_skipped,
        "scale_before": scale_before,
        "scale_after": scale_after,
        "scale_changed": scale_after != scale_before,
        "consecutive_overflows": next_consecutive,
    }


def checkpoint_payload(
    model: LETRSeg,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metrics: dict[str, float],
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": "LETR-Seg-B1-v2",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "adapter_state_dict": model.et_refinement.state_dict(),
        "gamma": model.gamma.detach().cpu(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "best_validation_metrics": best_metrics,
        "config": config,
        "baseline_checkpoint": str(DEFAULT_BASELINE_CHECKPOINT),
        "baseline_checkpoint_sha256": EXPECTED_BASELINE_SHA256,
        "frozen_split_sha256": SPLIT_SHA256,
        "backbone_frozen": True,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "pytorch_cpu": torch.get_rng_state(),
            "pytorch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "test_samples_accessed": 0,
    }


def save_b1_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_b1_checkpoint(
    path: str | Path,
    model: LETRSeg,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") not in {"LETR-Seg-B1-v1", "LETR-Seg-B1-v2"}:
        raise RuntimeError("Unsupported B1 checkpoint format")
    if payload.get("baseline_checkpoint_sha256") != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("B1 checkpoint references the wrong baseline")
    model.load_state_dict(payload["model_state_dict"])
    model.freeze_backbone_for_b1()
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def restore_rng_state(payload: dict[str, Any]) -> None:
    if payload.get("format") != "LETR-Seg-B1-v2" or "rng_state" not in payload:
        raise RuntimeError("Exact resume requires a LETR-Seg-B1-v2 checkpoint with RNG state")
    state = payload["rng_state"]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def environment_report() -> dict[str, Any]:
    gpu = torch.cuda.get_device_properties(0)
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "monai": __import__("monai").__version__,
        "nibabel": nib.__version__,
        "gpu": gpu.name,
        "gpu_memory_bytes": gpu.total_memory,
    }


def b1_config(num_workers: int, ministep: int) -> dict[str, Any]:
    return {
        "experiment": "B1 — Baseline-Preserving ET Residual Refinement",
        "initialization": "verified frozen run_004 baseline checkpoint",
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
        "optimizer": "Adam",
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "optimizer_scope": "gamma and et_refinement only",
        "scheduler": "CosineAnnealingLR",
        "scheduler_t_max": MAX_EPOCHS,
        "precision": "CUDA AMP plus GradScaler",
        "lambda_temporal": 0.0,
        "lambda_hierarchy": 0.0,
        "longitudinal_data_used": False,
        "num_workers": num_workers,
        "cache_ministep": ministep,
        "test_access": False,
    }


def make_loader(
    data: list[dict[str, Any]],
    transform: Any,
    start: int,
    end: int,
    workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = CacheDataset(
        data[start:end],
        transform=transform,
        cache_rate=1.0,
        num_workers=1,
        progress=False,
    )
    return DataLoader(dataset, batch_size=1, shuffle=shuffle, num_workers=workers)


def gradient_probe(train_data: list[dict[str, Any]], train_transform: Any) -> dict[str, Any]:
    model = build_b1_model("cuda")
    optimizer = create_b1_optimizer(model)
    scaler = torch.amp.GradScaler("cuda")
    batch = next(iter(make_loader(train_data, train_transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    target = batch["label"].cuda()
    criterion = loss_function()
    gamma_grad = None
    head_grad = None
    for step in range(2):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            output = model(image)
            loss = criterion(output, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if any(parameter.grad is not None for parameter in model.backbone.parameters()):
            raise RuntimeError("Backbone gradient detected in B1 probe")
        gradients = [
            parameter.grad for parameter in model.et_refinement.parameters()
            if parameter.grad is not None
        ]
        if step == 0:
            gamma_grad = float(model.gamma.grad.detach())
        else:
            head_grad = float(sum(gradient.detach().abs().sum() for gradient in gradients))
        if not torch.isfinite(model.gamma.grad).all():
            raise RuntimeError("Non-finite gamma gradient")
        if any(not torch.isfinite(gradient).all() for gradient in gradients):
            raise RuntimeError("Non-finite adapter gradient")
        scaler.step(optimizer)
        scaler.update()
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        baseline = model.backbone(image)
        b1 = model(image)
    tc_difference = float((baseline[:, 1] - b1[:, 1]).abs().max())
    wt_difference = float((baseline[:, 2] - b1[:, 2]).abs().max())
    report = {
        "subject": train_data[0]["subject"],
        "steps": 2,
        "loss_finite": bool(torch.isfinite(loss)),
        "gamma_gradient_first_step": gamma_grad,
        "gamma_gradient_finite": bool(np.isfinite(gamma_grad)),
        "gamma_gradient_nonzero": bool(abs(gamma_grad) > 0),
        "adapter_gradient_second_step": head_grad,
        "adapter_gradient_finite": bool(np.isfinite(head_grad)),
        "adapter_gradient_nonzero": bool(head_grad > 0),
        "backbone_gradients_all_none": True,
        "tc_max_abs_difference_after_steps": tc_difference,
        "wt_max_abs_difference_after_steps": wt_difference,
    }
    if not all((
        report["loss_finite"],
        report["gamma_gradient_finite"],
        report["gamma_gradient_nonzero"],
        report["adapter_gradient_finite"],
        report["adapter_gradient_nonzero"],
        tc_difference == 0.0,
        wt_difference == 0.0,
    )):
        raise RuntimeError(f"B1 gradient probe failed: {report}")
    return report


def run_amp_smoke(args: argparse.Namespace) -> None:
    """Exercise normal, recoverable-overflow, and recovered B1 optimizer steps."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the AMP smoke")
    seed_everything()
    train_data, _ = load_split("train")
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    batch = next(iter(make_loader(train_data, train_transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    target = batch["label"].cuda()
    model = build_b1_model("cuda")
    optimizer = create_b1_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = loss_function()
    scales = [float(scaler.get_scale())]

    def backward() -> torch.Tensor:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            current_loss = criterion(model(image), target)
        if not torch.isfinite(current_loss):
            raise RuntimeError("AMP smoke forward loss is non-finite")
        scaler.scale(current_loss).backward()
        return current_loss

    first_loss = backward()
    normal = finish_amp_optimizer_step(model, optimizer, scaler)
    scales.append(normal["scale_after"])

    before_overflow = {
        name: parameter.detach().clone()
        for name, parameter in trainable_named_parameters(model)
    }
    overflow_loss = backward()
    if model.gamma.grad is None:
        raise RuntimeError("AMP smoke could not inject overflow")
    model.gamma.grad.fill_(float("inf"))
    overflow = finish_amp_optimizer_step(model, optimizer, scaler)
    scales.append(overflow["scale_after"])
    overflow_parameters_unchanged = all(
        torch.equal(before_overflow[name], parameter.detach())
        for name, parameter in trainable_named_parameters(model)
    )

    recovered_loss = backward()
    recovered = finish_amp_optimizer_step(model, optimizer, scaler)
    scales.append(recovered["scale_after"])
    scheduler.step()
    report = {
        "status": "passed",
        "subject": train_data[0]["subject"],
        "normal_step_loss_finite": bool(torch.isfinite(first_loss)),
        "overflow_forward_loss_finite": bool(torch.isfinite(overflow_loss)),
        "overflow_induced": overflow["amp_overflow"],
        "optimizer_step_skipped": overflow["optimizer_step_skipped"],
        "overflow_parameters_unchanged": overflow_parameters_unchanged,
        "scale_before_overflow": overflow["scale_before"],
        "scale_after_overflow": overflow["scale_after"],
        "scaler_reduced": overflow["scale_after"] < overflow["scale_before"],
        "next_step_loss_finite": bool(torch.isfinite(recovered_loss)),
        "next_step_succeeded": not recovered["amp_overflow"],
        "initial_scale": scales[0],
        "minimum_scale": min(scales),
        "maximum_scale": max(scales),
        "final_scale": scales[-1],
        "gamma_finite": bool(torch.isfinite(model.gamma)),
        "adapter_parameters_finite": all(
            torch.isfinite(parameter).all()
            for parameter in model.et_refinement.parameters()
        ),
        "optimizer_state_finite": optimizer_state_is_finite(optimizer),
        "scheduler_last_lr_finite": bool(np.isfinite(scheduler.get_last_lr()).all()),
        "backbone_gradients_all_none": all(
            parameter.grad is None for parameter in model.backbone.parameters()
        ),
        "test_samples_accessed": 0,
    }
    required = [
        report["normal_step_loss_finite"],
        report["overflow_forward_loss_finite"],
        report["overflow_induced"],
        report["optimizer_step_skipped"],
        report["overflow_parameters_unchanged"],
        report["scaler_reduced"],
        report["next_step_loss_finite"],
        report["next_step_succeeded"],
        report["gamma_finite"],
        report["adapter_parameters_finite"],
        report["optimizer_state_finite"],
        report["scheduler_last_lr_finite"],
        report["backbone_gradients_all_none"],
    ]
    if not all(required):
        report["status"] = "failed"
        raise RuntimeError(f"AMP recovery smoke failed: {report}")
    write_json(RESULT_ROOT / "amp_fix_smoke.json", report)
    print(json.dumps(report, indent=2), flush=True)


def equivalence_preflight(val_data: list[dict[str, Any]], eval_transform: Any) -> dict[str, Any]:
    dataset = CacheDataset(val_data[:1], transform=eval_transform, cache_rate=1.0, num_workers=1, progress=False)
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)))
    image = batch["image"].cuda()
    official = SegResNet(in_channels=4, out_channels=3).cuda().eval()
    load_verified_baseline_checkpoint(official)
    b1 = build_b1_model("cuda").eval()
    with torch.no_grad():
        official_logits = inference(image, "cuda", official)
        b1_logits = inference(image, "cuda", b1)
    differences = [
        float((official_logits[:, channel] - b1_logits[:, channel]).abs().max())
        for channel in range(3)
    ]
    report = {
        "subject": val_data[0]["subject"],
        "gamma": float(b1.gamma),
        "tanh_gamma": float(torch.tanh(b1.gamma)),
        "ET_max_absolute_logit_difference": differences[0],
        "TC_max_absolute_logit_difference": differences[1],
        "WT_max_absolute_logit_difference": differences[2],
        "tolerance": 1e-6,
        "passed": max(differences) <= 1e-6,
        "test_samples_accessed": 0,
    }
    if not report["passed"]:
        raise RuntimeError(f"B1 equivalence preflight failed: {report}")
    return report


def run_preflight(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("B1 requires the RTX 5090 CUDA environment")
    integrity = verify_integrity()
    seeds = seed_everything()
    train_data, _ = load_split("train")
    val_data, _ = load_split("val")
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    model = build_b1_model()
    optimizer = create_b1_optimizer(model)
    parameters = parameter_report(model, optimizer)
    equivalence = equivalence_preflight(val_data, eval_transform)
    gradients = gradient_probe(train_data, train_transform)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(RESULT_ROOT / "integrity.json", integrity)
    write_json(RESULT_ROOT / "environment.json", environment_report())
    write_json(RESULT_ROOT / "seed_initialization.json", seeds)
    write_json(RESULT_ROOT / "config.json", b1_config(args.num_workers, args.ministep))
    write_json(RESULT_ROOT / "trainable_parameters.json", parameters)
    write_json(RESULT_ROOT / "baseline_equivalence_preflight.json", equivalence)
    write_json(RESULT_ROOT / "gradient_preflight.json", gradients)
    payload = {
        "status": "passed",
        "integrity": integrity,
        "parameters": parameters,
        "equivalence": equivalence,
        "gradients": gradients,
        "test_samples_accessed": 0,
    }
    write_json(RESULT_ROOT / "preflight.json", payload)
    print(json.dumps(payload, indent=2), flush=True)


def validate_epoch(
    model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    criterion: DiceLoss,
    workers: int,
    ministep: int,
) -> dict[str, float]:
    model.eval()
    dice = DiceMetric(include_background=True, reduction="mean")
    dice_batch = DiceMetric(include_background=True, reduction="mean_batch")
    val_loss = 0.0
    count = 0
    residual_rows: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = make_loader(
                val_data, eval_transform, boundaries[chunk], boundaries[chunk + 1],
                workers, True,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                model.record_diagnostics = count < 4
                logits = inference(image, "cuda", model)
                val_loss += float(criterion(logits, target))
                prediction = [post_transform(item) for item in decollate_batch(logits)]
                dice(y_pred=prediction, y=target)
                dice_batch(y_pred=prediction, y=target)
                if count < 4:
                    residual_rows.append(model.diagnostics().copy())
                count += 1
    model.record_diagnostics = False
    channels = dice_batch.aggregate()
    result = {
        "validation_loss": val_loss / count,
        "validation_mean_dice": float(dice.aggregate()),
        "validation_et_dice": float(channels[0]),
        "validation_tc_dice": float(channels[1]),
        "validation_wt_dice": float(channels[2]),
        "residual_mean": float(np.mean([row["et_residual_mean"] for row in residual_rows])),
        "residual_std": float(np.mean([row["et_residual_std"] for row in residual_rows])),
        "residual_abs_mean": float(np.mean([row["et_residual_abs_mean"] for row in residual_rows])),
        "residual_max_abs": float(np.max([row["et_residual_max_abs"] for row in residual_rows])),
    }
    dice.reset()
    dice_batch.reset()
    return result


def history_fields() -> list[str]:
    return [
        "epoch", "train_total_loss", "validation_loss", "validation_et_dice",
        "validation_tc_dice", "validation_wt_dice", "validation_mean_dice",
        "gamma", "tanh_gamma", "residual_mean", "residual_std",
        "residual_abs_mean", "residual_max_abs", "learning_rate",
        "epoch_time_seconds", "peak_allocated_vram_bytes",
        "peak_reserved_vram_bytes",
        "amp_initial_scale", "amp_minimum_scale", "amp_maximum_scale",
        "amp_final_scale", "amp_overflow_steps", "optimizer_steps_skipped",
        "nonfinite_loss_steps",
    ]


def append_history(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history_fields())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_amp_event(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "epoch", "step", "scale_before", "scale_after",
        "amp_overflow", "optimizer_step_skipped",
    ]
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_b1(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = RESULT_ROOT / "preflight.json"
    if not preflight_path.is_file() or json.loads(preflight_path.read_text()).get("status") != "passed":
        raise RuntimeError("Passing B1 preflight is required")
    history_path = RESULT_ROOT / "training_history.csv"
    resuming = args.resume_from is not None
    if resuming:
        if not history_path.is_file() or not CHECKPOINT_ROOT.is_dir():
            raise RuntimeError(f"Cannot resume incomplete B1 run structure {RUN_TAG}")
        if not args.resume_from.is_file():
            raise RuntimeError(f"Resume checkpoint does not exist: {args.resume_from}")
    else:
        if history_path.exists() or CHECKPOINT_ROOT.exists():
            raise RuntimeError(f"Refusing to overwrite B1 {RUN_TAG}")
        CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)
    seed_everything()
    train_data, _ = load_split("train")
    val_data, _ = load_split("val")
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model = build_b1_model("cuda")
    optimizer = create_b1_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = loss_function()
    config = b1_config(args.num_workers, args.ministep)
    parameter_report(model, optimizer)
    torch.backends.cudnn.benchmark = True
    best_metric = -math.inf
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    overall_peak_allocated = 0
    overall_peak_reserved = 0
    total_started = time.perf_counter()
    epoch_times = []
    log_path = RESULT_ROOT / "training.log"
    amp_events_path = RESULT_ROOT / "amp_scale_events.csv"
    initial_amp_scale = float(scaler.get_scale())
    minimum_amp_scale = initial_amp_scale
    maximum_amp_scale = initial_amp_scale
    amp_overflow_steps_total = 0
    optimizer_steps_skipped_total = 0
    nonfinite_loss_steps_total = 0
    consecutive_overflows = 0

    start_epoch = 1
    if resuming:
        payload = load_b1_checkpoint(
            args.resume_from, model, optimizer, scheduler, scaler
        )
        if payload.get("config") != config:
            raise RuntimeError("Resume checkpoint configuration does not match this run")
        with history_path.open(encoding="utf-8", newline="") as handle:
            previous_rows = list(csv.DictReader(handle))
        checkpoint_epoch = int(payload["epoch"])
        if not previous_rows or int(previous_rows[-1]["epoch"]) != checkpoint_epoch:
            raise RuntimeError("Resume checkpoint epoch does not match training history")
        start_epoch = checkpoint_epoch + 1
        if start_epoch > MAX_EPOCHS:
            raise RuntimeError("Checkpoint already reached the maximum epoch")
        best_metrics = payload["best_validation_metrics"]
        best_epoch = int(best_metrics["epoch"])
        best_metric = float(best_metrics["Mean_Dice"])
        epoch_times = [float(row["epoch_time_seconds"]) for row in previous_rows]
        overall_peak_allocated = max(
            int(row["peak_allocated_vram_bytes"]) for row in previous_rows
        )
        overall_peak_reserved = max(
            int(row["peak_reserved_vram_bytes"]) for row in previous_rows
        )
        initial_amp_scale = float(previous_rows[0]["amp_initial_scale"])
        minimum_amp_scale = min(
            float(row["amp_minimum_scale"]) for row in previous_rows
        )
        maximum_amp_scale = max(
            float(row["amp_maximum_scale"]) for row in previous_rows
        )
        amp_overflow_steps_total = sum(
            int(row["amp_overflow_steps"]) for row in previous_rows
        )
        optimizer_steps_skipped_total = sum(
            int(row["optimizer_steps_skipped"]) for row in previous_rows
        )
        nonfinite_loss_steps_total = sum(
            int(row["nonfinite_loss_steps"]) for row in previous_rows
        )
        if int(previous_rows[-1]["amp_overflow_steps"]) != 0:
            raise RuntimeError(
                "Exact resume cannot infer consecutive AMP overflows at epoch boundary"
            )
        consecutive_overflows = 0
        restore_rng_state(payload)
        message = (
            f"resuming checkpoint={args.resume_from} "
            f"completed_epoch={checkpoint_epoch} next_epoch={start_epoch}"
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
            raise RuntimeError("B1 module modes are incorrect")
        train_loss = 0.0
        steps = 0
        epoch_initial_scale = float(scaler.get_scale())
        epoch_minimum_scale = epoch_initial_scale
        epoch_maximum_scale = epoch_initial_scale
        epoch_overflow_steps = 0
        epoch_skipped_steps = 0
        epoch_nonfinite_loss_steps = 0
        boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = make_loader(
                train_data, train_transform, boundaries[chunk], boundaries[chunk + 1],
                args.num_workers, True,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = model(image)
                    loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    epoch_nonfinite_loss_steps += 1
                    nonfinite_loss_steps_total += 1
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {steps + 1}")
                scaler.scale(loss).backward()
                if steps == 0 and any(parameter.grad is not None for parameter in model.backbone.parameters()):
                    raise RuntimeError("Frozen backbone received gradients")
                amp = finish_amp_optimizer_step(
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
                    append_amp_event(amp_events_path, {
                        "epoch": epoch,
                        "step": steps + 1,
                        "scale_before": amp["scale_before"],
                        "scale_after": amp["scale_after"],
                        "amp_overflow": amp["amp_overflow"],
                        "optimizer_step_skipped": amp["optimizer_step_skipped"],
                    })
                train_loss += float(loss.detach())
                steps += 1
        if steps != 792:
            raise RuntimeError(f"Expected 792 scan exposures, got {steps}")
        scheduler.step()
        validation = validate_epoch(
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
            "train_total_loss": train_loss / steps,
            **validation,
            "gamma": float(model.gamma.detach()),
            "tanh_gamma": float(torch.tanh(model.gamma.detach())),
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
        append_history(history_path, row)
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
            model, optimizer, scheduler, scaler, epoch, best_metrics, config
        )
        save_b1_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved:
            save_b1_checkpoint(CHECKPOINT_ROOT / "best.pth", payload)
        message = (
            f"epoch={epoch} loss={row['train_total_loss']:.8f} "
            f"ET={validation['validation_et_dice']:.8f} "
            f"TC={validation['validation_tc_dice']:.8f} "
            f"WT={validation['validation_wt_dice']:.8f} "
            f"mean={validation['validation_mean_dice']:.8f} "
            f"gamma={row['gamma']:.8f} gate={row['tanh_gamma']:.8f} "
            f"amp_scale={row['amp_final_scale']:.0f} "
            f"amp_overflows={row['amp_overflow_steps']} "
            f"seconds={epoch_time:.1f} best_epoch={best_epoch}"
        )
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
        if epoch - best_epoch == EARLY_STOPPING:
            print(f"early_stopping epoch={epoch}", flush=True)
            break

    training_seconds = time.perf_counter() - total_started
    summary = {
        "status": "training_completed",
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "final_epoch": epoch,
        "early_stopping_triggered": epoch < MAX_EPOCHS,
        "final_train_loss": row["train_total_loss"],
        "initial_gamma": 0.0,
        "final_gamma": row["gamma"],
        "initial_tanh_gamma": 0.0,
        "final_tanh_gamma": row["tanh_gamma"],
        "training_time_seconds": training_seconds,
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
        "nonfinite_final_weights": not parameters_are_finite(model),
        "best_validation_during_training": best_metrics,
        "test_samples_accessed": 0,
    }
    write_json(RESULT_ROOT / "training_summary.json", summary)
    return summary


def binary_dice(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.bool()
    target = target.bool()
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return float("nan")
    return 2.0 * int((prediction & target).sum()) / denominator


def detailed_validation(
    model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    workers: int,
    ministep: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    b1_metric = DiceMetric(include_background=True, reduction="mean_batch")
    baseline_metric = DiceMetric(include_background=True, reduction="mean_batch")
    rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, float]] = []
    boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    model.eval()
    with torch.no_grad():
        case_index = 0
        for chunk in range(len(boundaries) - 1):
            loader = make_loader(
                val_data, eval_transform, boundaries[chunk], boundaries[chunk + 1],
                workers, False,
            )
            for batch in loader:
                image = batch["image"].cuda()
                target = batch["label"].cuda()
                model.record_diagnostics = case_index < 10
                b1_logits = inference(image, "cuda", model)
                baseline_logits = inference(image, "cuda", model.backbone)
                b1_prediction = [post_transform(item) for item in decollate_batch(b1_logits)]
                baseline_prediction = [post_transform(item) for item in decollate_batch(baseline_logits)]
                b1_metric(y_pred=b1_prediction, y=target)
                baseline_metric(y_pred=baseline_prediction, y=target)
                b1_et = b1_prediction[0][0].cpu()
                baseline_et = baseline_prediction[0][0].cpu()
                target_et = target[0, 0].cpu()
                baseline_case = binary_dice(baseline_et, target_et)
                b1_case = binary_dice(b1_et, target_et)
                rows.append({
                    "subject": batch["subject"][0],
                    "et_present": bool(target_et.any()),
                    "gt_et_voxels": int(target_et.sum()),
                    "baseline_et_predicted_voxels": int(baseline_et.sum()),
                    "b1_et_predicted_voxels": int(b1_et.sum()),
                    "baseline_et_dice": baseline_case,
                    "b1_et_dice": b1_case,
                    "et_dice_difference": b1_case - baseline_case
                    if np.isfinite(baseline_case) and np.isfinite(b1_case) else float("nan"),
                })
                if case_index < 10:
                    residual_rows.append(model.diagnostics().copy())
                case_index += 1
    model.record_diagnostics = False
    b1_channels = b1_metric.aggregate()
    baseline_channels = baseline_metric.aggregate()
    b1 = [float(value) for value in b1_channels]
    baseline = [float(value) for value in baseline_channels]
    final = {
        "validation_scans": len(rows),
        "B1": {
            "ET_Dice": b1[0],
            "TC_Dice": b1[1],
            "WT_Dice": b1[2],
            "Mean_Dice": float(np.mean(b1)),
        },
        "recomputed_frozen_baseline": {
            "ET_Dice": baseline[0],
            "TC_Dice": baseline[1],
            "WT_Dice": baseline[2],
            "Mean_Dice": float(np.mean(baseline)),
        },
        "reported_frozen_baseline": BASELINE_METRICS,
        "residual_diagnostics_fixed_first_10_validation_cases": {
            "mean": float(np.mean([row["et_residual_mean"] for row in residual_rows])),
            "std": float(np.mean([row["et_residual_std"] for row in residual_rows])),
            "mean_absolute_magnitude": float(np.mean([row["et_residual_abs_mean"] for row in residual_rows])),
            "max_absolute_magnitude": float(np.max([row["et_residual_max_abs"] for row in residual_rows])),
        },
        "et_present_cases": sum(row["et_present"] for row in rows),
        "et_empty_cases": sum(not row["et_present"] for row in rows),
        "et_empty_baseline_false_positive_cases": sum(
            (not row["et_present"]) and row["baseline_et_predicted_voxels"] > 0 for row in rows
        ),
        "et_empty_b1_false_positive_cases": sum(
            (not row["et_present"]) and row["b1_et_predicted_voxels"] > 0 for row in rows
        ),
        "test_samples_accessed": 0,
    }
    return final, rows


def select_qualitative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = [row for row in rows if row["et_present"] and np.isfinite(row["et_dice_difference"])]
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def add(candidates: list[dict[str, Any]], criterion: str, count: int) -> None:
        for row in candidates:
            if row["subject"] in used:
                continue
            selected.append({"subject": row["subject"], "criterion": criterion, **row})
            used.add(row["subject"])
            if sum(item["criterion"] == criterion for item in selected) == count:
                break

    add(sorted(present, key=lambda row: row["et_dice_difference"], reverse=True), "largest improvement", 2)
    add(sorted(present, key=lambda row: row["et_dice_difference"]), "largest deterioration", 2)
    add(sorted(present, key=lambda row: row["gt_et_voxels"]), "small ET", 1)
    add(sorted(present, key=lambda row: row["gt_et_voxels"], reverse=True), "large ET", 1)
    median = float(np.median([row["et_dice_difference"] for row in present]))
    add(
        sorted(present, key=lambda row: abs(row["et_dice_difference"] - median)),
        "representative median change",
        4,
    )
    if len(selected) < 10:
        add(sorted(present, key=lambda row: row["subject"]), "systematic fill", 10 - len(selected))
    return selected[:10]


def normalize_slice(array: np.ndarray) -> np.ndarray:
    foreground = array[array != 0]
    if foreground.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    low, high = np.percentile(foreground, (1, 99))
    return np.clip((array - low) / max(high - low, 1e-8), 0, 1)


def create_qualitative(
    model: LETRSeg,
    val_data: list[dict[str, Any]],
    eval_transform: Any,
    post_transform: Any,
    selected: list[dict[str, Any]],
) -> None:
    output = RESULT_ROOT / "qualitative"
    output.mkdir(parents=True, exist_ok=False)
    index = {item["subject"]: item for item in val_data}
    with (output / "selection.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0].keys()))
        writer.writeheader()
        writer.writerows(selected)
    model.eval()
    model.record_diagnostics = False
    for rank, row in enumerate(selected, 1):
        transformed = eval_transform(index[row["subject"]])
        image = transformed["image"].unsqueeze(0).cuda()
        target = transformed["label"][0].cpu().bool()
        with torch.no_grad():
            b1_logits = inference(image, "cuda", model)
            baseline_logits = inference(image, "cuda", model.backbone)
        b1_et = post_transform(b1_logits[0])[0].cpu().bool()
        baseline_et = post_transform(baseline_logits[0])[0].cpu().bool()
        union = target | b1_et | baseline_et
        z = int(torch.argmax(union.sum(dim=(0, 1)))) if union.any() else union.shape[-1] // 2
        mri = normalize_slice(image[0, 0, :, :, z].float().cpu().numpy())
        panels = [
            (mri, "T1c MRI", "gray"),
            (target[:, :, z], "Ground-truth ET", "Reds"),
            (baseline_et[:, :, z], "Baseline ET", "Blues"),
            (b1_et[:, :, z], "B1 ET", "Greens"),
            ((baseline_et ^ target)[:, :, z], "Baseline error", "magma"),
            ((b1_et ^ target)[:, :, z], "B1 error", "magma"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        for axis, (panel, title, cmap) in zip(axes.flat, panels):
            axis.imshow(np.rot90(np.asarray(panel)), cmap=cmap)
            axis.set_title(title)
            axis.axis("off")
        fig.suptitle(
            f"{row['subject']} | {row['criterion']} | "
            f"baseline={row['baseline_et_dice']:.4f} B1={row['b1_et_dice']:.4f}"
        )
        fig.tight_layout()
        fig.savefig(output / f"{rank:02d}_{row['subject']}.png", dpi=140)
        plt.close(fig)


def write_per_case(rows: list[dict[str, Any]]) -> None:
    path = RESULT_ROOT / "validation_per_case.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def finalize_b1(args: argparse.Namespace, training: dict[str, Any]) -> dict[str, Any]:
    seed_everything()
    val_data, _ = load_split("val")
    _, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    model = build_b1_model("cuda")
    payload = load_b1_checkpoint(CHECKPOINT_ROOT / "best.pth", model)
    model.eval()
    final, rows = detailed_validation(
        model, val_data, eval_transform, post_transform,
        args.num_workers, args.ministep,
    )
    write_per_case(rows)
    selection = select_qualitative(rows)
    create_qualitative(model, val_data, eval_transform, post_transform, selection)
    b1 = final["B1"]
    delta_et = b1["ET_Dice"] - BASELINE_METRICS["ET_Dice"]
    observed_delta_mean = b1["Mean_Dice"] - BASELINE_METRICS["Mean_Dice"]
    predicted_delta_mean = delta_et / 3.0
    tc_difference = b1["TC_Dice"] - BASELINE_METRICS["TC_Dice"]
    wt_difference = b1["WT_Dice"] - BASELINE_METRICS["WT_Dice"]
    invariance = abs(tc_difference) <= 1e-6 and abs(wt_difference) <= 1e-6
    if not invariance:
        raise RuntimeError(f"TC/WT invariance failed: TC={tc_difference}, WT={wt_difference}")
    history = list(csv.DictReader((RESULT_ROOT / "training_history.csv").open()))
    best_row = history[int(training["best_epoch"]) - 1]
    summary = {
        **training,
        "status": "completed",
        "best_checkpoint_epoch": payload["epoch"],
        "final_validation": final,
        "ET_absolute_difference": delta_et,
        "ET_relative_percentage_change": 100.0 * delta_et / BASELINE_METRICS["ET_Dice"],
        "TC_absolute_difference": tc_difference,
        "WT_absolute_difference": wt_difference,
        "TC_WT_invariant_within_1e-6": invariance,
        "predicted_mean_change_delta_et_over_3": predicted_delta_mean,
        "observed_mean_change": observed_delta_mean,
        "mean_change_consistency_difference": observed_delta_mean - predicted_delta_mean,
        "best_epoch_gamma": float(best_row["gamma"]),
        "best_epoch_tanh_gamma": float(best_row["tanh_gamma"]),
        "best_checkpoint": str(CHECKPOINT_ROOT / "best.pth"),
        "best_checkpoint_sha256": sha256(CHECKPOINT_ROOT / "best.pth"),
        "last_checkpoint": str(CHECKPOINT_ROOT / "last.pth"),
        "last_checkpoint_sha256": sha256(CHECKPOINT_ROOT / "last.pth"),
        "qualitative_cases": len(selection),
        "test_samples_accessed": 0,
        "full_b2_started": False,
        "full_longitudinal_started": False,
    }
    write_json(RESULT_ROOT / "final_validation.json", final)
    write_json(RESULT_ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    args = parse_args()
    configure_run_paths(args.run_tag)
    if args.stage == "preflight":
        run_preflight(args)
        return
    if args.stage == "amp-smoke":
        run_amp_smoke(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    training = train_b1(args)
    finalize_b1(args, training)


if __name__ == "__main__":
    main()
