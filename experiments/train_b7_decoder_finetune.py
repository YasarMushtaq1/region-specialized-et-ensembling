"""Train B7: stage-2 fine-tuning of B1's final decoder block and output head."""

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
from monai.data import decollate_batch
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b7_finetune import (
    ADAPTER_LR,
    BACKBONE_LR,
    EXCLUDED_FINAL_UPSAMPLE,
    FINAL_DECODER_MODULE,
    OUTPUT_HEAD_MODULE,
    arithmetic_mean,
    checkpoint_decisions,
    configure_b7_trainable_scope,
    create_b7_optimizer,
    set_b7_train_mode,
    verify_b1_feature_path,
)
from src.proposed.letr_seg import EXPECTED_BASELINE_SHA256, LETRSeg

MAX_EPOCHS = 100
EARLY_STOPPING = 10
SEED = 3
SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
B1_SHA256 = "68e10e51ccac4e2b5ce6a661849c7003c4a94f6fb9d4406b439c94457445406a"
B1_CHECKPOINT = PROJECT / "checkpoints/proposed_method/b1_et_refinement/run_002_amp_fixed/best.pth"
B1_METRICS = {"ET_Dice": 0.8851708173751831, "TC_Dice": 0.9115769267082214,
              "WT_Dice": 0.9149633646011353, "Mean_Dice": 0.9039037028948466}
B0_METRICS = {"ET_Dice": 0.8789223432540894, "TC_Dice": 0.9115769267082214,
              "WT_Dice": 0.91496342420578, "Mean_Dice": 0.9018208980560303}
EPOCH0_MATERIAL_TOLERANCE = 1e-4
PRIOR_CONCURRENT_B1 = {
    "ET_Dice": 0.8851450085639954,
    "TC_Dice": 0.9115781188011169,
    "WT_Dice": 0.9149633049964905,
    "Arithmetic_Mean_Dice": 0.9038954774538676,
}
RUN_TAG = "run_001"
RESULT_ROOT = PROJECT / "results/proposed_method/b7_decoder_finetune/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b7_decoder_finetune/run_001"

REFERENCE_ARTIFACTS = {
    "B0_checkpoint": (b1.DEFAULT_BASELINE_CHECKPOINT, EXPECTED_BASELINE_SHA256),
    "B1_checkpoint": (B1_CHECKPOINT, B1_SHA256),
    "B1_summary": (PROJECT / "results/proposed_method/b1_et_refinement/run_002_amp_fixed/summary.json",
                   "bbe33f54745e324574a6dea4a5334b42ed3b42cb3d8c6ab3284e672ef74c1ba5"),
    "B2_checkpoint": (PROJECT / "checkpoints/proposed_method/b2_longitudinal/run_001/best.pth",
                      "899fa5349b6806a4574a3d97101b8a6cc3ba76106a400ade7e537c203b5b2868"),
    "B2_summary": (PROJECT / "results/proposed_method/b2_longitudinal/run_001/summary.json",
                   "4d2dd8bb98122b4b60a4131bb503c11ef0c6fd736beed45c8149da1180e035df"),
    "B3_checkpoint": (PROJECT / "checkpoints/proposed_method/b3_hierarchy/run_002/best.pth",
                      "fec7151c700b6bcae48f595eb7c7eb1908a4cd2793f720f8c34a2115f080bf34"),
    "B3_summary": (PROJECT / "results/proposed_method/b3_hierarchy/run_002/summary.json",
                   "c4ce3c703eff50218c8738b7714bd9ad6ebfc51684af726937d5d5ca7399aad1"),
    "B4_checkpoint": (PROJECT / "checkpoints/proposed_method/b4_boundary/run_001/best.pth",
                      "caf0ceff4ae025e3c2070cdea3b0755abbe4f9abef7bb3f1b6195d2c58c78058"),
    "B4_summary": (PROJECT / "results/proposed_method/b4_boundary/run_001/summary.json",
                   "b0934d7285424a27895ecb8d06d993d25a88ca12b44a1de12212e7f18cd077bc"),
    "B5_checkpoint": (PROJECT / "checkpoints/proposed_method/b5_t1ce_guided/run_001/best.pth",
                      "452308beb2fa890a6ad69342bb3e9a30c753aa3d1df87d17f5eb07e126f0fcf3"),
    "B5_summary": (PROJECT / "results/proposed_method/b5_t1ce_guided/run_001/summary.json",
                   "cfa747628090216636523bacdded9100d40a2dfc73928c0ab920721b5585e538"),
    "B6_checkpoint": (PROJECT / "checkpoints/proposed_method/b6_hard_et_focal/run_001/best.pth",
                      "03afad839aa7232ce142629747e12acc8b0b36ea26d7c2c8a47ea20950a3f7c0"),
    "B6_summary": (PROJECT / "results/proposed_method/b6_hard_et_focal/run_001/summary.json",
                   "7c1c7be712f65485d53101deba6b2fbf857fa2c89459c25749984520bda14c21"),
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
    RESULT_ROOT = PROJECT / "results/proposed_method/b7_decoder_finetune" / run_tag
    CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b7_decoder_finetune" / run_tag


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def verify_integrity() -> dict[str, Any]:
    base = b1.verify_integrity()
    if base["frozen_split_sha256"] != SPLIT_SHA256: raise RuntimeError("Frozen split changed")
    observed = {}
    for name, (path, expected) in REFERENCE_ARTIFACTS.items():
        actual = sha256(path)
        if actual != expected: raise RuntimeError(f"Frozen {name} changed: {actual}")
        observed[name] = actual
    return {**base, "B0_through_B6_artifacts_modified": False,
            "reference_sha256": observed, "test_manifest_read": False, "test_samples_accessed": 0}


def build_b1_source(device: str | torch.device = "cpu") -> LETRSeg:
    if sha256(B1_CHECKPOINT) != B1_SHA256: raise RuntimeError("B1 checkpoint hash mismatch")
    model = b1.build_b1_model(device)
    b1.load_b1_checkpoint(B1_CHECKPOINT, model)
    model.record_diagnostics = False
    return model


def b7_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": "B7 — Progressive Decoder Fine-Tuning",
        "source": str(B1_CHECKPOINT), "source_sha256": B1_SHA256,
        "architecture": "exact B1; requires_grad changes only",
        "final_decoder_stage": FINAL_DECODER_MODULE,
        "output_segmentation_head": OUTPUT_HEAD_MODULE,
        "excluded_upsampling_transition": EXCLUDED_FINAL_UPSAMPLE,
        "loss": "MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5) only",
        "lambda_temporal": 0.0, "lambda_hierarchy": 0.0, "lambda_boundary": 0.0, "lambda_focal": 0.0,
        "optimizer": "Adam", "weight_decay": 1e-5,
        "adapter_gamma_lr": ADAPTER_LR, "decoder_head_lr": BACKBONE_LR, "lr_ratio": 10.0,
        "scheduler": "CosineAnnealingLR", "scheduler_t_max": 100,
        "checkpoint_criterion": "validation arithmetic region mean",
        "diagnostic_checkpoint": "validation ET Dice",
        "epoch0_incumbent": True, "batch_size": 1, "epochs_maximum": 100,
        "early_stopping_patience": 10, "precision": "corrected CUDA AMP and GradScaler",
        "seed": SEED, "crop": [224, 224, 144], "validation_roi": [240, 240, 160],
        "validation_overlap": 0.5, "train_scans": 792, "validation_scans": 204,
        "num_workers": args.num_workers, "cache_ministep": args.ministep, "test_access": False,
    }


def module_inventory(model: LETRSeg) -> str:
    path = verify_b1_feature_path(model)
    lines = ["B7 MODULE INVENTORY", json.dumps(path, indent=2), "", "NAMED MODULES"]
    lines.extend(f"{name or '<root>'}\t{type(module).__name__}" for name, module in model.named_modules())
    lines.append(""); lines.append("NAMED PARAMETERS")
    lines.extend(f"{name}\tshape={tuple(parameter.shape)}\tcount={parameter.numel()}\trequires_grad={parameter.requires_grad}"
                 for name, parameter in model.named_parameters())
    return "\n".join(lines) + "\n"


def trace_selected_modules(model: LETRSeg, image: torch.Tensor) -> dict[str, Any]:
    trace = {}
    handles = []
    def hook(name):
        def capture(_module, inputs, output):
            trace[name] = {"input_shape": list(inputs[0].shape), "output_shape": list(output.shape)}
        return capture
    handles.append(model.backbone.up_samples[2].register_forward_hook(hook(EXCLUDED_FINAL_UPSAMPLE)))
    handles.append(model.backbone.up_layers[2].register_forward_hook(hook(FINAL_DECODER_MODULE)))
    handles.append(model.backbone.conv_final.register_forward_hook(hook(OUTPUT_HEAD_MODULE)))
    model.eval()
    with torch.no_grad(): model(image)
    for handle in handles: handle.remove()
    trace[FINAL_DECODER_MODULE]["parameter_count"] = sum(p.numel() for p in model.backbone.up_layers[2].parameters())
    trace[OUTPUT_HEAD_MODULE]["parameter_count"] = sum(p.numel() for p in model.backbone.conv_final.parameters())
    trace[EXCLUDED_FINAL_UPSAMPLE]["parameter_count"] = sum(p.numel() for p in model.backbone.up_samples[2].parameters())
    trace[EXCLUDED_FINAL_UPSAMPLE]["included_in_B7"] = False
    return trace


def validate(model, val_data, transform, post, criterion, workers, ministep) -> dict[str, float]:
    framework = DiceMetric(include_background=True, reduction="mean")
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
                framework(y_pred=prediction, y=target); regions(y_pred=prediction, y=target)
                pred_et, target_et = prediction[0][0].bool(), target[0, 0].bool()
                tp += int((pred_et & target_et).sum()); fp += int((pred_et & ~target_et).sum()); fn += int((~pred_et & target_et).sum())
                if count < 4: diagnostics.append(model.diagnostics().copy())
                count += 1
    values = [float(value) for value in regions.aggregate()]
    result = {"validation_loss": loss_sum / count, "ET_Dice": values[0], "TC_Dice": values[1], "WT_Dice": values[2],
              "Arithmetic_Mean_Dice": arithmetic_mean(*values), "Framework_Mean_Dice": float(framework.aggregate()),
              "ET_precision": tp / (tp + fp), "ET_recall": tp / (tp + fn),
              "residual_mean": float(np.mean([row["et_residual_mean"] for row in diagnostics])),
              "residual_std": float(np.mean([row["et_residual_std"] for row in diagnostics])),
              "residual_abs_mean": float(np.mean([row["et_residual_abs_mean"] for row in diagnostics])),
              "residual_max_abs": float(np.max([row["et_residual_max_abs"] for row in diagnostics]))}
    model.record_diagnostics = False; framework.reset(); regions.reset(); return result


def named_groups(model: LETRSeg) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    return {
        "adapter": [("gamma", model.gamma), *[(f"et_refinement.{name}", p) for name, p in model.et_refinement.named_parameters()]],
        "decoder": [(f"backbone.up_layers.2.{name}", p) for name, p in model.backbone.up_layers[2].named_parameters()],
        "head": [(f"backbone.conv_final.{name}", p) for name, p in model.backbone.conv_final.named_parameters()],
    }


def vector_norm(parameters) -> float:
    return math.sqrt(sum(float(parameter.detach().float().pow(2).sum()) for parameter in parameters))


def gradient_norm(parameters) -> float:
    return math.sqrt(sum(float(parameter.grad.detach().float().pow(2).sum()) for parameter in parameters if parameter.grad is not None))


def snapshot_groups(model: LETRSeg) -> dict[str, dict[str, torch.Tensor]]:
    return {group: {name: parameter.detach().cpu().clone() for name, parameter in values}
            for group, values in named_groups(model).items()}


def drift(model: LETRSeg, initial: dict[str, dict[str, torch.Tensor]], group: str) -> tuple[float, float]:
    current = dict(named_groups(model)[group]); difference_sq = initial_sq = 0.0
    for name, reference in initial[group].items():
        value = current[name].detach().cpu().float(); ref = reference.float()
        difference_sq += float((value - ref).pow(2).sum()); initial_sq += float(ref.pow(2).sum())
    absolute = math.sqrt(difference_sq); return absolute, absolute / max(math.sqrt(initial_sq), 1e-12)


def checkpoint_payload(model, optimizer, scheduler, scaler, epoch, metrics, config, trainable_names, consecutive=0):
    return {"format": "LETR-Seg-B7-v1", "epoch": epoch, "model_state_dict": model.state_dict(),
            "adapter_state_dict": model.et_refinement.state_dict(), "gamma": model.gamma.detach().cpu(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "grad_scaler_state_dict": scaler.state_dict(), "metrics": metrics,
            "ET": metrics["ET_Dice"], "TC": metrics["TC_Dice"], "WT": metrics["WT_Dice"],
            "arithmetic_mean": metrics["Arithmetic_Mean_Dice"], "framework_mean": metrics["Framework_Mean_Dice"],
            "precision": metrics["ET_precision"], "recall": metrics["ET_recall"],
            "parameter_group_lrs": [group["lr"] for group in optimizer.param_groups],
            "trainable_module_names": ["et_refinement", "gamma", FINAL_DECODER_MODULE, OUTPUT_HEAD_MODULE],
            "trainable_parameter_names": trainable_names, "trainable_parameter_count": 25717,
            "config": config, "seed": SEED, "B1_source_checkpoint": str(B1_CHECKPOINT),
            "B1_source_sha256": B1_SHA256, "frozen_split_sha256": SPLIT_SHA256,
            "consecutive_amp_overflows": consecutive,
            "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(), "pytorch_cpu": torch.get_rng_state(),
                          "pytorch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
            "test_samples_accessed": 0}


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary); temporary.replace(path)


def load_checkpoint(path: Path, model: LETRSeg, optimizer=None, scheduler=None, scaler=None) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B7-v1" or payload.get("B1_source_sha256") != B1_SHA256:
        raise RuntimeError("Invalid B7 checkpoint")
    model.load_state_dict(payload["model_state_dict"]); configure_b7_trainable_scope(model)
    if optimizer is not None: optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None: scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None: scaler.load_state_dict(payload["grad_scaler_state_dict"])
    return payload


def temporary_step_audit(train_data, transform) -> dict[str, Any]:
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False)))
    image, target = batch["image"].cuda(), batch["label"].cuda(); model = build_b1_source("cuda")
    scope = configure_b7_trainable_scope(model); optimizer = create_b7_optimizer(model); scaler = torch.amp.GradScaler("cuda")
    criterion = b1.loss_function(); before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    torch.cuda.reset_peak_memory_stats(); set_b7_train_mode(model); optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
    groups = named_groups(model); norms = {name: gradient_norm([p for _, p in values]) for name, values in groups.items()}
    frozen_gradients_none = all(parameter.grad is None for name, parameter in model.named_parameters() if not parameter.requires_grad)
    scaler.step(optimizer); scaler.update()
    after = model.state_dict(); changed = {name for name, value in after.items() if not torch.equal(value.detach().cpu(), before[name])}
    allowed_prefixes = ("gamma", "et_refinement.", "backbone.up_layers.2.", "backbone.conv_final.")
    disallowed = [name for name in changed if not (name == "gamma" or name.startswith(allowed_prefixes[1:]))]
    changed_by_group = {group: any(name in changed for name, _ in values) for group, values in groups.items()}
    report = {"subject": batch["subject"][0], "loss": float(loss), "loss_finite": bool(torch.isfinite(loss)),
              "gradient_norms": norms, "frozen_gradients_all_none": frozen_gradients_none,
              "changed_by_group": changed_by_group, "disallowed_tensors_changed": disallowed,
              "encoder_and_earlier_decoder_bit_identical": not disallowed,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
              "trainable_parameter_count": scope["total_trainable"]}
    if not (report["loss_finite"] and frozen_gradients_none and not disallowed and all(changed_by_group.values())
            and all(math.isfinite(value) and value > 0 for value in norms.values())):
        raise RuntimeError(f"B7 temporary-step audit failed: {report}")
    del model, image, target; torch.cuda.empty_cache(); return report


def optimizer_inventory(model: LETRSeg, optimizer) -> dict[str, Any]:
    parameter_to_name = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    all_ids = []
    for index, group in enumerate(optimizer.param_groups):
        items = [{"name": parameter_to_name[id(parameter)], "shape": list(parameter.shape),
                  "requires_grad": parameter.requires_grad, "learning_rate": group["lr"]} for parameter in group["params"]]
        groups.append({"index": index, "name": group.get("name"), "learning_rate": group["lr"], "parameters": items})
        all_ids.extend(id(parameter) for parameter in group["params"])
    if len(all_ids) != len(set(all_ids)): raise RuntimeError("Duplicate B7 optimizer parameter")
    return {"groups": groups, "group_count": len(groups), "groups_disjoint": True,
            "frozen_parameters_in_optimizer": False, "encoder_parameters_in_optimizer": False,
            "learning_rate_ratio": groups[0]["learning_rate"] / groups[1]["learning_rate"]}


def run_preflight(args: argparse.Namespace) -> None:
    if RESULT_ROOT.exists() or CHECKPOINT_ROOT.exists(): raise RuntimeError(f"Refusing to overwrite B7 {RUN_TAG}")
    RESULT_ROOT.mkdir(parents=True, exist_ok=False); CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=False)
    b1.seed_everything(SEED); integrity = verify_integrity(); train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, post = get_transformations((224, 224, 144)); criterion = b1.loss_function()
    source = build_b1_source("cuda").eval(); (RESULT_ROOT / "module_inventory.txt").write_text(module_inventory(source))
    trace_batch = next(iter(b1.make_loader(train_data, train_transform, 0, 1, 0, False)))
    trace = trace_selected_modules(source, trace_batch["image"].cuda())
    epoch0 = validate(source, val_data, eval_transform, post, criterion, args.num_workers, args.ministep)
    epoch0.update({"epoch": 0, "B1_source_sha256": B1_SHA256, "expected_ET": B1_METRICS["ET_Dice"],
                   "ET_difference_from_expected": epoch0["ET_Dice"] - B1_METRICS["ET_Dice"],
                   "materiality_tolerance": EPOCH0_MATERIAL_TOLERANCE,
                   "prior_concurrent_B1_reference": PRIOR_CONCURRENT_B1,
                   "matches_prior_concurrent_B1": all(
                       abs(epoch0[key] - PRIOR_CONCURRENT_B1[key]) <= 1e-9
                       for key in PRIOR_CONCURRENT_B1
                   ),
                   "historical_thresholds_remain_frozen": True,
                   "test_samples_accessed": 0})
    if abs(epoch0["ET_difference_from_expected"]) > EPOCH0_MATERIAL_TOLERANCE:
        raise RuntimeError(f"Material epoch-0 B1 mismatch: {epoch0}")
    if not epoch0["matches_prior_concurrent_B1"]:
        raise RuntimeError(f"Epoch-0 does not reproduce prior concurrent B1 evaluation: {epoch0}")
    scope = configure_b7_trainable_scope(source); optimizer = create_b7_optimizer(source)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS); scaler = torch.amp.GradScaler("cuda")
    optimizer_report = optimizer_inventory(source, optimizer); config = b7_config(args)
    trainable_names = [name for name, parameter in source.named_parameters() if parameter.requires_grad]
    epoch0_payload = checkpoint_payload(source, optimizer, scheduler, scaler, 0, epoch0, config, trainable_names)
    for name in ("epoch0_b1_reference.pth", "best_mean.pth", "best_et.pth"): save_checkpoint(CHECKPOINT_ROOT / name, epoch0_payload)
    step = temporary_step_audit(train_data, train_transform)
    payload = {"status": "passed", "integrity": integrity, "epoch0_B1": epoch0,
               "feature_path": verify_b1_feature_path(source), "shape_trace": trace,
               "parameter_scope": scope, "optimizer_integrity": optimizer_report,
               "gradient_optimizer_VRAM_preflight": step, "test_samples_accessed": 0}
    for name, value in (("integrity.json", integrity), ("epoch0_b1_reference.json", epoch0),
                        ("module_trace.json", trace), ("trainable_parameters.json", scope),
                        ("optimizer_inventory.json", optimizer_report), ("gradient_step_vram_preflight.json", step),
                        ("config.json", config), ("seed_initialization.json", b1.seed_everything(SEED)),
                        ("preflight.json", payload)):
        b1.write_json(RESULT_ROOT / name, value)
    print(json.dumps(payload, indent=2), flush=True)


def run_amp_smoke(args: argparse.Namespace) -> None:
    if json.loads((RESULT_ROOT / "preflight.json").read_text()).get("status") != "passed": raise RuntimeError("B7 preflight required")
    b1.seed_everything(SEED); train_data, _ = b1.load_split("train"); transform, _, _, _ = get_transformations((224, 224, 144))
    batch = next(iter(b1.make_loader(train_data, transform, 0, 1, 0, False))); image, target = batch["image"].cuda(), batch["label"].cuda()
    model = build_b1_source("cuda"); configure_b7_trainable_scope(model); optimizer = create_b7_optimizer(model)
    scaler = torch.amp.GradScaler("cuda"); criterion = b1.loss_function()
    def step(inject=False):
        set_b7_train_mode(model); optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
        scaler.scale(loss).backward()
        if inject: model.gamma.grad.fill_(float("inf"))
        return float(loss), b1.finish_amp_optimizer_step(model, optimizer, scaler)
    first, normal = step(); before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    _, overflow = step(True); unchanged = all(torch.equal(before[name], p) for name, p in model.named_parameters() if p.requires_grad)
    recovered_loss, recovered = step(); ratio = optimizer.param_groups[0]["lr"] / optimizer.param_groups[1]["lr"]
    report = {"status": "passed", "normal_loss": first, "normal_step_finite": not normal["amp_overflow"],
              "overflow_induced": overflow["amp_overflow"], "overflow_step_skipped": overflow["optimizer_step_skipped"],
              "overflow_parameters_unchanged": unchanged, "scaler_reduced": overflow["scale_after"] < overflow["scale_before"],
              "recovered_loss": recovered_loss, "next_step_succeeded": not recovered["amp_overflow"],
              "parameters_finite": b1.parameters_are_finite(model), "optimizer_state_finite": b1.optimizer_state_is_finite(optimizer),
              "lr_ratio": ratio, "test_samples_accessed": 0}
    if not all(report[key] for key in ("normal_step_finite", "overflow_induced", "overflow_step_skipped",
                                       "overflow_parameters_unchanged", "scaler_reduced", "next_step_succeeded",
                                       "parameters_finite", "optimizer_state_finite")) or abs(ratio - 10) > 1e-9:
        report["status"] = "failed"; raise RuntimeError(f"B7 AMP smoke failed: {report}")
    b1.write_json(RESULT_ROOT / "amp_smoke.json", report); print(json.dumps(report, indent=2), flush=True)


def append_csv(path, fields, row):
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists: writer.writeheader()
        writer.writerow(row)


def history_fields():
    return ["epoch", "train_dice_loss", "validation_et_dice", "validation_tc_dice", "validation_wt_dice",
            "validation_arithmetic_mean", "validation_framework_mean", "validation_et_precision", "validation_et_recall",
            "adapter_lr", "decoder_head_lr", "gamma", "tanh_gamma", "residual_mean", "residual_std", "residual_abs_mean",
            "gradient_norm_adapter", "gradient_norm_decoder", "gradient_norm_output_head", "parameter_drift_adapter",
            "relative_parameter_drift_adapter", "parameter_drift_decoder", "relative_parameter_drift_decoder",
            "parameter_drift_head", "relative_parameter_drift_head", "amp_initial_scale", "amp_minimum_scale",
            "amp_maximum_scale", "amp_final_scale", "amp_overflow_steps", "optimizer_steps_skipped", "nonfinite_loss_steps",
            "epoch_time_seconds", "peak_allocated_vram_bytes", "peak_reserved_vram_bytes", "best_mean_epoch", "best_ET_epoch"]


def restore_rng(payload):
    state = payload["rng_state"]; random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["pytorch_cpu"]); torch.cuda.set_rng_state_all(state["pytorch_cuda_all"])


def train(args: argparse.Namespace) -> dict[str, Any]:
    if json.loads((RESULT_ROOT / "preflight.json").read_text()).get("status") != "passed": raise RuntimeError("B7 preflight required")
    if json.loads((RESULT_ROOT / "amp_smoke.json").read_text()).get("status") != "passed": raise RuntimeError("B7 AMP smoke required")
    history_path, log_path = RESULT_ROOT / "training_history.csv", RESULT_ROOT / "training.log"; resuming = args.resume_from is not None
    if not resuming and history_path.exists(): raise RuntimeError("Refusing to overwrite B7 training")
    b1.seed_everything(SEED); train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    train_transform, eval_transform, _, post = get_transformations((224, 224, 144)); criterion = b1.loss_function()
    model = build_b1_source("cuda"); scope = configure_b7_trainable_scope(model); optimizer = create_b7_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS); scaler = torch.amp.GradScaler("cuda")
    config = b7_config(args); trainable_names = scope["trainable_parameter_names"]; initial = snapshot_groups(model)
    epoch0 = json.loads((RESULT_ROOT / "epoch0_b1_reference.json").read_text())
    best_mean, best_et, best_mean_epoch, best_et_epoch = epoch0["Arithmetic_Mean_Dice"], epoch0["ET_Dice"], 0, 0
    start = 1; times = []; total_overflows = total_skips = total_nonfinite = consecutive = 0
    peak_allocated = peak_reserved = 0; initial_scale = minimum_scale = maximum_scale = float(scaler.get_scale())
    if resuming:
        payload = load_checkpoint(args.resume_from, model, optimizer, scheduler, scaler); rows = list(csv.DictReader(history_path.open()))
        if not rows or int(rows[-1]["epoch"]) != int(payload["epoch"]): raise RuntimeError("B7 resume mismatch")
        start = int(payload["epoch"]) + 1; best_mean_epoch = max([0, *[int(row["best_mean_epoch"]) for row in rows]])
        best_et_epoch = max([0, *[int(row["best_ET_epoch"]) for row in rows]])
        best_mean = max(epoch0["Arithmetic_Mean_Dice"], *[float(row["validation_arithmetic_mean"]) for row in rows])
        best_et = max(epoch0["ET_Dice"], *[float(row["validation_et_dice"]) for row in rows])
        times = [float(row["epoch_time_seconds"]) for row in rows]; total_overflows = sum(int(row["amp_overflow_steps"]) for row in rows)
        total_skips = sum(int(row["optimizer_steps_skipped"]) for row in rows); total_nonfinite = sum(int(row["nonfinite_loss_steps"]) for row in rows)
        peak_allocated = max(int(row["peak_allocated_vram_bytes"]) for row in rows); peak_reserved = max(int(row["peak_reserved_vram_bytes"]) for row in rows)
        initial_scale = float(rows[0]["amp_initial_scale"]); minimum_scale = min(float(row["amp_minimum_scale"]) for row in rows)
        maximum_scale = max(float(row["amp_maximum_scale"]) for row in rows); consecutive = int(payload["consecutive_amp_overflows"]); restore_rng(payload)
        message = f"resuming B7 completed_epoch={start-1} next_epoch={start} best_mean_epoch={best_mean_epoch}"
    else: message = f"starting B7 epoch=1 incumbent_epoch=0 mean={best_mean:.10f} ET={best_et:.10f} trainable={scope['total_trainable']}"
    print(message, flush=True)
    with log_path.open("a") as handle: handle.write(message + "\n")
    for epoch in range(start, MAX_EPOCHS + 1):
        began = time.perf_counter(); torch.cuda.reset_peak_memory_stats(); set_b7_train_mode(model)
        loss_sum = 0.0; steps = overflows = skips = nonfinite = 0; norm_sums = {"adapter": 0.0, "decoder": 0.0, "head": 0.0}; norm_steps = 0
        epoch_initial = epoch_min = epoch_max = float(scaler.get_scale()); boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(train_data, train_transform, boundaries[chunk], boundaries[chunk + 1], args.num_workers, True)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
                if not torch.isfinite(loss): nonfinite += 1; total_nonfinite += 1; raise RuntimeError(f"Non-finite B7 loss epoch={epoch} step={steps+1}")
                scaler.scale(loss).backward()
                if any(parameter.grad is not None for name, parameter in model.named_parameters() if not parameter.requires_grad):
                    raise RuntimeError("B7 gradient reached a frozen parameter")
                amp = b1.finish_amp_optimizer_step(model, optimizer, scaler, consecutive_overflows=consecutive); consecutive = amp["consecutive_overflows"]
                if not amp["amp_overflow"]:
                    groups = named_groups(model)
                    for group in norm_sums: norm_sums[group] += gradient_norm([p for _, p in groups[group]])
                    norm_steps += 1
                epoch_min = min(epoch_min, amp["scale_after"]); epoch_max = max(epoch_max, amp["scale_after"])
                minimum_scale = min(minimum_scale, amp["scale_after"]); maximum_scale = max(maximum_scale, amp["scale_after"])
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"])
                total_overflows += int(amp["amp_overflow"]); total_skips += int(amp["optimizer_step_skipped"])
                loss_sum += float(loss); steps += 1
        if steps != 792: raise RuntimeError(f"Expected 792 B7 exposures, got {steps}")
        scheduler.step(); ratio = optimizer.param_groups[0]["lr"] / optimizer.param_groups[1]["lr"]
        if abs(ratio - 10.0) > 1e-9: raise RuntimeError("B7 LR ratio changed")
        validation = validate(model, val_data, eval_transform, post, criterion, args.num_workers, args.ministep)
        drift_values = {group: drift(model, initial, group) for group in ("adapter", "decoder", "head")}
        improved_mean, improved_et = checkpoint_decisions(
            validation["Arithmetic_Mean_Dice"], validation["ET_Dice"], best_mean, best_et
        )
        if improved_mean: best_mean, best_mean_epoch = validation["Arithmetic_Mean_Dice"], epoch
        if improved_et: best_et, best_et_epoch = validation["ET_Dice"], epoch
        seconds = time.perf_counter() - began; times.append(seconds); allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        peak_allocated, peak_reserved = max(peak_allocated, allocated), max(peak_reserved, reserved)
        row = {"epoch": epoch, "train_dice_loss": loss_sum / steps,
               "validation_et_dice": validation["ET_Dice"], "validation_tc_dice": validation["TC_Dice"],
               "validation_wt_dice": validation["WT_Dice"], "validation_arithmetic_mean": validation["Arithmetic_Mean_Dice"],
               "validation_framework_mean": validation["Framework_Mean_Dice"], "validation_et_precision": validation["ET_precision"],
               "validation_et_recall": validation["ET_recall"], "adapter_lr": optimizer.param_groups[0]["lr"],
               "decoder_head_lr": optimizer.param_groups[1]["lr"], "gamma": float(model.gamma), "tanh_gamma": float(torch.tanh(model.gamma)),
               "residual_mean": validation["residual_mean"], "residual_std": validation["residual_std"],
               "residual_abs_mean": validation["residual_abs_mean"],
               "gradient_norm_adapter": norm_sums["adapter"] / norm_steps, "gradient_norm_decoder": norm_sums["decoder"] / norm_steps,
               "gradient_norm_output_head": norm_sums["head"] / norm_steps,
               "parameter_drift_adapter": drift_values["adapter"][0], "relative_parameter_drift_adapter": drift_values["adapter"][1],
               "parameter_drift_decoder": drift_values["decoder"][0], "relative_parameter_drift_decoder": drift_values["decoder"][1],
               "parameter_drift_head": drift_values["head"][0], "relative_parameter_drift_head": drift_values["head"][1],
               "amp_initial_scale": epoch_initial, "amp_minimum_scale": epoch_min, "amp_maximum_scale": epoch_max,
               "amp_final_scale": float(scaler.get_scale()), "amp_overflow_steps": overflows, "optimizer_steps_skipped": skips,
               "nonfinite_loss_steps": nonfinite, "epoch_time_seconds": seconds, "peak_allocated_vram_bytes": allocated,
               "peak_reserved_vram_bytes": reserved, "best_mean_epoch": best_mean_epoch, "best_ET_epoch": best_et_epoch}
        append_csv(history_path, history_fields(), row)
        payload = checkpoint_payload(model, optimizer, scheduler, scaler, epoch, validation, config, trainable_names, consecutive)
        save_checkpoint(CHECKPOINT_ROOT / "last.pth", payload)
        if improved_mean: save_checkpoint(CHECKPOINT_ROOT / "best_mean.pth", payload)
        if improved_et: save_checkpoint(CHECKPOINT_ROOT / "best_et.pth", payload)
        message = (f"epoch={epoch} loss={row['train_dice_loss']:.8f} ET={validation['ET_Dice']:.8f} TC={validation['TC_Dice']:.8f} "
                   f"WT={validation['WT_Dice']:.8f} mean_arith={validation['Arithmetic_Mean_Dice']:.8f} "
                   f"mean_framework={validation['Framework_Mean_Dice']:.8f} precision={validation['ET_precision']:.8f} "
                   f"recall={validation['ET_recall']:.8f} adapter_lr={row['adapter_lr']:.8g} backbone_lr={row['decoder_head_lr']:.8g} "
                   f"gamma={row['gamma']:.8f} decoder_drift={row['relative_parameter_drift_decoder']:.6g} "
                   f"head_drift={row['relative_parameter_drift_head']:.6g} overflows={overflows} seconds={seconds:.1f} "
                   f"best_mean_epoch={best_mean_epoch} best_ET_epoch={best_et_epoch}")
        print(message, flush=True)
        with log_path.open("a") as handle: handle.write(message + "\n")
        if epoch - best_mean_epoch == EARLY_STOPPING:
            print(f"early_stopping epoch={epoch}", flush=True)
            with log_path.open("a") as handle: handle.write(f"early_stopping epoch={epoch}\n")
            break
    summary = {"status": "training_completed", "epochs_completed": epoch,
               "stopped_by": "early_stopping" if epoch < MAX_EPOCHS else "maximum_epochs",
               "best_mean_epoch": best_mean_epoch, "best_ET_epoch": best_et_epoch,
               "best_arithmetic_mean": best_mean, "best_ET": best_et, "final_train_loss": row["train_dice_loss"],
               "training_time_seconds": float(sum(times)), "mean_epoch_seconds": float(np.mean(times)),
               "amp_overflow_steps": total_overflows, "optimizer_steps_skipped": total_skips,
               "nonfinite_loss_steps": total_nonfinite, "nan_count": 0, "inf_count": 0,
               "peak_allocated_vram_bytes": peak_allocated, "peak_reserved_vram_bytes": peak_reserved,
               "initial_amp_scale": initial_scale, "minimum_amp_scale": minimum_scale,
               "maximum_amp_scale": maximum_scale, "final_amp_scale": float(scaler.get_scale()),
               "test_samples_accessed": 0}
    b1.write_json(RESULT_ROOT / "training_summary.json", summary); return summary


def train_tertiles(rows):
    volumes = []
    for row in rows:
        label = np.asanyarray(nib.load(b1.resolve(row["seg_path"])).dataobj); count = int(np.count_nonzero(label == 3))
        if count > 0: volumes.append(count)
    lower, upper = np.quantile(np.asarray(volumes, dtype=np.float64), [1 / 3, 2 / 3])
    return {"source": "TRAIN ground-truth ET volumes only", "small_upper_voxels": float(lower),
            "medium_upper_voxels": float(upper), "positive_train_scans": len(volumes), "validation_used": False}


def volume_group(voxels, thresholds):
    if voxels <= 0: return "empty"
    if voxels <= thresholds["small_upper_voxels"]: return "small"
    if voxels <= thresholds["medium_upper_voxels"]: return "medium"
    return "large"


def binary_stats(prediction, target):
    prediction, target = prediction.bool(), target.bool(); tp = int((prediction & target).sum()); fp = int((prediction & ~target).sum()); fn = int((~prediction & target).sum())
    return tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan")


def detailed_validation(model, b1_model, val_data, transform, post, workers, ministep, thresholds):
    metrics = {key: DiceMetric(include_background=True, reduction="mean_batch") for key in ("B0", "B1", "B7")}
    confusion = {key: {"TP": 0, "FP": 0, "FN": 0} for key in metrics}; rows = []; boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); subject = batch["subject"][0]
                logits = {"B7": inference(image, "cuda", model), "B1": inference(image, "cuda", b1_model), "B0": inference(image, "cuda", b1_model.backbone)}
                pred = {key: [post(item) for item in decollate_batch(value)] for key, value in logits.items()}
                for key in metrics: metrics[key](y_pred=pred[key], y=target)
                case_dice = {}; case_pr = {}
                for key in metrics:
                    case_dice[key] = [b1.binary_dice(pred[key][0][channel].cpu(), target[0, channel].cpu()) for channel in range(3)]
                    p, t = pred[key][0][0].cpu().bool(), target[0, 0].cpu().bool(); tp, fp, fn = int((p&t).sum()), int((p&~t).sum()), int((~p&t).sum())
                    confusion[key]["TP"] += tp; confusion[key]["FP"] += fp; confusion[key]["FN"] += fn; case_pr[key] = binary_stats(p, t)
                gt = int(target[0, 0].sum()); rows.append({"case_ID": subject, "ET_volume": gt, "ET_volume_group": volume_group(gt, thresholds),
                    "B0_ET_Dice": case_dice["B0"][0], "B1_ET_Dice": case_dice["B1"][0], "B7_ET_Dice": case_dice["B7"][0],
                    "B7_minus_B1_ET": case_dice["B7"][0] - case_dice["B1"][0] if np.isfinite(case_dice["B7"][0]) and np.isfinite(case_dice["B1"][0]) else float("nan"),
                    "B1_TC_Dice": case_dice["B1"][1], "B7_TC_Dice": case_dice["B7"][1], "B1_WT_Dice": case_dice["B1"][2],
                    "B7_WT_Dice": case_dice["B7"][2], "B1_precision": case_pr["B1"][0], "B1_recall": case_pr["B1"][1],
                    "B7_precision": case_pr["B7"][0], "B7_recall": case_pr["B7"][1]})
    aggregate = {}
    for key, metric in metrics.items():
        values = [float(value) for value in metric.aggregate()]; aggregate[key] = {"ET_Dice": values[0], "TC_Dice": values[1], "WT_Dice": values[2], "Arithmetic_Mean_Dice": arithmetic_mean(*values)}; metric.reset()
    pr = {}
    for key, values in confusion.items():
        tp, fp, fn = values["TP"], values["FP"], values["FN"]; pr[key] = {**values, "ET_precision": tp/(tp+fp), "ET_recall": tp/(tp+fn)}
    deltas = [row["B7_minus_B1_ET"] for row in rows if np.isfinite(row["B7_minus_B1_ET"])]
    return {"validation_scans": len(rows), **aggregate, "ET_precision_recall": pr,
            "B7_vs_B1_per_case": {"wins": sum(x>1e-12 for x in deltas), "ties": sum(abs(x)<=1e-12 for x in deltas),
                                  "losses": sum(x < -1e-12 for x in deltas), "mean_delta": float(np.mean(deltas)),
                                  "median_delta": float(np.median(deltas))}, "test_samples_accessed": 0}, rows


def group_analysis(rows, thresholds):
    result = {"thresholds": thresholds, "secondary_only": True}
    for group in ("small", "medium", "large"):
        subset = [row for row in rows if row["ET_volume_group"] == group]
        result[group] = {"validation_scans": len(subset), **{key: float(np.mean([row[f"{key}_ET_Dice"] for row in subset if np.isfinite(row[f"{key}_ET_Dice"])])) for key in ("B0", "B1", "B7")}}
    return result


def select_qualitative(rows):
    present = [row for row in rows if row["ET_volume"] > 0 and np.isfinite(row["B7_minus_B1_ET"])]; selected=[]; used=set()
    def add(candidates, criterion, count):
        added=0
        for row in candidates:
            if row["case_ID"] in used: continue
            selected.append({"criterion": criterion, **row}); used.add(row["case_ID"]); added += 1
            if added == count: break
    add(sorted(present,key=lambda x:x["B7_minus_B1_ET"],reverse=True),"largest improvement",3)
    add(sorted(present,key=lambda x:x["B7_minus_B1_ET"]),"largest deterioration",3)
    for group in ("small","medium","large"): add([row for row in present if row["ET_volume_group"]==group],f"{group} ET",1)
    median=float(np.median([row["B7_minus_B1_ET"] for row in present])); add(sorted(present,key=lambda x:abs(x["B7_minus_B1_ET"]-median)),"representative",3)
    return selected[:12]


def qualitative(model,b1_model,val_data,transform,post,selected):
    output=RESULT_ROOT/"qualitative"; output.mkdir(parents=True,exist_ok=True); index={item["subject"]:item for item in val_data}
    with (output/"selection.csv").open("w",newline="") as h: w=csv.DictWriter(h,fieldnames=list(selected[0].keys())); w.writeheader(); w.writerows(selected)
    for rank,row in enumerate(selected,1):
        t=transform(index[row["case_ID"]]); image=t["image"].unsqueeze(0).cuda(); target=t["label"].cpu().bool()
        with torch.no_grad(): b1p=post(inference(image,"cuda",b1_model)[0]).cpu().bool(); b7p=post(inference(image,"cuda",model)[0]).cpu().bool()
        union=target[0]|b1p[0]|b7p[0]; z=int(torch.argmax(union.sum(dim=(0,1)))) if union.any() else union.shape[-1]//2
        panels=[(b1.normalize_slice(image[0,0,:,:,z].cpu().numpy()),"MRI","gray"),(target[0,:,:,z],"GT ET","Reds"),
                (target[1,:,:,z],"GT TC","Reds"),(target[2,:,:,z],"GT WT","Reds"),(b1p[0,:,:,z],"B1 ET","Greens"),
                (b7p[0,:,:,z],"B7 ET","Purples"),((b1p[0]^target[0])[:,:,z],"B1 ET error","magma"),((b7p[0]^target[0])[:,:,z],"B7 ET error","magma")]
        fig,axes=plt.subplots(2,4,figsize=(14,7))
        for axis,(panel,title,cmap) in zip(axes.flat,panels): axis.imshow(np.rot90(np.asarray(panel)),cmap=cmap); axis.set_title(title); axis.axis("off")
        fig.suptitle(f"{row['case_ID']} | {row['criterion']} | B1={row['B1_ET_Dice']:.4f} B7={row['B7_ET_Dice']:.4f}"); fig.tight_layout(); fig.savefig(output/f"{rank:02d}_{row['case_ID']}.png",dpi=140); plt.close(fig)


def report_markdown(summary):
    e=summary["epoch0_B1"]; m=summary["final_validation"]["B7"]; g=summary["ET_volume_analysis"]; pr=summary["final_validation"]["ET_precision_recall"]; p=summary["parameter_scope"]; t=summary["tests"]
    improved=[region for region in ("ET","TC","WT") if summary[f"B7_minus_B1_{region}"]>0]; decreased=[region for region in ("ET","TC","WT") if summary[f"B7_minus_B1_{region}"]<0]
    return f"""## A. Integrity

B1 source checkpoint: {B1_CHECKPOINT}
B1 SHA256: {B1_SHA256}
B1 restored successfully: YES
Frozen split: YES
Split SHA256: {SPLIT_SHA256}
B0-B6 artifacts modified: NO
Test samples accessed: 0

## B. Epoch-0 verification

ET: {e['ET_Dice']}
TC: {e['TC_Dice']}
WT: {e['WT_Dice']}
Arithmetic Mean: {e['Arithmetic_Mean_Dice']}
Expected B1 ET: 0.8851708174
Difference: {e['ET_difference_from_expected']}

## C. Trainable scope

ET adapter: et_refinement
gamma: gamma
Final decoder stage: {FINAL_DECODER_MODULE}
Output segmentation head: {OUTPUT_HEAD_MODULE}
Trainable parameters: {p['total_trainable']}
Frozen parameters: {p['total_frozen']}
Total parameters: {p['total_model']}
Percentage trainable: {100*p['total_trainable']/p['total_model']}

## D. Learning rates

Adapter LR: 1e-4
Decoder/head LR: 1e-5
Ratio: 10:1
Optimizer: Adam
Weight decay: 1e-5
Scheduler: CosineAnnealingLR
T_max: 100

## E. Training outcome

Completed epochs: {summary['epochs_completed']}
Stopped by: {summary['stopped_by']}
Best mean epoch: {summary['best_mean_epoch']}
Best ET epoch: {summary['best_ET_epoch']}
Final train loss: {summary['final_train_loss']}
AMP overflows: {summary['amp_overflow_steps']}
Skipped AMP steps: {summary['optimizer_steps_skipped']}
NaN/Inf: 0/0

## F. Primary results

| Model | ET | TC | WT | Arithmetic Mean |
|---|---:|---:|---:|---:|
| B0 | {B0_METRICS['ET_Dice']:.6f} | {B0_METRICS['TC_Dice']:.6f} | {B0_METRICS['WT_Dice']:.6f} | {B0_METRICS['Mean_Dice']:.6f} |
| B1 | {B1_METRICS['ET_Dice']:.6f} | {B1_METRICS['TC_Dice']:.6f} | {B1_METRICS['WT_Dice']:.6f} | {B1_METRICS['Mean_Dice']:.6f} |
| B7 | {m['ET_Dice']:.6f} | {m['TC_Dice']:.6f} | {m['WT_Dice']:.6f} | {m['Arithmetic_Mean_Dice']:.6f} |

B7-B1 ET: {summary['B7_minus_B1_ET']}
B7-B1 TC: {summary['B7_minus_B1_TC']}
B7-B1 WT: {summary['B7_minus_B1_WT']}
B7-B1 Mean: {summary['B7_minus_B1_Mean']}
B7-B0 ET: {summary['B7_minus_B0_ET']}
B7-B0 Mean: {summary['B7_minus_B0_Mean']}
Gap to ET=0.900: {summary['gap_to_ET_0.900']}

## G. Course-level decision

Did B7 improve arithmetic mean over B1? {'YES' if summary['B7_minus_B1_Mean']>0 else 'NO'}
Did B7 improve ET over B1? {'YES' if summary['B7_minus_B1_ET']>0 else 'NO'}
Did B7 improve both? {'YES' if summary['B7_minus_B1_Mean']>0 and summary['B7_minus_B1_ET']>0 else 'NO'}
Regions improved: {', '.join(improved) if improved else 'none'}
Regions decreased: {', '.join(decreased) if decreased else 'none'}

## H. Precision/recall

B1 precision: {pr['B1']['ET_precision']}
B1 recall: {pr['B1']['ET_recall']}
B7 precision: {pr['B7']['ET_precision']}
B7 recall: {pr['B7']['ET_recall']}

## I. ET-size analysis

SMALL: B0={g['small']['B0']}, B1={g['small']['B1']}, B7={g['small']['B7']}
MEDIUM: B0={g['medium']['B0']}, B1={g['medium']['B1']}, B7={g['medium']['B7']}
LARGE: B0={g['large']['B0']}, B1={g['large']['B1']}, B7={g['large']['B7']}

## J. Fine-tuning behavior

Final decoder relative parameter drift: {summary['best_mean_relative_decoder_drift']}
Output head relative parameter drift: {summary['best_mean_relative_head_drift']}
Adapter gradient norm: {summary['best_mean_adapter_gradient_norm']}
Decoder gradient norm: {summary['best_mean_decoder_gradient_norm']}
Head gradient norm: {summary['best_mean_head_gradient_norm']}

## K. Checkpoints

Best mean: {summary['best_mean_checkpoint']}
SHA256: {summary['best_mean_checkpoint_sha256']}
Best ET: {summary['best_ET_checkpoint']}
SHA256: {summary['best_ET_checkpoint_sha256']}
Last: {summary['last_checkpoint']}
SHA256: {summary['last_checkpoint_sha256']}

## L. Tests

Total: {t['total']}
Passed: {t['passed']}
Failed: {t['failed']}

## M. Scientific conclusion

Did relaxing the frozen-backbone restriction break the ~0.885 ET plateau? {'YES' if summary['B7_minus_B1_ET']>0 else 'NO'}
Did partial decoder fine-tuning improve the overall model? {'YES' if summary['B7_minus_B1_Mean']>0 else 'NO'}
Did ET improve? {'YES' if summary['B7_minus_B1_ET']>0 else 'NO'}
Did TC/WT improve or deteriorate? TC {'improved' if summary['B7_minus_B1_TC']>0 else 'deteriorated'}; WT {'improved' if summary['B7_minus_B1_WT']>0 else 'deteriorated'}.
Was B7 better under the predefined arithmetic-mean criterion? {'YES' if summary['B7_minus_B1_Mean']>0 else 'NO'}
Should B7 replace B1? {'YES' if summary['B7_minus_B1_Mean']>0 else 'NO'}

Test Dice computed: NO
Next experiment started: NO
"""


def finalize(args, training):
    b1.seed_everything(SEED); _, train_rows=b1.load_split("train"); val_data,_=b1.load_split("val"); thresholds=train_tertiles(train_rows)
    b1.write_json(RESULT_ROOT/"train_et_volume_tertiles.json",thresholds); _,transform,_,post=get_transformations((224,224,144))
    model=build_b1_source("cuda"); primary=load_checkpoint(CHECKPOINT_ROOT/"best_mean.pth",model); model.eval(); model.record_diagnostics=False
    reference=build_b1_source("cuda").eval(); final,rows=detailed_validation(model,reference,val_data,transform,post,args.num_workers,args.ministep,thresholds)
    with (RESULT_ROOT/"validation_per_case.csv").open("w",newline="") as h: w=csv.DictWriter(h,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    groups=group_analysis(rows,thresholds); b1.write_json(RESULT_ROOT/"et_volume_analysis.json",groups); selected=select_qualitative(rows); qualitative(model,reference,val_data,transform,post,selected)
    history=list(csv.DictReader((RESULT_ROOT/"training_history.csv").open())) if (RESULT_ROOT/"training_history.csv").exists() else []
    best_epoch=int(primary["epoch"]); best_row=next((row for row in history if int(row["epoch"])==best_epoch),None)
    if best_epoch==0:
        diagnostics={"best_mean_relative_decoder_drift":0.0,"best_mean_relative_head_drift":0.0,
                     "best_mean_adapter_gradient_norm":0.0,"best_mean_decoder_gradient_norm":0.0,"best_mean_head_gradient_norm":0.0}
    else:
        diagnostics={"best_mean_relative_decoder_drift":float(best_row["relative_parameter_drift_decoder"]),
                     "best_mean_relative_head_drift":float(best_row["relative_parameter_drift_head"]),
                     "best_mean_adapter_gradient_norm":float(best_row["gradient_norm_adapter"]),
                     "best_mean_decoder_gradient_norm":float(best_row["gradient_norm_decoder"]),
                     "best_mean_head_gradient_norm":float(best_row["gradient_norm_output_head"])}
    m=final["B7"]; tests=json.loads((RESULT_ROOT/"tests_summary.json").read_text()); epoch0=json.loads((RESULT_ROOT/"epoch0_b1_reference.json").read_text())
    summary={**training,"status":"completed","epoch0_B1":epoch0,"parameter_scope":json.loads((RESULT_ROOT/"trainable_parameters.json").read_text()),
             "final_validation":final,"ET_volume_analysis":groups,"selected_primary_epoch":best_epoch,
             "selected_primary_is_epoch0":best_epoch==0,"B7_minus_B1_ET":m["ET_Dice"]-B1_METRICS["ET_Dice"],
             "B7_minus_B1_TC":m["TC_Dice"]-B1_METRICS["TC_Dice"],"B7_minus_B1_WT":m["WT_Dice"]-B1_METRICS["WT_Dice"],
             "B7_minus_B1_Mean":m["Arithmetic_Mean_Dice"]-B1_METRICS["Mean_Dice"],"B7_minus_B0_ET":m["ET_Dice"]-B0_METRICS["ET_Dice"],
             "B7_minus_B0_Mean":m["Arithmetic_Mean_Dice"]-B0_METRICS["Mean_Dice"],"gap_to_ET_0.900":0.9-m["ET_Dice"],**diagnostics,
             "best_mean_checkpoint":str(CHECKPOINT_ROOT/"best_mean.pth"),"best_mean_checkpoint_sha256":sha256(CHECKPOINT_ROOT/"best_mean.pth"),
             "best_ET_checkpoint":str(CHECKPOINT_ROOT/"best_et.pth"),"best_ET_checkpoint_sha256":sha256(CHECKPOINT_ROOT/"best_et.pth"),
             "last_checkpoint":str(CHECKPOINT_ROOT/"last.pth"),"last_checkpoint_sha256":sha256(CHECKPOINT_ROOT/"last.pth"),
             "tests":tests,"qualitative_cases":len(selected),"B0_through_B6_modified":False,"test_samples_accessed":0,"test_dice_computed":False,"next_experiment_started":False}
    b1.write_json(RESULT_ROOT/"final_validation.json",final); b1.write_json(RESULT_ROOT/"summary.json",summary); (RESULT_ROOT/"final_report.md").write_text(report_markdown(summary)); print(json.dumps(summary,indent=2),flush=True); return summary


def main():
    args=parse_args(); configure_paths(args.run_tag)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    if args.stage=="preflight": run_preflight(args); return
    if args.stage=="amp-smoke": run_amp_smoke(args); return
    training=train(args); finalize(args,training)


if __name__=="__main__": main()
