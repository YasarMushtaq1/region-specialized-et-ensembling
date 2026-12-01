"""Implement and train B10: ET-only CSDF refinement initialized from B9*."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b9_hpo import finish_amp_step, lr_multiplier
from src.proposed.b10_csdf import (
    B10CSDFET, CSDF_LR, EXISTING_ET_LR, WEIGHT_DECAY, configure_b10_trainable_scope,
    create_b10_optimizer, parameter_accounting, parameter_manifest, set_b10_train_mode,
)

RESULT_ROOT = PROJECT / "results/proposed_method/b10_csdf_et/run_001"
CHECKPOINT_ROOT = PROJECT / "checkpoints/proposed_method/b10_csdf_et/run_001"
B9STAR_CHECKPOINT = PROJECT / "results/proposed_method/b9_hpo/b9_hpo_final/best.pth"
B9STAR_SUMMARY = PROJECT / "results/proposed_method/b9_hpo/final_b9star_summary.json"
ARCHIVE_CHECKPOINT = PROJECT / "checkpoints/frozen_champions/b9star/best.pth"
ARCHIVE_SUMMARY = PROJECT / "checkpoints/frozen_champions/b9star/final_b9star_summary.json"
B9STAR_CHECKPOINT_SHA = "c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253"
B9STAR_SUMMARY_SHA = "82c89b06419734addc90d0e64c39db2da48be875a597fb064a94aa24edd709f1"
SPLIT_SHA = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
B9 = {"ET": 0.895500123500824, "TC": 0.9215636253356934, "WT": 0.9217754602432251,
      "Mean": 0.9129464030265808, "Small_ET": 0.8426420621869674}
MEAN_FLOOR = B9["Mean"] - 0.0005
MAX_EPOCHS, PATIENCE, SEED = 100, 10, 3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "dry-run", "full"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def emit(message: str) -> None:
    print(message, flush=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    with (RESULT_ROOT / "console.log").open("a") as handle:
        handle.write(message + "\n")


def verify_sources() -> dict[str, Any]:
    expected = {B9STAR_CHECKPOINT: B9STAR_CHECKPOINT_SHA, B9STAR_SUMMARY: B9STAR_SUMMARY_SHA}
    for path, digest in expected.items():
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"Frozen B9* artifact missing or changed: {path}")
    ARCHIVE_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE_CHECKPOINT.exists(): shutil.copy2(B9STAR_CHECKPOINT, ARCHIVE_CHECKPOINT)
    if not ARCHIVE_SUMMARY.exists(): shutil.copy2(B9STAR_SUMMARY, ARCHIVE_SUMMARY)
    if sha256(ARCHIVE_CHECKPOINT) != B9STAR_CHECKPOINT_SHA or sha256(ARCHIVE_SUMMARY) != B9STAR_SUMMARY_SHA:
        raise RuntimeError("B9* archive hashes do not match immutable sources")
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    overlap = metadata["patient_overlap"]
    if metadata["split_mapping_sha256"] != SPLIT_SHA or any(overlap.values()):
        raise RuntimeError("Frozen split integrity failure")
    return {"checkpoint_path": str(B9STAR_CHECKPOINT), "checkpoint_sha256": B9STAR_CHECKPOINT_SHA,
            "summary_path": str(B9STAR_SUMMARY), "summary_sha256": B9STAR_SUMMARY_SHA,
            "archive_checkpoint_path": str(ARCHIVE_CHECKPOINT), "archive_checkpoint_sha256": sha256(ARCHIVE_CHECKPOINT),
            "archive_summary_path": str(ARCHIVE_SUMMARY), "archive_summary_sha256": sha256(ARCHIVE_SUMMARY),
            "unchanged": True, "test_scans_accessed": 0}


def load_b9star(device: str = "cuda"):
    model = b9.build_b7_source(device)
    payload = torch.load(B9STAR_CHECKPOINT, map_location="cpu", weights_only=False)
    if payload.get("format") != "LETR-Seg-B9-HPO-v1" or payload.get("epoch") != 61:
        raise RuntimeError("Unexpected B9* checkpoint identity")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model


def load_b10(device: str = "cuda") -> B10CSDFET:
    b1.seed_everything(SEED)
    model = B10CSDFET(load_b9star(device)).to(device)
    configure_b10_trainable_scope(model)
    return model


def git_state() -> dict[str, Any]:
    def command(*args):
        return subprocess.run(args, cwd=PROJECT, text=True, capture_output=True, check=False).stdout.strip()
    return {"branch": command("git", "branch", "--show-current"), "commit": command("git", "rev-parse", "HEAD") or None,
            "status_porcelain": command("git", "status", "--short"), "diff_stat": command("git", "diff", "--stat")}


def preflight() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True); CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    integrity = verify_sources(); write_json(RESULT_ROOT / "b9star_integrity_before.json", integrity)
    split = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    config = {"experiment": "B10 — ET-Specific Cross-Scale Dual Fusion Refinement", "seed": SEED,
              "train_scans": 792, "validation_scans": 204, "test_scans_accessed": 0,
              "crop": [224, 224, 144], "validation": "full resolution 240x240x155; established sliding-window inference",
              "modalities": ["t1c", "t1n", "t2f", "t2w"], "labels": {"ET": [3], "TC": [1, 3], "WT": [1, 2, 3]},
              "optimizer": "AdamW", "new_csdf_lr": CSDF_LR, "existing_b9_regional_et_lr": EXISTING_ET_LR,
              "weight_decay": WEIGHT_DECAY, "scheduler": "cosine", "warmup": 0, "gradient_clip": 1.0,
              "amp": True, "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE,
              "loss": "MONAI DiceLoss(sigmoid=True,squared_pred=True,smooth_nr=0,smooth_dr=1e-5)",
              "selection": "maximize ET among Mean>=0.9124464030265808; ET tie 0.0002 then Mean, Small_ET, earlier epoch",
              "paper_doi": "10.1038/s41598-025-31937-8", "split_mapping_sha256": split["split_mapping_sha256"]}
    write_json(RESULT_ROOT / "config.json", config)
    write_json(RESULT_ROOT / "environment.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
               "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    provenance = {"paper": {"citation": "Jin et al., SwinCLNet, Scientific Reports (2026)",
                  "doi": "10.1038/s41598-025-31937-8", "url": "https://www.nature.com/articles/s41598-025-31937-8"},
                  "B9star": integrity, "frozen_hyperparameters_source": str(PROJECT / "results/proposed_method/b9_hpo/frozen_hyperparameters.json"),
                  "git": git_state(), "test_scans_accessed": 0}
    write_json(RESULT_ROOT / "provenance.json", provenance)
    model = load_b10("cpu"); accounting = parameter_accounting(model)
    write_json(RESULT_ROOT / "trainable_parameter_manifest.json", {"accounting": accounting, "parameters": parameter_manifest(model)})
    del model
    emit(f"preflight=PASS B9star_sha={B9STAR_CHECKPOINT_SHA} train={split['scan_counts']['train']} val={split['scan_counts']['val']} test_access=0")
    emit("parameters=" + json.dumps(accounting, sort_keys=True))


def categories() -> dict[str, str]:
    path = PROJECT / "results/proposed_method/b9_regional_et/run_001/validation_per_case.csv"
    with path.open(newline="") as handle:
        return {row["case_ID"]: row["ET_volume_group"] for row in csv.DictReader(handle)}


def validation(model, val_data, transform, post, criterion, workers, ministep):
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    grouped = {key: [] for key in ("small", "medium", "large", "empty")}; loss_sum = count = 0
    model.eval(); boundaries = np.linspace(0, len(val_data), ministep).astype(int); cats = categories()
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); subject = batch["subject"][0]
                logits = inference(image, "cuda", model); loss_sum += float(criterion(logits, target))
                prediction = [post(item) for item in decollate_batch(logits)]; metric(y_pred=prediction, y=target)
                grouped[cats[subject]].append(b1.binary_dice(prediction[0][0].cpu().bool(), target[0, 0].cpu().bool())); count += 1
    values = [float(value) for value in metric.aggregate()]; metric.reset()
    result = {"validation_loss": loss_sum / count, "ET": values[0], "TC": values[1], "WT": values[2],
              "Mean": float(np.mean(values)), "validation_scans": count, "test_scans_accessed": 0}
    for key, values_ in grouped.items():
        finite = [x for x in values_ if np.isfinite(x)]; result[f"{key}_ET"] = float(np.mean(finite)) if finite else float("nan")
    return result


def baseline_preservation(model, image) -> dict[str, float]:
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda"):
        b9_logits = model.b9star(image); b10_logits = model(image)
    differences = {name: float((b10_logits[:, index] - b9_logits[:, index]).abs().max())
                   for index, name in enumerate(("ET", "TC", "WT"))}
    if max(differences.values()) > 1e-6:
        raise RuntimeError(f"gamma=0 failed baseline preservation: {differences}")
    if not torch.equal(b10_logits > 0, b9_logits > 0): raise RuntimeError("epoch-0 masks differ")
    return differences


def dry_run(args) -> None:
    verify_sources(); b1.seed_everything(SEED); model = load_b10(); optimizer = create_b10_optimizer(model)
    scaler = torch.amp.GradScaler("cuda"); criterion = b1.loss_function(); train_transform, eval_transform, _, post = get_transformations((224, 224, 144))
    train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    loader = b1.make_loader(train_data, train_transform, 0, 1, args.num_workers, True); batch = next(iter(loader))
    image, target = batch["image"].cuda(), batch["label"].cuda(); differences = baseline_preservation(model, image)
    set_b10_train_mode(model); optimizer.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
    scaler.scale(loss).backward(); amp = finish_amp_step(model, optimizer, scaler, 1.0)
    multiplier = lr_multiplier(1, MAX_EPOCHS, 0, "cosine")
    for base, group in zip((CSDF_LR, EXISTING_ET_LR), optimizer.param_groups): group["lr"] = base * multiplier
    temporary = Path("/tmp/b10_dry_run_checkpoint.pth")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": 1}, temporary)
    restored = load_b10(); restored_optimizer = create_b10_optimizer(restored); payload = torch.load(temporary, weights_only=False)
    restored.load_state_dict(payload["model"]); restored_optimizer.load_state_dict(payload["optimizer"]); temporary.unlink()
    val_loader = b1.make_loader(val_data, eval_transform, 0, 1, args.num_workers, False); val_batch = next(iter(val_loader))
    with torch.no_grad(): output = inference(val_batch["image"].cuda(), "cuda", restored)
    if not torch.isfinite(output).all() or output.shape[1] != 3: raise RuntimeError("Dry-run validation failed")
    after = verify_sources(); report = {"status": "PASS", "loss": float(loss), "baseline_max_abs_difference": differences,
              "amp": amp, "scheduler_multiplier": multiplier, "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
              "checkpoint_reload": True, "source_hashes_unchanged": after["unchanged"], "test_scans_accessed": 0}
    write_json(RESULT_ROOT / "dry_run.json", report); emit("dry_run=PASS " + json.dumps(report, sort_keys=True))


def save_checkpoint(path, model, optimizer, scaler, epoch, metrics, best_et_epoch, best_mean_epoch, consecutive):
    payload = {"format": "LETR-Seg-B10-CSDF-v1", "epoch": epoch, "model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(), "grad_scaler_state_dict": scaler.state_dict(),
               "metrics": metrics, "best_et_epoch": best_et_epoch, "best_mean_epoch": best_mean_epoch,
               "consecutive_amp_overflows": consecutive, "B9star_checkpoint_sha256": B9STAR_CHECKPOINT_SHA,
               "split_mapping_sha256": SPLIT_SHA, "test_scans_accessed": 0}
    temporary = path.with_suffix(path.suffix + ".tmp"); torch.save(payload, temporary); temporary.replace(path)


def append_csv(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)


def better_et(candidate, incumbent, candidate_epoch, incumbent_epoch) -> bool:
    if candidate["Mean"] < MEAN_FLOOR: return False
    if incumbent["Mean"] < MEAN_FLOOR: return True
    if candidate["ET"] > incumbent["ET"] + 0.0002: return True
    if abs(candidate["ET"] - incumbent["ET"]) <= 0.0002:
        if candidate["Mean"] > incumbent["Mean"]: return True
        if candidate["Mean"] == incumbent["Mean"] and candidate["small_ET"] > incumbent["small_ET"]: return True
        if (candidate["Mean"] == incumbent["Mean"] and candidate["small_ET"] == incumbent["small_ET"]
                and candidate_epoch < incumbent_epoch): return True
    return False


def train(args) -> dict[str, Any]:
    if not (RESULT_ROOT / "dry_run.json").exists(): raise RuntimeError("Successful dry-run is required")
    if (RESULT_ROOT / "epoch_metrics.csv").exists() and args.resume_from is None:
        raise RuntimeError("Refusing to overwrite existing B10 history; pass --resume-from explicitly")
    before = verify_sources(); b1.seed_everything(SEED)
    train_transform, eval_transform, _, post = get_transformations((224, 224, 144)); criterion = b1.loss_function()
    train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    if len(train_data) != 792 or len(val_data) != 204: raise RuntimeError("B10 split count mismatch")
    model = load_b10(); optimizer = create_b10_optimizer(model); scaler = torch.amp.GradScaler("cuda")
    epoch0 = validation(model, val_data, eval_transform, post, criterion, args.num_workers, args.ministep)
    epoch0_delta = {key: epoch0[key] - B9[key] for key in ("ET", "TC", "WT", "Mean")}
    if max(abs(value) for value in epoch0_delta.values()) > 1e-4:
        raise RuntimeError(f"Material epoch-0 discrepancy from B9*: {epoch0_delta}")
    write_json(RESULT_ROOT / "epoch0_validation.json", {**epoch0, "delta_vs_B9star": epoch0_delta})
    best_et = dict(epoch0); best_mean = dict(epoch0); best_et_epoch = best_mean_epoch = 0
    start_epoch = 1; consecutive = total_overflows = total_skips = 0; elapsed = []; last_improvement = 0
    save_checkpoint(CHECKPOINT_ROOT / "best_et.pth", model, optimizer, scaler, 0, epoch0, 0, 0, 0)
    save_checkpoint(CHECKPOINT_ROOT / "best_mean.pth", model, optimizer, scaler, 0, epoch0, 0, 0, 0)
    if args.resume_from:
        payload = torch.load(args.resume_from, map_location="cpu", weights_only=False); model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"]); scaler.load_state_dict(payload["grad_scaler_state_dict"])
        start_epoch = int(payload["epoch"]) + 1; consecutive = int(payload.get("consecutive_amp_overflows", 0))
    emit(f"B10 start epoch0 ET={epoch0['ET']:.8f} TC={epoch0['TC']:.8f} WT={epoch0['WT']:.8f} mean={epoch0['Mean']:.8f} small={epoch0['small_ET']:.8f}")
    stopped_by = "maximum_epochs"; epoch = start_epoch - 1
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        began = time.perf_counter(); multiplier = lr_multiplier(epoch, MAX_EPOCHS, 0, "cosine")
        for base, group in zip((CSDF_LR, EXISTING_ET_LR), optimizer.param_groups): group["lr"] = base * multiplier
        set_b10_train_mode(model); torch.cuda.reset_peak_memory_stats(); loss_sum = steps = overflows = skips = 0; grad_norms = []
        boundaries = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(train_data, train_transform, boundaries[chunk], boundaries[chunk + 1], args.num_workers, True)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
                if not torch.isfinite(loss): raise RuntimeError("Non-finite B10 loss")
                scaler.scale(loss).backward()
                if any(p.grad is not None for p in model.parameters() if not p.requires_grad): raise RuntimeError("Gradient reached frozen B9* parameter")
                amp = finish_amp_step(model, optimizer, scaler, 1.0, consecutive); consecutive = amp["consecutive_overflows"]
                if amp["unclipped_gradient_norm"] is not None: grad_norms.append(amp["unclipped_gradient_norm"])
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"]); loss_sum += float(loss); steps += 1
        if steps != 792: raise RuntimeError(f"Training exposure mismatch: {steps}")
        metrics = validation(model, val_data, eval_transform, post, criterion, args.num_workers, args.ministep)
        improved_et = better_et(metrics, best_et, epoch, best_et_epoch)
        if improved_et:
            best_et, best_et_epoch, last_improvement = dict(metrics), epoch, epoch
            save_checkpoint(CHECKPOINT_ROOT / "best_et.pth", model, optimizer, scaler, epoch, metrics, best_et_epoch, best_mean_epoch, consecutive)
        if metrics["Mean"] > best_mean["Mean"]:
            best_mean, best_mean_epoch = dict(metrics), epoch
            save_checkpoint(CHECKPOINT_ROOT / "best_mean.pth", model, optimizer, scaler, epoch, metrics, best_et_epoch, best_mean_epoch, consecutive)
        seconds = time.perf_counter() - began; elapsed.append(seconds); total_overflows += overflows; total_skips += skips
        row = {"epoch": epoch, "train_loss": loss_sum / steps, **metrics, "gamma_csdf": float(model.gamma_csdf.detach()),
               "tanh_gamma_csdf": float(torch.tanh(model.gamma_csdf.detach())), "new_csdf_lr": optimizer.param_groups[0]["lr"],
               "existing_b9_et_lr": optimizer.param_groups[1]["lr"], "gradient_norm": float(np.mean(grad_norms)) if grad_norms else float("nan"),
               "amp_overflows": overflows, "optimizer_steps_skipped": skips, "epoch_seconds": seconds,
               "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
               "best_epoch": best_et_epoch}
        append_csv(RESULT_ROOT / "epoch_metrics.csv", row)
        save_checkpoint(CHECKPOINT_ROOT / "last.pth", model, optimizer, scaler, epoch, metrics, best_et_epoch, best_mean_epoch, consecutive)
        emit(f"epoch={epoch} ET={metrics['ET']:.8f} TC={metrics['TC']:.8f} WT={metrics['WT']:.8f} mean={metrics['Mean']:.8f} small={metrics['small_ET']:.8f} gamma_csdf={float(model.gamma_csdf):.8f} best_epoch={best_et_epoch} seconds={seconds:.1f}")
        emit(f"lr_csdf={optimizer.param_groups[0]['lr']:.12g} lr_existing={optimizer.param_groups[1]['lr']:.12g} grad_norm={row['gradient_norm']:.6g} overflows={overflows} peak_vram={row['peak_reserved_vram_bytes']}")
        if epoch >= 15 and epoch - last_improvement >= PATIENCE:
            stopped_by = "early_stopping"; break
    after = verify_sources(); write_json(RESULT_ROOT / "b9star_integrity_after.json", after)
    summary = {"status": "completed", "best_epoch": best_et_epoch, "best_mean_epoch": best_mean_epoch,
               "stop_epoch": epoch, "stopped_by": stopped_by, "ET": best_et["ET"], "TC": best_et["TC"], "WT": best_et["WT"],
               "Mean": best_et["Mean"], "Small_ET": best_et["small_ET"], "Medium_ET": best_et["medium_ET"],
               "Large_ET": best_et["large_ET"], "B9star": B9, "delta_B10_minus_B9star": {key: best_et[key] - B9[key] for key in ("ET", "TC", "WT", "Mean")},
               "minimum_success": best_et["ET"] > B9["ET"] and best_et["Mean"] >= MEAN_FLOOR,
               "ET_improvement_at_least_0.002": best_et["ET"] - B9["ET"] >= 0.002, "ET_at_least_0.8975": best_et["ET"] >= 0.8975,
               "ET_at_least_0.9000": best_et["ET"] >= 0.9, "Mean_at_least_B9star": best_et["Mean"] >= B9["Mean"],
               "Small_ET_above_B9star": best_et["small_ET"] > B9["Small_ET"], "current_champion": "B10" if best_et["ET"] > B9["ET"] and best_et["Mean"] >= MEAN_FLOOR else "B9*",
               "training_time_seconds": float(sum(elapsed)), "amp_overflow_steps": total_overflows,
               "optimizer_steps_skipped": total_skips, "B9star_hash_unchanged": before == after, "test_scans_accessed": 0}
    write_json(RESULT_ROOT / "summary.json", summary); write_final_report(summary); emit("B10 COMPLETE " + json.dumps(summary, sort_keys=True))
    return summary


def write_final_report(summary):
    decision = "B10 replaces B9* as current champion." if summary["current_champion"] == "B10" else "B10 did not replace B9*. B9* remains the current champion."
    report = f"""# B10 — ET-Specific Cross-Scale Dual Fusion Refinement

## Source basis
Jin et al., *SwinCLNet*, Scientific Reports (2026), DOI 10.1038/s41598-025-31937-8. Paper-derived: trilinear alignment, 3x3x3 Conv3D, InstanceNorm, concatenation, fusion Conv3D, InstanceNorm, and LeakyReLU. Adapted: B9* ET-regional feature mapping and zero-gated ET residual. No W-MSA/SW-MSA or RLKA was added.

## B9* preservation
Original: `{B9STAR_CHECKPOINT}`  
SHA before/after: `{B9STAR_CHECKPOINT_SHA}` / `{B9STAR_CHECKPOINT_SHA}`  
Archive: `{ARCHIVE_CHECKPOINT}`  
B9* source was not modified.

## Architecture and training
`B9* regional 64@56 -> CSDF with 32@112 -> CSDF with T1ce-guided 16@224 -> 1-channel ET residual`; `ET=B9* ET+tanh(gamma)*delta`; TC/WT pass through exactly. AdamW; LR {CSDF_LR} / {EXISTING_ET_LR}; weight decay {WEIGHT_DECAY}; cosine; AMP; seed 3; Dice loss only.

| Model | ET | TC | WT | Mean | Small ET |
|---|---:|---:|---:|---:|---:|
| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 | — |
| B1 | 0.885171 | 0.911577 | 0.914963 | 0.903904 | — |
| B7 | 0.887019 | 0.918968 | 0.921281 | 0.909090 | — |
| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 | 0.833535 |
| B9* | {B9['ET']:.8f} | {B9['TC']:.8f} | {B9['WT']:.8f} | {B9['Mean']:.8f} | {B9['Small_ET']:.8f} |
| B10 | {summary['ET']:.8f} | {summary['TC']:.8f} | {summary['WT']:.8f} | {summary['Mean']:.8f} | {summary['Small_ET']:.8f} |

Best/stop epoch: {summary['best_epoch']} / {summary['stop_epoch']}; AMP overflows: {summary['amp_overflow_steps']}; test scans accessed: 0.

## Decision
{decision}

ET > B9*: {'yes' if summary['ET'] > B9['ET'] else 'no'}  
ET improvement >= 0.002: {'yes' if summary['ET_improvement_at_least_0.002'] else 'no'}  
ET >= 0.8975: {'yes' if summary['ET_at_least_0.8975'] else 'no'}  
ET >= 0.9000: {'yes' if summary['ET_at_least_0.9000'] else 'no'}  
Mean >= B9*: {'yes' if summary['Mean_at_least_B9star'] else 'no'}  
Small ET > B9*: {'yes' if summary['Small_ET_above_B9star'] else 'no'}  
Test scans accessed: 0
"""
    (RESULT_ROOT / "final_report.md").write_text(report)


def main():
    args = parse_args()
    if not torch.cuda.is_available() and args.stage != "preflight": raise RuntimeError("CUDA is required")
    if args.stage == "preflight": preflight()
    elif args.stage == "dry-run": dry_run(args)
    else:
        RESULT_ROOT.mkdir(parents=True, exist_ok=True)
        (RESULT_ROOT / "pid.txt").write_text(f"{os.getpid()}\n")
        train(args)


if __name__ == "__main__": main()
