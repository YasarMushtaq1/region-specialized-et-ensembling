"""Training-only hyperparameter controls for the frozen B9 architecture."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from monai.data import decollate_batch
from monai.metrics import DiceMetric

from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b7_finetune import arithmetic_mean
from src.proposed.b9_regional_et import (
    B9RegionalET, configure_b9_trainable_scope, set_b9_train_mode,
)

PROJECT = Path(__file__).resolve().parents[2]
INNER_MANIFEST = PROJECT / "data/splits/b9_hpo_inner_split.csv"
INNER_STATS = PROJECT / "data/splits/b9_hpo_inner_split_stats.json"
INNER_SHA256 = "7fbeb5eb16217118929529a52974a30ed7ac36dcd1d6c36739f5b228ef5cec7d"
ARCHITECTURE_SOURCE = PROJECT / "src/proposed/b9_regional_et.py"


@dataclass(frozen=True)
class TrainingConfig:
    run_name: str
    optimizer: str
    scheduler: str
    regional_lr: float
    lr_ratio: int
    weight_decay: float
    warmup_epochs: int
    poly_power: float | None
    gradient_clip: float | None
    max_epochs: int
    min_epochs: int
    patience: int
    seed: int = 3

    @property
    def b7_lr(self) -> float:
        return self.regional_lr / self.lr_ratio


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def architecture_hash() -> str:
    return sha256(ARCHITECTURE_SOURCE)


def state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode()); digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_inner_split() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    if sha256(INNER_MANIFEST) != INNER_SHA256: raise RuntimeError("B9-HPO inner manifest changed")
    stats = json.loads(INNER_STATS.read_text())
    if stats["patient_group_overlap"] != 0 or not stats["all_rows_from_original_train"]:
        raise RuntimeError("Invalid B9-HPO inner split integrity")
    with INNER_MANIFEST.open(newline="", encoding="utf-8") as handle: rows = list(csv.DictReader(handle))
    if len(rows) != 792 or any(row["split"] != "train" for row in rows):
        raise RuntimeError("HPO data escaped the original TRAIN partition")
    groups = {split: {row["patient_group_id"] for row in rows if row["hpo_split"] == split}
              for split in ("hpo_train", "hpo_val")}
    if groups["hpo_train"] & groups["hpo_val"]: raise RuntimeError("HPO patient leakage")
    def data(split: str) -> list[dict[str, Any]]:
        return [{"image": [b1.resolve(row[column]) for column in b1.MODALITIES],
                 "label": b1.resolve(row["seg_path"]), "subject": row["scan_id"]}
                for row in rows if row["hpo_split"] == split]
    categories = {row["scan_id"]: row["et_category"] for row in rows if row["hpo_split"] == "hpo_val"}
    return data("hpo_train"), data("hpo_val"), categories


def lr_multiplier(epoch: int, max_epochs: int, warmup_epochs: int, scheduler: str,
                  poly_power: float | None = None) -> float:
    if not 1 <= epoch <= max_epochs: raise ValueError("epoch outside scheduler range")
    if warmup_epochs < 0 or warmup_epochs >= max_epochs: raise ValueError("invalid warm-up")
    if warmup_epochs and epoch <= warmup_epochs: return epoch / warmup_epochs
    first_decay_epoch = warmup_epochs + 1
    denominator = max(1, max_epochs - first_decay_epoch)
    progress = min(1.0, max(0.0, (epoch - first_decay_epoch) / denominator))
    if scheduler == "cosine": return 0.5 * (1.0 + math.cos(math.pi * progress))
    if scheduler == "polynomial":
        if poly_power is None: raise ValueError("polynomial scheduler requires power")
        return (1.0 - progress) ** poly_power
    raise ValueError(f"Unsupported scheduler: {scheduler}")


def set_epoch_lrs(optimizer: torch.optim.Optimizer, config: TrainingConfig, epoch: int) -> float:
    multiplier = lr_multiplier(epoch, config.max_epochs, config.warmup_epochs,
                               config.scheduler, config.poly_power)
    optimizer.param_groups[0]["lr"] = config.regional_lr * multiplier
    optimizer.param_groups[1]["lr"] = config.b7_lr * multiplier
    if optimizer.param_groups[1]["lr"] and abs(
        optimizer.param_groups[0]["lr"] / optimizer.param_groups[1]["lr"] - config.lr_ratio
    ) > 1e-9: raise RuntimeError("HPO LR ratio changed")
    return multiplier


def create_optimizer(model: B9RegionalET, config: TrainingConfig) -> torch.optim.Optimizer:
    configure_b9_trainable_scope(model)
    group_a = list(model.regional_et.parameters())
    group_b = [parameter for name, parameter in model.named_parameters()
               if parameter.requires_grad and not name.startswith("regional_et.")]
    ids_a, ids_b = {id(parameter) for parameter in group_a}, {id(parameter) for parameter in group_b}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if ids_a & ids_b or ids_a | ids_b != trainable: raise RuntimeError("HPO optimizer group integrity failure")
    optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}.get(config.optimizer)
    if optimizer_class is None: raise ValueError(f"Unsupported optimizer {config.optimizer}")
    return optimizer_class([
        {"params": group_a, "lr": config.regional_lr, "name": "new_regional_et"},
        {"params": group_b, "lr": config.b7_lr, "name": "existing_b7"},
    ], weight_decay=config.weight_decay)


def fresh_model(seed: int, device: str = "cuda") -> tuple[B9RegionalET, str]:
    b1.seed_everything(seed)
    model = b9.build_b7_source(device); configure_b9_trainable_scope(model)
    return model, state_hash(model)


def finish_amp_step(model, optimizer, scaler, gradient_clip, consecutive=0):
    scale_before = float(scaler.get_scale()); scaler.unscale_(optimizer)
    gradients_finite = all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                           for group in optimizer.param_groups for parameter in group["params"])
    unclipped_norm = None
    if gradients_finite and gradient_clip is not None:
        unclipped_norm = float(torch.nn.utils.clip_grad_norm_(
            [parameter for group in optimizer.param_groups for parameter in group["params"]], gradient_clip))
    scaler.step(optimizer); scaler.update(); scale_after = float(scaler.get_scale())
    overflow = not gradients_finite; skipped = overflow and scale_after < scale_before
    next_consecutive = consecutive + 1 if overflow else 0
    if overflow and not skipped: raise RuntimeError("GradScaler failed to skip HPO overflow")
    if next_consecutive >= 8: raise RuntimeError("Eight consecutive HPO AMP overflows")
    if not b1.parameters_are_finite(model) or not b1.optimizer_state_is_finite(optimizer):
        raise RuntimeError("Non-finite HPO scientific state")
    return {"amp_overflow": overflow, "optimizer_step_skipped": skipped,
            "scale_before": scale_before, "scale_after": scale_after,
            "consecutive_overflows": next_consecutive, "unclipped_gradient_norm": unclipped_norm}


def validate(model, val_data, categories, transform, post, criterion, workers, ministep):
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    loss_sum = tp = fp = fn = count = 0; grouped: dict[str, list[float]] = {key: [] for key in ("small", "medium", "large", "empty")}
    model.eval(); boundaries = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.no_grad():
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(val_data, transform, boundaries[chunk], boundaries[chunk + 1], workers, False)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); subject = batch["subject"][0]
                logits = inference(image, "cuda", model); loss_sum += float(criterion(logits, target))
                prediction = [post(item) for item in decollate_batch(logits)]; metric(y_pred=prediction, y=target)
                pred_et, truth = prediction[0][0].bool(), target[0, 0].bool()
                tp += int((pred_et & truth).sum()); fp += int((pred_et & ~truth).sum()); fn += int((~pred_et & truth).sum())
                grouped[categories[subject]].append(b1.binary_dice(pred_et.cpu(), truth.cpu())); count += 1
    values = [float(value) for value in metric.aggregate()]; metric.reset()
    group_means = {f"{key}_ET_Dice": float(np.mean([value for value in grouped[key] if np.isfinite(value)]))
                   if any(np.isfinite(value) for value in grouped[key]) else float("nan") for key in grouped}
    return {"validation_loss": loss_sum / count, "ET_Dice": values[0], "TC_Dice": values[1], "WT_Dice": values[2],
            "Arithmetic_Mean_Dice": arithmetic_mean(*values), "ET_precision": tp / (tp + fp), "ET_recall": tp / (tp + fn),
            **group_means, "validation_scans": count, "official_validation_scans_accessed": 0,
            "test_samples_accessed": 0}


def save_checkpoint(path, model, optimizer, scaler, epoch, metrics, config, initial_hash, consecutive,
                    official_validation_scans=0):
    payload = {"format": "LETR-Seg-B9-HPO-v1", "epoch": epoch, "model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(), "grad_scaler_state_dict": scaler.state_dict(),
               "metrics": metrics, "config": asdict(config), "architecture_sha256": architecture_hash(),
               "initial_state_sha256": initial_hash, "B7_source_sha256": b9.B7_SHA256,
               "inner_split_sha256": INNER_SHA256, "consecutive_amp_overflows": consecutive,
               "official_validation_scans_accessed": official_validation_scans, "test_samples_accessed": 0}
    temporary = path.with_suffix(path.suffix + ".tmp"); torch.save(payload, temporary); temporary.replace(path)


def append_history(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row));
        if not exists: writer.writeheader()
        writer.writerow(row)


def train_run(config: TrainingConfig, run_dir: Path, train_data, val_data, categories,
              workers=4, ministep=24, epoch0_metrics=None,
              prune_callback: Callable[[int, dict[str, float]], bool] | None = None,
              official_validation_scans: int = 0) -> dict[str, Any]:
    if run_dir.exists(): raise RuntimeError(f"Refusing to overwrite isolated HPO run {run_dir}")
    run_dir.mkdir(parents=True); (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    history_path, console_path = run_dir / "training_history.csv", run_dir / "console.log"
    def emit(message: str) -> None:
        print(message, flush=True)
        with console_path.open("a") as handle: handle.write(message + "\n")
    train_transform, eval_transform, _, post = get_transformations((224, 224, 144)); criterion = b1.loss_function()
    model, initial_hash = fresh_model(config.seed); optimizer = create_optimizer(model, config); scaler = torch.amp.GradScaler("cuda")
    if epoch0_metrics is None: epoch0_metrics = validate(model, val_data, categories, eval_transform, post, criterion, workers, ministep)
    best, best_epoch = dict(epoch0_metrics), 0
    save_checkpoint(run_dir / "best.pth", model, optimizer, scaler, 0, best, config, initial_hash, 0,
                    official_validation_scans)
    total_overflows = total_skips = consecutive = 0; times = []; pruned = False; stopped_by = "maximum_epochs"
    emit(f"start run={config.run_name} seed={config.seed} initial_state={initial_hash} epoch0_ET={best['ET_Dice']:.8f} epoch0_mean={best['Arithmetic_Mean_Dice']:.8f}")
    for epoch in range(1, config.max_epochs + 1):
        began = time.perf_counter(); multiplier = set_epoch_lrs(optimizer, config, epoch); set_b9_train_mode(model)
        torch.cuda.reset_peak_memory_stats(); loss_sum = steps = overflows = skips = 0
        boundaries = np.linspace(0, len(train_data), ministep).astype(int)
        for chunk in range(len(boundaries) - 1):
            loader = b1.make_loader(train_data, train_transform, boundaries[chunk], boundaries[chunk + 1], workers, True)
            for batch in loader:
                image, target = batch["image"].cuda(), batch["label"].cuda(); optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"): loss = criterion(model(image), target)
                if not torch.isfinite(loss): raise RuntimeError("Non-finite HPO loss")
                scaler.scale(loss).backward()
                if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
                    raise RuntimeError("HPO gradient reached frozen architecture")
                amp = finish_amp_step(model, optimizer, scaler, config.gradient_clip, consecutive); consecutive = amp["consecutive_overflows"]
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"]); loss_sum += float(loss); steps += 1
        if steps != len(train_data): raise RuntimeError(f"HPO exposure mismatch {steps} != {len(train_data)}")
        metrics = validate(model, val_data, categories, eval_transform, post, criterion, workers, ministep)
        improved = metrics["Arithmetic_Mean_Dice"] > best["Arithmetic_Mean_Dice"]
        if improved:
            best, best_epoch = dict(metrics), epoch
            save_checkpoint(run_dir / "best.pth", model, optimizer, scaler, epoch, best, config, initial_hash,
                            consecutive, official_validation_scans)
        seconds = time.perf_counter() - began; times.append(seconds); total_overflows += overflows; total_skips += skips
        row = {"epoch": epoch, "train_loss": loss_sum / steps, "ET": metrics["ET_Dice"], "TC": metrics["TC_Dice"],
               "WT": metrics["WT_Dice"], "Mean": metrics["Arithmetic_Mean_Dice"], "Small_ET": metrics["small_ET_Dice"],
               "Medium_ET": metrics["medium_ET_Dice"], "Large_ET": metrics["large_ET_Dice"],
               "precision": metrics["ET_precision"], "recall": metrics["ET_recall"],
               "regional_lr": optimizer.param_groups[0]["lr"], "B7_lr": optimizer.param_groups[1]["lr"],
               "lr_multiplier": multiplier, "amp_scale": float(scaler.get_scale()), "overflows": overflows,
               "skipped_steps": skips, "epoch_seconds": seconds, "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(), "best_epoch": best_epoch}
        append_history(history_path, row)
        emit(f"epoch={epoch} ET={metrics['ET_Dice']:.8f} TC={metrics['TC_Dice']:.8f} WT={metrics['WT_Dice']:.8f} mean={metrics['Arithmetic_Mean_Dice']:.8f} small={metrics['small_ET_Dice']:.8f} best_epoch={best_epoch} seconds={seconds:.1f}")
        if epoch >= config.min_epochs and prune_callback is not None and prune_callback(epoch, metrics):
            pruned = True; stopped_by = "optuna_pruner"; break
        if epoch >= config.min_epochs and epoch - best_epoch >= config.patience:
            stopped_by = "early_stopping"; break
    feasibility_reference = None
    summary = {"run_name": config.run_name, "seed": config.seed, "optimizer": config.optimizer,
               "scheduler": config.scheduler, "regional_lr": config.regional_lr, "B7_lr": config.b7_lr,
               "lr_ratio": config.lr_ratio, "weight_decay": config.weight_decay,
               "warmup_epochs": config.warmup_epochs, "poly_power": config.poly_power,
               "gradient_clip": config.gradient_clip, "best_epoch": best_epoch,
               "ET": best["ET_Dice"], "TC": best["TC_Dice"], "WT": best["WT_Dice"],
               "Mean": best["Arithmetic_Mean_Dice"], "Small_ET": best["small_ET_Dice"],
               "Medium_ET": best["medium_ET_Dice"], "Large_ET": best["large_ET_Dice"],
               "precision": best["ET_precision"], "recall": best["ET_recall"],
               "pruned": pruned, "stopped_by": stopped_by, "epochs_completed": epoch,
               "initial_state_sha256": initial_hash, "architecture_sha256": architecture_hash(),
               "inner_split_sha256": INNER_SHA256, "amp_overflow_steps": total_overflows,
               "optimizer_steps_skipped": total_skips, "training_time_seconds": float(sum(times)),
               "epoch0_metrics": epoch0_metrics,
               "official_validation_scans_accessed": official_validation_scans, "test_samples_accessed": 0}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    emit(f"finished stopped_by={stopped_by} best_epoch={best_epoch} ET={summary['ET']:.8f} mean={summary['Mean']:.8f}")
    del model, optimizer, scaler; gc.collect(); torch.cuda.empty_cache()
    return summary


def gpu_cleanup_report() -> dict[str, int]:
    gc.collect(); torch.cuda.empty_cache()
    return {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}
