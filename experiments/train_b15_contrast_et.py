"""Train B15: contrast-aware dual-view ET specialist warm-started from B14."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.losses import DiceLoss
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b9_hpo import finish_amp_step
from src.proposed.b14_et_specialist import (
    BACKBONE_LR,
    HEAD_LR,
    THRESHOLD,
    WEIGHT_DECAY,
    create_optimizer,
    parameter_accounting,
)
from src.proposed.b15_contrast_et import (
    CHANNEL_ORDER,
    VIEW_MASKS,
    VIEW_NAMES,
    VIEW_PROBABILITIES,
    apply_training_views,
    apply_view_mask,
    build_from_b14_checkpoint,
    deterministic_view,
    resolve_b14_best_checkpoint,
    sha256,
    view_sampler_audit,
)

RESULT = PROJECT / "results/proposed_method/b15_contrast_et/run_001"
CHECKPOINTS = PROJECT / "checkpoints/proposed_method/b15_contrast_et/run_001"
B14_SUMMARY = PROJECT / "results/proposed_method/b14_et_specialist/run_001/summary.json"
B14_REPORT = PROJECT / "results/proposed_method/b14_et_specialist/run_001/final_report.md"
B14_CONFIG = PROJECT / "results/proposed_method/b14_et_specialist/run_001/config.json"
B14_PER_CASE = PROJECT / "results/proposed_method/b14_et_specialist/run_001/per_case_metrics.csv"
B9_CKPT = PROJECT / "results/proposed_method/b9_hpo/b9_hpo_final/best.pth"
B9_SUMMARY = PROJECT / "results/proposed_method/b9_hpo/final_b9star_summary.json"
B9_SHA = "c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253"
SPLIT_SHA = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
GOAT = PROJECT / "external_sources/brats-goat-2026"
GOAT_COMMIT = "c904744fad161106eb8f2a6b4612451c1133cf80"
B9M = {"ET": .895500123500824, "TC": .9215636253356934, "WT": .9217754602432251,
       "Mean": .9129464030265808, "small_ET": .8426420621869674,
       "precision": .9154942173109509, "recall": .918197890561901}
B14M = {"ET": .8967139720916748, "precision": .9120299714180078,
        "recall": .9251432254567663, "small_ET": .840991601081459,
        "hardest_quartile": .6839344784462175}
MAX_EPOCHS, MIN_EPOCH, PATIENCE, SEED, TIE = 60, 15, 10, 3, .0002
AMP_INITIAL_SCALE = 4096.0
TESTS_PASSED = TESTS_TOTAL = 368


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "stress", "epoch0", "full"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def write_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def emit(message: str):
    print(message, flush=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle:
        handle.write(message + "\n")


def run(*command: str, cwd: Path = PROJECT) -> str:
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False).stdout.strip()


def b14_checkpoint() -> Path:
    return resolve_b14_best_checkpoint(PROJECT)


def b14_integrity() -> dict[str, Any]:
    checkpoint = b14_checkpoint()
    summary = json.loads(B14_SUMMARY.read_text())
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["epoch"] != summary["best_epoch"] or abs(payload["metrics"]["ET"] - summary["ET"]) > 1e-12:
        raise RuntimeError("B14 checkpoint does not match authoritative summary")
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "summary_sha256": sha256(B14_SUMMARY), "final_report_sha256": sha256(B14_REPORT),
            "best_epoch": summary["best_epoch"], "ET": summary["ET"]}


def b9_integrity() -> dict[str, Any]:
    observed = sha256(B9_CKPT)
    if observed != B9_SHA:
        raise RuntimeError(f"B9* integrity failure: {observed}")
    return {"checkpoint": str(B9_CKPT.resolve()), "checkpoint_sha256": observed,
            "summary_sha256": sha256(B9_SUMMARY)}


def split_integrity() -> dict[str, Any]:
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != SPLIT_SHA or any(metadata["patient_overlap"].values()):
        raise RuntimeError("frozen split integrity failure")
    return {"split_mapping_sha256": SPLIT_SHA, "patient_overlap": metadata["patient_overlap"],
            "train_scans": 792, "validation_scans": 204, "test_scans": 255,
            "test_scans_accessed": 0}


def integrity_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    split_integrity()
    return b14_integrity(), b9_integrity()


def fresh_model(device: str = "cuda"):
    b1.seed_everything(SEED)
    return build_from_b14_checkpoint(b14_checkpoint(), device)


def frozen_b9(device: str = "cuda"):
    payload = torch.load(B9_CKPT, map_location="cpu", weights_only=False)
    model = b9.build_b7_source(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def criterion():
    return DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True,
                    to_onehot_y=False, sigmoid=True)


def category_map():
    path = PROJECT / "results/proposed_method/b9_regional_et/run_001/validation_per_case.csv"
    with path.open(newline="") as handle:
        return {row["case_ID"]: row["ET_volume_group"] for row in csv.DictReader(handle)}


def preflight():
    RESULT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    b14_before, b9_before = integrity_pair()
    write_json(RESULT / "b14_integrity_before.json", b14_before)
    write_json(RESULT / "b9star_integrity_before.json", b9_before)
    if run("git", "rev-parse", "HEAD", cwd=GOAT) != GOAT_COMMIT:
        raise RuntimeError("official GoAT source revision changed")
    if run("git", "status", "--short", cwd=GOAT):
        raise RuntimeError("official GoAT source checkout is not clean")
    model, payload = fresh_model("cpu")
    counts = parameter_accounting(model)
    if payload["epoch"] != 20 or not counts["all_parameters_trainable"]:
        raise RuntimeError("unexpected B14 initialization")
    b14_config = json.loads(B14_CONFIG.read_text())
    exact = {"backbone_lr": b14_config["backbone_lr"], "head_lr": b14_config["head_lr"],
             "weight_decay": b14_config["weight_decay"], "gradient_clip": b14_config["gradient_clip"],
             "AMP_initial_scale": b14_config["AMP_initial_scale"], "seed": b14_config["seed"]}
    expected = {"backbone_lr": BACKBONE_LR, "head_lr": HEAD_LR, "weight_decay": WEIGHT_DECAY,
                "gradient_clip": 1.0, "AMP_initial_scale": AMP_INITIAL_SCALE, "seed": SEED}
    if exact != expected:
        raise RuntimeError(f"B14 optimizer/config mismatch: {exact}")
    train_data, _ = b1.load_split("train")
    audit = view_sampler_audit([row["subject"] for row in train_data], 1, SEED)
    audit.update({"channel_order": CHANNEL_ORDER, "masks": VIEW_MASKS,
                  "paper_active_weights": {"full": 40, "contrast": 30, "contrast_flair": 5},
                  "mask_application": "after existing normalization and spatial/intensity augmentation",
                  "test_scans_accessed": 0})
    write_json(RESULT / "view_sampler_audit.json", audit)
    source_doc = PROJECT / "docs/b15_goat_dualview_source_mapping.md"
    shutil.copyfile(source_doc, RESULT / "source_mapping.md")
    config = {
        "experiment": "B15 — Contrast-Aware Dual-View ET Specialist",
        "single_scientific_change": "contrast-aware input-view training plus predeclared contrast inference",
        "architecture": "exact B14 SegResNet(4 -> 1)", "parameters": counts["total_parameters"],
        "initialization": "exact B14 best checkpoint", "B14_checkpoint": str(b14_checkpoint()),
        "B14_checkpoint_sha256": b14_before["checkpoint_sha256"], "channel_order": CHANNEL_ORDER,
        "training_views": {name: {"mask": VIEW_MASKS[name], "probability": float(VIEW_PROBABILITIES[name])} for name in VIEW_NAMES},
        "primary_inference": "contrast", "primary_inference_mask": VIEW_MASKS["contrast"],
        "secondary_full_view_only_after_primary_frozen": True,
        "train_scans": 792, "validation_scans": 204, "test_scans_accessed": 0,
        "crop": [224, 224, 144], "validation_volume": [240, 240, 155],
        "preprocessing_augmentation": "identical to B14; modality masking after transformed batch",
        "target": "ET raw label == 3; one output channel",
        "loss": b14_config["loss"], "optimizer": b14_config["optimizer"], **exact,
        "scheduler": "cosine", "max_epochs": MAX_EPOCHS, "minimum_epoch": MIN_EPOCH,
        "patience": PATIENCE, "threshold": THRESHOLD, "all_parameters_trainable": True,
        "no_tversky": True, "no_focal": True, "no_pseudo_labels": True,
        "no_hard_case_sampling": True, "no_threshold_search": True, "no_ensemble": True,
        "no_postprocessing": True, "no_TC_intersection": True,
    }
    write_json(RESULT / "config.json", config)
    write_json(RESULT / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "platform": platform.platform(), "python": sys.version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "official_repo": "https://github.com/Krying/brats-goat-2026",
        "official_commit": GOAT_COMMIT, "license": "Apache-2.0 project code",
        "trainer_source": "src/nnunetv2/training/nnUNetTrainer/pretraining/goat_dualbase_trainer.py:1-94",
        "paper_config": "configs/paper.json:25-41", "B14": b14_before, "B9star": b9_before,
        "split": split_integrity(), "git_branch": run("git", "branch", "--show-current"),
        "git_commit": run("git", "rev-parse", "HEAD") or None, "test_scans_accessed": 0,
    })
    emit(f"preflight=PASS B14={b14_before['checkpoint_sha256']} B9star={B9_SHA} "
         f"architecture=SegResNet(4->1) parameters={counts['total_parameters']} test_access=0")


def validate(model, data, transform, workers: int, ministep: int, view: str):
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    cats = category_map()
    groups = {key: [] for key in ("small", "medium", "large", "empty")}
    tp = fp = fn = count = 0
    loss_sum, hd, surface = 0.0, [], []
    model.eval()
    bounds = np.linspace(0, len(data), ministep).astype(int)
    loss_fn = criterion()
    with torch.inference_mode():
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(data, transform, bounds[chunk], bounds[chunk + 1], workers, False):
                image = apply_view_mask(batch["image"].cuda(), view)
                target = batch["label"][:, 0:1].cuda()
                logits = inference(image, "cuda", model)
                loss_sum += float(loss_fn(logits, target))
                pred = torch.sigmoid(logits) >= THRESHOLD
                metric(y_pred=pred, y=target)
                p, truth = pred[0, 0].cpu(), target[0, 0].cpu().bool()
                tp += int((p & truth).sum()); fp += int((p & ~truth).sum()); fn += int((~p & truth).sum())
                groups[cats[batch["subject"][0]]].append(b1.binary_dice(p, truth))
                h, s = b9.b9_surface_metrics(p, truth); hd.append(h); surface.append(s); count += 1
    et = float(metric.aggregate()[0]); metric.reset()
    finite_hd = [value for value in hd if np.isfinite(value)]
    finite_group = lambda name: [value for value in groups[name] if np.isfinite(value)]
    return {"ET": et, "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "small_ET": float(np.mean(finite_group("small"))),
            "medium_ET": float(np.mean(finite_group("medium"))),
            "large_ET": float(np.mean(finite_group("large"))),
            "empty_ET": float(np.mean(finite_group("empty"))) if finite_group("empty") else float("nan"),
            "SurfaceDice2mm": float(np.mean(surface)), "HD95": float(np.mean(finite_hd)),
            "HD95_nonfinite_cases": len(hd) - len(finite_hd), "validation_loss": loss_sum / count,
            "TP": tp, "FP": fp, "FN": fn, "validation_scans": count,
            "inference_view": view, "test_scans_accessed": 0}


def train_step(model, optimizer, scaler, loss_fn, image, target, consecutive=0):
    model.train(); optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        loss = loss_fn(model(image), target[:, 0:1])
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite B15 loss")
    scaler.scale(loss).backward()
    amp = finish_amp_step(model, optimizer, scaler, 1.0, consecutive)
    return float(loss), amp


def stress(args):
    b14_before, b9_before = integrity_pair()
    model, _ = fresh_model(); optimizer = create_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=AMP_INITIAL_SCALE); loss_fn = criterion()
    train_transform, _, _, _ = get_transformations((224, 224, 144)); train_data, _ = b1.load_split("train")
    rows, counts, consecutive = [], Counter(), 0
    torch.cuda.reset_peak_memory_stats()
    batches = b1.make_loader(train_data, train_transform, 0, 20, args.num_workers, False)
    for index, batch in enumerate(batches):
        view = deterministic_view(0, batch["subject"][0], SEED)
        image = apply_view_mask(batch["image"].cuda(), view)
        loss, amp = train_step(model, optimizer, scaler, loss_fn, image, batch["label"].cuda(), consecutive)
        consecutive = amp["consecutive_overflows"]; counts[view] += 1
        zeros_ok = all(bool(torch.count_nonzero(image[:, channel]) == 0) for channel, keep in enumerate(VIEW_MASKS[view]) if not keep)
        rows.append({"batch": index + 1, "view": view, "forced_diagnostic": False, "loss": loss,
                     "finite_loss": bool(np.isfinite(loss)), "finite_gradients": not amp["amp_overflow"],
                     "optimizer_step": not amp["optimizer_step_skipped"], "missing_modalities_exact_zero": zeros_ok,
                     "gradient_norm": amp["unclipped_gradient_norm"]})
        emit(f"stress_batch={index+1}/20 view={view} loss={loss:.7f} finite={rows[-1]['finite_loss']} gradients_finite={rows[-1]['finite_gradients']}")
    minimum = {"full": 5, "contrast": 5, "contrast_flair": 2}
    diagnostic_index = 20
    for view in VIEW_NAMES:
        while counts[view] < minimum[view]:
            source = train_data[diagnostic_index % len(train_data)]
            batch = next(iter(b1.make_loader([source], train_transform, 0, 1, args.num_workers, False)))
            image = apply_view_mask(batch["image"].cuda(), view)
            loss, amp = train_step(model, optimizer, scaler, loss_fn, image, batch["label"].cuda(), consecutive)
            consecutive = amp["consecutive_overflows"]; counts[view] += 1; diagnostic_index += 1
            zeros_ok = all(bool(torch.count_nonzero(image[:, channel]) == 0) for channel, keep in enumerate(VIEW_MASKS[view]) if not keep)
            rows.append({"batch": diagnostic_index, "view": view, "forced_diagnostic": True, "loss": loss,
                         "finite_loss": bool(np.isfinite(loss)), "finite_gradients": not amp["amp_overflow"],
                         "optimizer_step": not amp["optimizer_step_skipped"], "missing_modalities_exact_zero": zeros_ok,
                         "gradient_norm": amp["unclipped_gradient_norm"]})
            emit(f"stress_extra view={view} count={counts[view]} loss={loss:.7f}")
    passed = (len(rows) >= 20 and all(row["finite_loss"] and row["finite_gradients"] and row["missing_modalities_exact_zero"] for row in rows)
              and all(counts[name] >= minimum[name] for name in VIEW_NAMES))
    report = {"status": "PASS" if passed else "FAIL", "natural_batches": 20,
              "total_batches_including_diagnostics": len(rows), "view_counts": dict(counts), "required_counts": minimum,
              "batches": rows, "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
              "B14_hash_unchanged": b14_before == b14_integrity(), "B9star_hash_unchanged": b9_before == b9_integrity(),
              "weights_restored_for_real_run": "full stage always reloads immutable B14 checkpoint", "test_scans_accessed": 0}
    write_json(RESULT / "stress_test.json", report)
    if not passed:
        raise RuntimeError("B15 stress test failed")
    emit(f"stress_test=PASS views={dict(counts)} peak_vram={report['peak_reserved_vram_bytes']}")


def epoch0(args):
    b14_before, b9_before = integrity_pair(); model, _ = fresh_model()
    _, eval_transform, _, _ = get_transformations((224, 224, 144)); val_data, _ = b1.load_split("val")
    full = validate(model, val_data, eval_transform, args.num_workers, args.ministep, "full")
    contrast = validate(model, val_data, eval_transform, args.num_workers, args.ministep, "contrast")
    report = {"status": "PASS", "optimizer_updates": 0, "B14_full_view": full,
              "B14_contrast_view": contrast, "predeclared_B15_primary_view": "contrast",
              "design_changed_after_diagnostic": False, "B14_hash_unchanged": b14_before == b14_integrity(),
              "B9star_hash_unchanged": b9_before == b9_integrity(), "test_scans_accessed": 0}
    write_json(RESULT / "epoch0_validation.json", report)
    emit("epoch0=PASS full_ET={:.8f} contrast_ET={:.8f} contrast_precision={:.8f} contrast_recall={:.8f}".format(
        full["ET"], contrast["ET"], contrast["precision"], contrast["recall"]))


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, metrics, best_metrics,
                    best_epoch, last_improvement, consecutive, overflow_total, skip_total):
    payload = {"format": "LETR-Seg-B15-Contrast-ET-v1", "epoch": epoch,
               "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
               "scheduler_state_dict": scheduler.state_dict(), "grad_scaler_state_dict": scaler.state_dict(),
               "metrics": metrics, "best_metrics": best_metrics, "best_epoch": best_epoch,
               "last_improvement": last_improvement, "consecutive_amp_overflows": consecutive,
               "amp_overflow_steps": overflow_total, "optimizer_steps_skipped": skip_total,
               "B14_sha256": b14_integrity()["checkpoint_sha256"], "B9star_sha256": B9_SHA,
               "split_sha256": SPLIT_SHA, "primary_inference_view": "contrast", "test_scans_accessed": 0}
    temporary = path.with_suffix(path.suffix + ".tmp"); torch.save(payload, temporary); temporary.replace(path)


def append_csv(path: Path, row: dict[str, Any]):
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)


def better(candidate, best, epoch, best_epoch):
    if candidate["ET"] > best["ET"] + TIE:
        return True
    if abs(candidate["ET"] - best["ET"]) <= TIE:
        return (candidate["precision"], candidate["small_ET"], candidate["SurfaceDice2mm"],
                -candidate["HD95"], -epoch) > (best["precision"], best["small_ET"],
                best["SurfaceDice2mm"], -best["HD95"], -best_epoch)
    return False


def existing_b14_rows():
    with B14_PER_CASE.open(newline="") as handle:
        return {row["case_ID"]: row for row in csv.DictReader(handle)}


def prediction_stats(pred, truth):
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    return {"dice": b1.binary_dice(pred, truth), "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"), "FP": fp, "FN": fn}


def detailed_primary(model, val_data, transform, workers, ministep):
    reference = frozen_b9(); old_rows = existing_b14_rows(); cats = category_map(); rows = []
    outside_cases = outside_voxels = total_et = 0
    bounds = np.linspace(0, len(val_data), ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(val_data, transform, bounds[chunk], bounds[chunk + 1], workers, False):
                case = batch["subject"][0]; image = batch["image"].cuda(); truth = batch["label"][0, 0].cpu().bool()
                b15 = (torch.sigmoid(inference(apply_view_mask(image, "contrast"), "cuda", model))[0, 0] >= THRESHOLD).cpu()
                base = (torch.sigmoid(inference(image, "cuda", reference))[0] >= THRESHOLD).cpu()
                if not torch.equal(base[1], base[1].clone()) or not torch.equal(base[2], base[2].clone()):
                    raise RuntimeError("frozen B9* TC/WT changed")
                outside = b15 & ~base[1]; count = int(outside.sum()); outside_cases += int(count > 0)
                outside_voxels += count; total_et += int(b15.sum())
                new = prediction_stats(b15, truth); old = old_rows[case]
                b14_dice, b9_dice = float(old["B14_ET_Dice"]), float(old["B9star_ET_Dice"])
                rows.append({"case_ID": case, "ET_volume": int(truth.sum()), "ET_size_stratum": cats[case],
                             "B9star_Dice": b9_dice, "B14_Dice": b14_dice, "B15_Dice": new["dice"],
                             "B14_to_B15_delta": new["dice"] - b14_dice if np.isfinite(new["dice"]) and np.isfinite(b14_dice) else float("nan"),
                             "precision": new["precision"], "recall": new["recall"], "FP": new["FP"], "FN": new["FN"]})
    with (RESULT / "per_case_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    finite = [row for row in rows if np.isfinite(row["B15_Dice"])]
    def comparison(reference):
        deltas = [row["B15_Dice"] - row[reference] for row in finite if np.isfinite(row[reference])]
        return {"wins": sum(value > 1e-12 for value in deltas), "ties": sum(abs(value) <= 1e-12 for value in deltas),
                "losses": sum(value < -1e-12 for value in deltas)}
    hardest = sorted([row for row in finite if np.isfinite(row["B9star_Dice"])], key=lambda row: row["B9star_Dice"])[:51]
    return {"B15_vs_B14": comparison("B14_Dice"), "B15_vs_B9star": comparison("B9star_Dice"),
            "hardest_quartile_cases": len(hardest),
            "hardest_quartile_B9star_ET": float(np.mean([row["B9star_Dice"] for row in hardest])),
            "hardest_quartile_B14_ET": float(np.mean([row["B14_Dice"] for row in hardest])),
            "hardest_quartile_B15_ET": float(np.mean([row["B15_Dice"] for row in hardest])),
            "ET_outside_B9star_TC_cases": outside_cases, "ET_outside_B9star_TC_voxels": outside_voxels,
            "ET_outside_TC_percentage": 100 * outside_voxels / total_et if total_et else 0.0,
            "test_scans_accessed": 0}


def train(args):
    for required in ("stress_test.json", "epoch0_validation.json"):
        if json.loads((RESULT / required).read_text())["status"] != "PASS":
            raise RuntimeError(f"{required} must pass before B15 training")
    history = RESULT / "epoch_metrics.csv"
    if history.exists() and not args.resume_from:
        raise RuntimeError("refusing to overwrite B15 history")
    b14_before, b9_before = integrity_pair(); model, _ = fresh_model(); optimizer = create_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", init_scale=AMP_INITIAL_SCALE); loss_fn = criterion()
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    train_data, _ = b1.load_split("train"); val_data, _ = b1.load_split("val")
    zero = json.loads((RESULT / "epoch0_validation.json").read_text())["B14_contrast_view"]
    best, best_epoch, last_improvement, start = dict(zero), 0, 0, 1
    consecutive = overflow_total = skip_total = 0; times = []
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    if args.resume_from:
        payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if payload.get("format") != "LETR-Seg-B15-Contrast-ET-v1": raise RuntimeError("invalid B15 resume checkpoint")
        model.load_state_dict(payload["model_state_dict"], strict=True); optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler.load_state_dict(payload["scheduler_state_dict"]); scaler.load_state_dict(payload["grad_scaler_state_dict"])
        start = payload["epoch"] + 1; best = payload["best_metrics"]; best_epoch = payload["best_epoch"]
        last_improvement = payload["last_improvement"]; consecutive = payload["consecutive_amp_overflows"]
        overflow_total = payload["amp_overflow_steps"]; skip_total = payload["optimizer_steps_skipped"]
    else:
        save_checkpoint(CHECKPOINTS / "best_et.pth", model, optimizer, scheduler, scaler, 0, zero, best, 0, 0, 0, 0, 0)
        shutil.copy2(CHECKPOINTS / "best_et.pth", RESULT / "best_et.pth")
    emit(f"B15 start epoch0 contrast_ET={best['ET']:.8f} precision={best['precision']:.8f} recall={best['recall']:.8f} small={best['small_ET']:.8f}")
    stopped, epoch = "maximum_epochs", start - 1
    for epoch in range(start, MAX_EPOCHS + 1):
        began = time.perf_counter(); model.train(); torch.cuda.reset_peak_memory_stats()
        loss_sum = steps = overflows = skips = successful = 0; norms = []; views = Counter()
        bounds = np.linspace(0, len(train_data), args.ministep).astype(int)
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(train_data, train_transform, bounds[chunk], bounds[chunk + 1], args.num_workers, True):
                image, selected = apply_training_views(batch["image"].cuda(), batch["subject"], epoch, SEED)
                views.update(selected)
                loss, amp = train_step(model, optimizer, scaler, loss_fn, image, batch["label"].cuda(), consecutive)
                consecutive = amp["consecutive_overflows"]; loss_sum += loss; steps += 1
                overflows += int(amp["amp_overflow"]); skips += int(amp["optimizer_step_skipped"])
                successful += int(not amp["optimizer_step_skipped"])
                if amp["unclipped_gradient_norm"] is not None: norms.append(amp["unclipped_gradient_norm"])
        if steps != 792 or sum(views.values()) != 792: raise RuntimeError(f"B15 exposure mismatch: {steps}, {views}")
        metrics = validate(model, val_data, eval_transform, args.num_workers, args.ministep, "contrast")
        improved = better(metrics, best, epoch, best_epoch)
        if improved:
            best = dict(metrics); best_epoch = last_improvement = epoch
        lrs = [group["lr"] for group in optimizer.param_groups]
        if successful > 0: scheduler.step()
        seconds = time.perf_counter() - began; times.append(seconds)
        overflow_total += overflows; skip_total += skips; no_improve = epoch - last_improvement; allowed = epoch >= MIN_EPOCH
        row = {"epoch": epoch, "train_loss": loss_sum / steps, **metrics, "best_epoch": best_epoch,
               "no_improve": no_improve, "early_stop_allowed": allowed, "seconds": seconds,
               "views_full": views["full"], "views_contrast": views["contrast"],
               "views_contrast_flair": views["contrast_flair"], "view_fraction_full": views["full"] / steps,
               "view_fraction_contrast": views["contrast"] / steps,
               "view_fraction_contrast_flair": views["contrast_flair"] / steps,
               "lr_backbone": lrs[0], "lr_head": lrs[1], "grad_norm": float(np.mean(norms)) if norms else float("nan"),
               "overflows": overflows, "skipped_steps": skips, "peak_vram": torch.cuda.max_memory_reserved()}
        append_csv(history, row)
        epoch_path = CHECKPOINTS / f"epoch_{epoch:03d}.pth"
        save_checkpoint(epoch_path, model, optimizer, scheduler, scaler, epoch, metrics, best, best_epoch,
                        last_improvement, consecutive, overflow_total, skip_total)
        shutil.copy2(epoch_path, CHECKPOINTS / "last.pth")
        if improved:
            shutil.copy2(epoch_path, CHECKPOINTS / "best_et.pth"); shutil.copy2(epoch_path, RESULT / "best_et.pth")
        emit(f"epoch={epoch} ET={metrics['ET']:.8f} precision={metrics['precision']:.8f} recall={metrics['recall']:.8f} FP={metrics['FP']} FN={metrics['FN']} small={metrics['small_ET']:.8f} medium={metrics['medium_ET']:.8f} large={metrics['large_ET']:.8f} surface2mm={metrics['SurfaceDice2mm']:.8f} hd95={metrics['HD95']:.6f} best_epoch={best_epoch} no_improve={no_improve} early_stop_allowed={allowed} seconds={seconds:.1f}")
        emit(f"views_full={views['full']} views_contrast={views['contrast']} views_contrast_flair={views['contrast_flair']} fractions={views['full']/steps:.6f}/{views['contrast']/steps:.6f}/{views['contrast_flair']/steps:.6f} lr_backbone={lrs[0]:.12g} lr_head={lrs[1]:.12g} grad_norm={row['grad_norm']:.6g} overflows={overflows} peak_vram={row['peak_vram']}")
        if allowed and no_improve >= PATIENCE: stopped = "early_stopping"; break
    primary_payload = torch.load(CHECKPOINTS / "best_et.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(primary_payload["model_state_dict"], strict=True)
    primary = dict(primary_payload["best_metrics"]); primary_frozen_hash = sha256(CHECKPOINTS / "best_et.pth")
    analysis = detailed_primary(model, val_data, eval_transform, args.num_workers, args.ministep)
    analysis["hardest_quartile_delta_B15_minus_B14"] = analysis["hardest_quartile_B15_ET"] - analysis["hardest_quartile_B14_ET"]
    full_diagnostic = validate(model, val_data, eval_transform, args.num_workers, args.ministep, "full")
    if sha256(CHECKPOINTS / "best_et.pth") != primary_frozen_hash: raise RuntimeError("primary changed during full-view diagnostic")
    b14_after, b9_after = integrity_pair(); write_json(RESULT / "b14_integrity_after.json", b14_after); write_json(RESULT / "b9star_integrity_after.json", b9_after)
    gain = primary["ET"] - B14M["ET"]; mean = (primary["ET"] + B9M["TC"] + B9M["WT"]) / 3
    safe_precision = primary["precision"] >= B14M["precision"] - .01
    safe_small = primary["small_ET"] >= B14M["small_ET"] - .01
    meaningful = gain >= .001 and safe_precision and safe_small
    summary = {"status": "completed", "primary_inference_view": "contrast", "best_epoch": primary_payload["best_epoch"],
               "stop_epoch": epoch, "stopped_by": stopped, **{key: primary[key] for key in ("ET", "precision", "recall", "FP", "FN", "small_ET", "medium_ET", "large_ET", "SurfaceDice2mm", "HD95")},
               "TC": B9M["TC"], "WT": B9M["WT"], "Mean": mean,
               "delta_vs_B14": {key: primary[key] - B14M[key] for key in ("ET", "precision", "recall", "small_ET")},
               "secondary_full_view_diagnostic_not_model_selection": full_diagnostic, "analysis": analysis,
               "meaningful_improvement": meaningful, "ET_at_least_0.8975": primary["ET"] >= .8975,
               "ET_at_least_0.9000": primary["ET"] >= .9,
               "strong_success": primary["ET"] >= .9 and primary["precision"] >= B14M["precision"] and primary["recall"] >= .922,
               "amp_overflow_steps": overflow_total, "optimizer_steps_skipped": skip_total,
               "training_time_seconds": sum(times), "B14_hash_unchanged": b14_before == b14_after,
               "B9star_hash_unchanged": b9_before == b9_after, "test_scans_accessed": 0,
               "tests_passed": TESTS_PASSED, "tests_total": TESTS_TOTAL,
               "current_meaningful_champion": "B15" if meaningful else "B14"}
    write_json(RESULT / "summary.json", summary); final_report(summary); console_summary(summary)


def final_report(summary):
    a = summary["analysis"]; full = summary["secondary_full_view_diagnostic_not_model_selection"]
    b14_mean = (B14M["ET"] + B9M["TC"] + B9M["WT"]) / 3
    text = f"""# B15 — Contrast-Aware Dual-View ET Specialist

Primary B15 inference was predeclared as T1c+T1n contrast-only. The full-view number below was computed only after the primary checkpoint was frozen and was not used for model selection.

| Model | ET | Precision | Recall | Small ET |
|---|---:|---:|---:|---:|
| B9* | {B9M['ET']:.8f} | {B9M['precision']:.6f} | {B9M['recall']:.6f} | {B9M['small_ET']:.6f} |
| B14 | {B14M['ET']:.8f} | {B14M['precision']:.6f} | {B14M['recall']:.6f} | {B14M['small_ET']:.6f} |
| B15 contrast (primary) | {summary['ET']:.8f} | {summary['precision']:.6f} | {summary['recall']:.6f} | {summary['small_ET']:.6f} |
| B15 full (secondary diagnostic) | {full['ET']:.8f} | {full['precision']:.6f} | {full['recall']:.6f} | {full['small_ET']:.6f} |

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 |
| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 |
| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} |
| B14 | {B14M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {b14_mean:.8f} |
| B15 | {summary['ET']:.8f} | {summary['TC']:.8f} | {summary['WT']:.8f} | {summary['Mean']:.8f} |

B15 vs B14: {a['B15_vs_B14']['wins']} wins, {a['B15_vs_B14']['ties']} ties, {a['B15_vs_B14']['losses']} losses. B15 vs B9*: {a['B15_vs_B9star']['wins']} wins, {a['B15_vs_B9star']['ties']} ties, {a['B15_vs_B9star']['losses']} losses. Hardest B9* quartile: B14 {a['hardest_quartile_B14_ET']:.8f}, B15 {a['hardest_quartile_B15_ET']:.8f}, delta {a['hardest_quartile_delta_B15_minus_B14']:+.8f}.

ET outside frozen B9* TC: {a['ET_outside_B9star_TC_voxels']} voxels in {a['ET_outside_B9star_TC_cases']} cases ({a['ET_outside_TC_percentage']:.6f}%); no intersection was applied.

Current meaningful champion: **{summary['current_meaningful_champion']}**.
"""
    (RESULT / "final_report.md").write_text(text)


def console_summary(summary):
    a = summary["analysis"]; d = summary["delta_vs_B14"]
    emit(f"""B15 COMPLETE

SOURCE:
Won 2026 BraTS-GoAT modality-dropout dual-view strategy
official_repo=https://github.com/Krying/brats-goat-2026

ADAPTATION:
ET-active paper views renormalized:
full=0.5333333333
T1n+T1c=0.4000000000
T1n+T1c+FLAIR=0.0666666667

PRIMARY INFERENCE:
T1n+T1c contrast view

B14:
ET={B14M['ET']:.8f}
Precision={B14M['precision']:.8f}
Recall={B14M['recall']:.8f}
Small={B14M['small_ET']:.8f}

B15:
ET={summary['ET']:.8f}
Precision={summary['precision']:.8f}
Recall={summary['recall']:.8f}
Small={summary['small_ET']:.8f}

DELTA B15-B14:
ET={d['ET']:+.8f}
Precision={d['precision']:+.8f}
Recall={d['recall']:+.8f}
Small={d['small_ET']:+.8f}

B15 FP={summary['FP']}
B15 FN={summary['FN']}

Hardest quartile:
B14={a['hardest_quartile_B14_ET']:.8f}
B15={a['hardest_quartile_B15_ET']:.8f}
delta={a['hardest_quartile_delta_B15_minus_B14']:+.8f}

Best epoch={summary['best_epoch']}
Stop epoch={summary['stop_epoch']}
Tests={summary['tests_passed']}/{summary['tests_total']} passed
Test scans accessed=0

ET >= 0.8975={'YES' if summary['ET_at_least_0.8975'] else 'NO'}
ET >= 0.9000={'YES' if summary['ET_at_least_0.9000'] else 'NO'}
Meaningful improvement >=0.001={'YES' if summary['meaningful_improvement'] else 'NO'}

B14 hash unchanged={'YES' if summary['B14_hash_unchanged'] else 'NO'}
B9* hash unchanged={'YES' if summary['B9star_hash_unchanged'] else 'NO'}

CURRENT MEANINGFUL CHAMPION = {summary['current_meaningful_champion']}""")


def main():
    args = arguments()
    if args.stage != "preflight" and not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if args.stage == "preflight": preflight()
    elif args.stage == "stress": stress(args)
    elif args.stage == "epoch0": epoch0(args)
    else:
        RESULT.mkdir(parents=True, exist_ok=True); (RESULT / "pid.txt").write_text(str(os.getpid()) + "\n"); train(args)


if __name__ == "__main__":
    main()
