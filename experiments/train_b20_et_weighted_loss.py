"""B20: B14-initialized binary ET fine-tuning with Dice + weighted logit BCE."""
from __future__ import annotations

import argparse
import csv
import ctypes
import fcntl
import gc
import inspect
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from experiments import train_b14_et_specialist as b14
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b9_hpo import finish_amp_step
from src.proposed.b14_et_specialist import create_optimizer, parameter_accounting, tensor_hash
from src.proposed.b15_contrast_et import build_from_b14_checkpoint, resolve_b14_best_checkpoint, sha256
from src.proposed.b20_et_weighted_loss import (
    B14CosineSchedule, DICE_SETTINGS, ETWeightedDiceBCE, MAX_EPOCHS, MIN_EPOCHS,
    PATIENCE, POS_WEIGHT, ProbabilityAudit, SEED, THRESHOLD, TIE,
    capture_random_state, choose_epoch, restore_random_state,
)

RESULT = PROJECT / "results/proposed_method/b20_et_weighted_loss/run_001"
CHECKPOINTS = PROJECT / "checkpoints/proposed_method/b20_et_weighted_loss/run_001"
B14_RESULT = PROJECT / "results/proposed_method/b14_et_specialist/run_001"
B14_SHA = "8d336722215c9adba5acc2502f08178744d2477f53b9a7841a18f944754c00d0"
SOURCE = PROJECT / "external_sources/generalizable-brain-tumor-seg"
SOURCE_COMMIT = "290dd094a6f768bcf77821be399e498877361532"
FORMAT = "LETR-Seg-B20-ET-Weighted-v1"
B16_ET = 0.8992948532104492
B19_ET = 0.8996258032000793
DISCLOSURE = ("B20 implements the ET-weighted optimization method from the published paper specification. "
              "The authors' public repository was inspected for provenance, but its released ET-weighted "
              "trainer does not contain the experiment-specific weighting logic.")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "epoch0", "audit", "stress", "full", "pipeline", "finalize"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ministep", type=int, default=24)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def emit(message):
    print(message, flush=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle:
        handle.write(message + "\n")


def status(phase, **details):
    write_json(RESULT / "run_status.json", {"phase": phase, "pid": os.getpid(),
        "updated_utc": datetime.now(timezone.utc).isoformat(), "test_scans_accessed": 0, **details})


def git(*args, cwd=PROJECT):
    proc = subprocess.run(("git", *args), cwd=cwd, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


def integrity():
    old = b14.integrity()
    checkpoint = resolve_b14_best_checkpoint(PROJECT)
    digest = sha256(checkpoint)
    if digest != B14_SHA:
        raise RuntimeError("B14 source checkpoint hash mismatch")
    first = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest,
             "config_sha256": sha256(B14_RESULT / "config.json"),
             "summary_sha256": sha256(B14_RESULT / "summary.json")}
    return first, old


def code_hashes():
    paths = [Path(__file__), PROJECT / "src/proposed/b20_et_weighted_loss.py",
             Path(inspect.getfile(get_transformations)), Path(inspect.getfile(inference)),
             PROJECT / "src/proposed/b14_et_specialist.py", PROJECT / "src/proposed/b9_hpo.py",
             PROJECT / "experiments/train_b1_et_refinement.py", PROJECT / "experiments/train_b14_et_specialist.py",
             PROJECT / "src/proposed/b15_contrast_et.py"]
    return {str(path): sha256(path) for path in paths}


def check_protocol():
    config = json.loads((RESULT / "config.json").read_text())
    if config["code_hashes"] != code_hashes():
        raise RuntimeError("B20 executable sources changed since protocol preflight")
    if config["test_scans_accessed"] != 0:
        raise RuntimeError("B20 test access must remain zero")
    before = integrity()
    for value, filename in zip(before, ("b14_integrity_before.json", "b9star_integrity_before.json")):
        if value != json.loads((RESULT / filename).read_text()):
            raise RuntimeError("B20 source integrity differs from preflight")
    return config


def fresh_model(device="cuda"):
    b1.seed_everything(SEED)
    return build_from_b14_checkpoint(resolve_b14_best_checkpoint(PROJECT), device)


def optimizer_for(model):
    """Use B14's actual parameter grouping and verify unrounded stored settings."""
    config = json.loads((B14_RESULT / "config.json").read_text())
    optimizer = create_optimizer(model)
    for group, key in zip(optimizer.param_groups, ("backbone_lr", "head_lr")):
        if group["lr"] != config[key] or group["weight_decay"] != config["weight_decay"]:
            raise RuntimeError("B14 optimizer settings do not match authoritative config")
    return optimizer


def trainval_data():
    train, train_rows = b1.load_split("train")
    development, val_rows = b1.load_split("val")
    if {r["patient_group_id"] for r in train_rows} & {r["patient_group_id"] for r in val_rows}:
        raise RuntimeError("patient leakage")
    return train, development


def preflight():
    if (RESULT / "config.json").exists():
        check_protocol()
        emit("preflight=PASS existing frozen launch protocol verified")
        return
    RESULT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    first, second = integrity()
    if git("rev-parse", "HEAD", cwd=SOURCE) != SOURCE_COMMIT or git("status", "--porcelain", cwd=SOURCE):
        raise RuntimeError("official paper repository is not the pinned clean revision")
    readme = (SOURCE / "README.md").read_text()
    trainer = (SOURCE / "training/nnunet/nnUNetTrainer_ETWeighted.py").read_text()
    if "scaffold" not in readme or "super()._build_loss()" not in trainer:
        raise RuntimeError("official repository audit assumption changed")
    write_json(RESULT / "b14_integrity_before.json", first)
    write_json(RESULT / "b9star_integrity_before.json", second)
    train, development = trainval_data()
    model, payload = fresh_model("cpu")
    counts = parameter_accounting(model)
    if counts["total_parameters"] != 4702193 or payload["epoch"] != 20:
        raise RuntimeError("unexpected B14 architecture/checkpoint identity")
    manifest = [{"name": name, "numel": value.numel(), "shape": list(value.shape),
                 "source_sha": tensor_hash(payload["model_state_dict"][name]), "loaded_sha": tensor_hash(value)}
                for name, value in model.state_dict().items()]
    mismatches = [row["name"] for row in manifest if row["source_sha"] != row["loaded_sha"]]
    if mismatches:
        raise RuntimeError(f"inexact B14 weight transfer: {mismatches}")
    transfer = {"source_checkpoint": first["checkpoint"], "source_sha256": B14_SHA,
                "parameter_count": counts["total_parameters"], "parameters_copied": sum(r["numel"] for r in manifest),
                "percentage_transferred": 100.0, "mismatches": mismatches, "parameters": manifest}
    write_json(RESULT / "b14_weight_transfer.json", transfer)
    write_json(RESULT / "b20_b14_weight_transfer.json", transfer)
    optimizer = optimizer_for(model)
    write_json(RESULT / "trainable_parameter_manifest.json", {"accounting": counts,
        "parameters": [{"name": name, "shape": list(p.shape), "numel": p.numel(), "trainable": p.requires_grad}
                       for name, p in model.named_parameters()]})
    original = json.loads((B14_RESULT / "config.json").read_text())
    config = {**original, "experiment": "B20 — Paper-Derived ET-Weighted Dice+BCE Specialist Fine-Tuning",
        "initialization": "B14 best epoch 20; exact model state; fresh AdamW moments",
        "source_checkpoint": first["checkpoint"], "source_sha256": B14_SHA,
        "channel_order": ["t1c", "t1n", "t2f", "t2w"], "parameters": counts["total_parameters"],
        "loss": "B14 ET Dice + BCEWithLogitsLoss(pos_weight=2.0)", "dice_settings": DICE_SETTINGS,
        "lambda_dice": 1.0, "lambda_bce": 1.0, "pos_weight": POS_WEIGHT, "negative_weight": 1.0,
        "max_epochs": MAX_EPOCHS, "minimum_epoch": MIN_EPOCHS, "patience": PATIENCE,
        "scheduler": "B14 lr_multiplier(epoch,60,0,'cosine'); epoch-level; no advance if all updates skipped",
        "scheduler_horizon_note": "B14 had 100 epochs; B20's requested fine-tuning budget is 60; same cosine formula",
        "optimizer_defaults": {key: value for key, value in optimizer.defaults.items()},
        "development_role": "repeatedly used model-development set; not unbiased final test",
        "selection": "within global maximum ET minus 0.0002: small ET, surface2mm, -HD95, precision if recall>=B9*, earlier epoch",
        "epoch0_is_candidate": True, "num_workers": 0, "resume_boundary": "completed epoch",
        "training_augmentation": "exact B14 get_transformations; distribution and order preserved",
        "background_note": "nonzero normalization keeps zero background before existing RandShiftIntensityd; inherited shift may make it nonzero during training",
        "test_scans_accessed": 0, "test_open_allowed": False, "automatic_next_experiment": False,
        "no_ensemble_selection": True, "threshold_search": False, "new_augmentation": False,
        "source_commit": SOURCE_COMMIT, "code_hashes": code_hashes()}
    write_json(RESULT / "config.json", config)
    loss_definition = {"formula": "Dice_B14(z,y) + mean(2*y*softplus(-z) + (1-y)*softplus(z))",
        "Dice": DICE_SETTINGS, "BCE": {"class": "BCEWithLogitsLoss", "pos_weight": 2.0, "reduction": "mean", "input": "raw logits"},
        "lambda_dice": 1.0, "lambda_bce": 1.0, "reductions": "FP32 under disabled loss autocast",
        "authoritative_default_source": "https://github.com/MIC-DKFZ/nnUNet/blob/v2.5.1/nnunetv2/training/loss/compound_losses.py#L53",
        "default_combination": "weight_ce=1, weight_dice=1; v2.5.1 is pinned by paper repository requirements"}
    write_json(RESULT / "loss_definition.json", loss_definition)
    for filename in ("paper_source_mapping.md", "official_repo_audit.md", "additional_research.md"):
        shutil.copyfile(PROJECT / "docs" / f"b20_{filename}", RESULT / filename)
    write_json(RESULT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "paper_title": "A Systematic Evaluation of Learning Strategies for Generalizable Brain Tumor Segmentation Across Heterogeneous Tumor Populations",
        "authors": ["M. S. Sadique", "MD Fayaz Bin Hossen", "Michael L. Evans", "Walia Farzana", "Asfaqur Rahman", "Ahmed Temtam", "Khan M. Iftekharuddin"],
        "venue": "MICCAI 2026 Satellite Events, BraTS-GoAT", "section": "3.5 ET-Weighted Optimization",
        "official_repo": "https://github.com/shiblyg/generalizable-brain-tumor-seg", "commit": SOURCE_COMMIT,
        "license": "MIT (copyright owner placeholder retained in upstream)", "exact_ET_weighted_trainer_released": False,
        "reproducibility_disclosure": DISCLOSURE, "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "local_git_commit": git("rev-parse", "HEAD"), "local_git_status": git("status", "--short"),
        "source_files": {str(path.relative_to(SOURCE)): sha256(path) for path in
            (SOURCE / "README.md", SOURCE / "LICENSE", SOURCE / "requirements.txt", SOURCE / "training/nnunet/nnUNetTrainer_ETWeighted.py")},
        "code_hashes": config["code_hashes"], "test_scans_accessed": 0})
    status("preflight_passed")
    emit(f"preflight=PASS train={len(train)} development={len(development)} parameters=4702193 transfer=100% pos_weight=2.0 test_access=0")


def fixed_hardest():
    with (PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/per_case_metrics.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if all(np.isfinite(float(r[k])) for k in ("B9star_Dice", "B14_Dice", "B16_Dice"))]
    return {r["case_ID"] for r in sorted(rows, key=lambda r: float(r["B9star_Dice"]))[:51]}


def validate(model, data, transform, a, phase, calibration=False):
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    categories = b14.category_map()
    hardest = fixed_hardest()
    loss_fn = ETWeightedDiceBCE().cuda()
    audit = ProbabilityAudit() if calibration else None
    model.eval()
    records = []
    bounds = np.linspace(0, len(data), a.ministep).astype(int)
    began = time.perf_counter()
    with torch.inference_mode():
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(data, transform, bounds[chunk], bounds[chunk+1], a.num_workers, False):
                subject = batch["subject"][0]
                image, target = batch["image"].cuda(), batch["label"][:, :1].cuda()
                logits = inference(image, "cuda", model)
                components = loss_fn.components(logits, target)
                if not all(torch.isfinite(value) for value in components.values()):
                    raise RuntimeError(f"non-finite development loss: {subject}")
                probability = torch.sigmoid(logits)
                prediction = probability >= THRESHOLD
                metric(y_pred=prediction, y=target)
                pred, truth = prediction[0, 0].cpu().bool(), target[0, 0].cpu().bool()
                tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
                hd, surface = b9.b9_surface_metrics(pred, truth)
                records.append({"case_ID": subject, "ET_volume": int(truth.sum()), "ET_size_stratum": categories[subject],
                    "Dice": b1.binary_dice(pred, truth), "TP": tp, "FP": fp, "FN": fn,
                    "precision": tp/(tp+fp) if tp+fp else float("nan"), "recall": tp/(tp+fn) if tp+fn else float("nan"),
                    "SurfaceDice2mm": surface, "HD95": hd, "hardest_B9star_quartile": subject in hardest,
                    **{key: float(value) for key, value in components.items()}})
                if audit is not None:
                    audit.update(probability[0, 0].cpu().numpy(), truth.numpy())
                count = len(records)
                if count % 50 == 0 or count == len(data):
                    status(phase, completed_cases=count, total_cases=len(data))
                    emit(f"{phase} cases={count}/{len(data)} seconds={time.perf_counter()-began:.1f}")
                del batch, image, target, logits, components, probability, prediction, pred, truth
            release_memory()
    et = float(metric.aggregate()[0])
    metric.reset()
    tp, fp, fn = (sum(row[k] for row in records) for k in ("TP", "FP", "FN"))
    mean = lambda key, rows: float(np.mean([r[key] for r in rows if np.isfinite(r[key])]))
    metrics = {"ET": et, "precision": tp/(tp+fp), "recall": tp/(tp+fn), "TP": tp, "FP": fp, "FN": fn,
        **{f"{g}_ET": mean("Dice", [r for r in records if r["ET_size_stratum"] == g]) for g in ("small", "medium", "large")},
        "SurfaceDice2mm": mean("SurfaceDice2mm", records), "HD95": mean("HD95", records),
        "HD95_nonfinite_cases": sum(not np.isfinite(r["HD95"]) for r in records),
        "hardest_quartile_ET": mean("Dice", [r for r in records if r["hardest_B9star_quartile"]]),
        **{f"validation_{key}": mean(key, records) for key in ("dice_loss", "weighted_bce", "total_loss")},
        "validation_scans": len(records), "test_scans_accessed": 0}
    return metrics, records, audit.summary() if audit else None


def epoch0(a):
    check_protocol()
    model, _ = fresh_model()
    _, development = trainval_data()
    _, transform, _, _ = get_transformations((224, 224, 144))
    metrics, rows, calibration = validate(model, development, transform, a, "epoch0", calibration=True)
    expected = json.loads((B14_RESULT / "summary.json").read_text())
    fields = ("ET", "precision", "recall", "small_ET", "medium_ET", "large_ET", "SurfaceDice2mm", "HD95")
    checks = {k: abs(metrics[k]-expected[k]) <= (1e-5 if k == "HD95" else 1e-6) for k in fields}
    report = {"status": "PASS" if all(checks.values()) else "FAIL", "optimizer_updates": 0, "metrics": metrics,
              "checks": checks, "expected": {k: expected[k] for k in fields}, "test_scans_accessed": 0}
    write_json(RESULT / "epoch0_validation.json", report)
    write_json(RESULT / "b14_calibration_diagnostic.json", calibration)
    write_csv(RESULT / "epoch0_per_case_metrics.csv", rows)
    if not all(checks.values()):
        raise RuntimeError(f"B14 epoch-0 reproduction failed: {checks}")
    check_protocol()
    emit(f"epoch0=PASS ET={metrics['ET']:.8f} precision={metrics['precision']:.8f} recall={metrics['recall']:.8f} small={metrics['small_ET']:.8f}")


def train_step(model, optimizer, scaler, loss_fn, image, target, consecutive=0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        components = loss_fn.components(model(image), target[:, :1])
    if not all(torch.isfinite(value) for value in components.values()):
        raise RuntimeError("non-finite B20 training loss")
    scaler.scale(components["total_loss"]).backward()
    amp = finish_amp_step(model, optimizer, scaler, 1.0, consecutive)
    return {key: float(value.detach()) for key, value in components.items()}, amp


def representative_train():
    train, _ = b1.load_split("train")
    # Fixed, outcome-independent coverage of the manifest; no hard-case sampling.
    return [train[i] for i in np.linspace(0, len(train)-1, 20).astype(int)]


def loss_audit(a):
    config = check_protocol()
    model, _ = fresh_model()
    model.train()
    transform, _, _, _ = get_transformations((224, 224, 144))
    data = representative_train()
    loss_fn = ETWeightedDiceBCE().cuda()
    rows = []
    with torch.no_grad():
        for batch in b1.make_loader(data, transform, 0, len(data), a.num_workers, False):
            target = batch["label"][:, :1].cuda()
            with torch.amp.autocast("cuda"):
                values = loss_fn.components(model(batch["image"].cuda()), target)
            if not all(torch.isfinite(value) for value in values.values()):
                raise RuntimeError("non-finite B20 loss-scale audit")
            rows.append({"case_ID": batch["subject"][0], **{k: float(v) for k, v in values.items()},
                         "positive_voxel_fraction": float(target.mean())})
            emit(f"loss_audit batch={len(rows)}/20 dice={rows[-1]['dice_loss']:.8f} weighted_bce={rows[-1]['weighted_bce']:.8f} total={rows[-1]['total_loss']:.8f}")
    means = {key: float(np.mean([r[key] for r in rows])) for key in ("dice_loss", "weighted_bce", "total_loss", "positive_voxel_fraction")}
    write_json(RESULT / "loss_scale_audit.json", {"status": "PASS", "batches": rows, "means": means,
        "BCE_over_Dice": means["weighted_bce"]/means["dice_loss"], "optimizer_updates": 0,
        "lambda_dice": config["lambda_dice"], "lambda_bce": config["lambda_bce"], "rescaled_after_diagnostic": False,
        "test_scans_accessed": 0})
    emit("loss_scale_audit=PASS " + json.dumps(means))


def stress(a):
    config = check_protocol()
    model, _ = fresh_model()
    optimizer = optimizer_for(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["AMP_initial_scale"])
    loss_fn = ETWeightedDiceBCE().cuda()
    transform, _, _, _ = get_transformations((224, 224, 144))
    data = representative_train()
    rows, consecutive = [], 0
    torch.cuda.reset_peak_memory_stats()
    for batch in b1.make_loader(data, transform, 0, len(data), a.num_workers, False):
        values, amp = train_step(model, optimizer, scaler, loss_fn, batch["image"].cuda(), batch["label"].cuda(), consecutive)
        consecutive = amp["consecutive_overflows"]
        rows.append({"batch": len(rows)+1, "case_ID": batch["subject"][0], **values, **amp})
        emit(f"stress batch={len(rows)}/20 total={values['total_loss']:.8f} grad_norm={amp['unclipped_gradient_norm']} overflow={amp['amp_overflow']}")
    successful = sum(not r["optimizer_step_skipped"] for r in rows)
    passed = len(rows) == 20 and successful >= 5 and all(not r["amp_overflow"] for r in rows)
    report = {"status": "PASS" if passed else "FAIL", "batches": rows, "actual_optimizer_steps": successful,
        "amp_overflows": sum(r["amp_overflow"] for r in rows), "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(), "real_run_reload": "fresh B14 checkpoint and seed before full stage",
        "test_scans_accessed": 0}
    write_json(RESULT / "stress_test.json", report)
    check_protocol()
    if not passed:
        raise RuntimeError("B20 stress test failed; real training prohibited")
    emit(f"stress=PASS actual_optimizer_steps={successful} peak_vram={report['peak_reserved_vram_bytes']}")


def save_checkpoint(path, model, optimizer, schedule, scaler, transform, state):
    payload = {"format": FORMAT, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": schedule.state_dict(), "grad_scaler_state_dict": scaler.state_dict(),
        "rng_state": capture_random_state(transform), "state": state,
        "config_sha256": sha256(RESULT / "config.json"), "B14_sha256": B14_SHA,
        "B9star_sha256": b14.B9_SHA, "split_sha256": b14.SPLIT_SHA, "test_scans_accessed": 0}
    temporary = path.with_suffix(".pth.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, schedule, scaler, transform):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("format") != FORMAT or payload["config_sha256"] != sha256(RESULT / "config.json")
            or payload["B14_sha256"] != B14_SHA or payload["B9star_sha256"] != b14.B9_SHA
            or payload["split_sha256"] != b14.SPLIT_SHA or payload["test_scans_accessed"] != 0):
        raise RuntimeError("invalid B20 resume checkpoint identity")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    schedule.load_state_dict(payload["scheduler_state_dict"])
    scaler.load_state_dict(payload["grad_scaler_state_dict"])
    restore_random_state(payload["rng_state"], transform)
    return payload["state"]


def promote_best(epoch):
    source = CHECKPOINTS / f"epoch_{epoch:03d}.pth"
    for destination in (CHECKPOINTS / "best_et.pth", RESULT / "best_et.pth"):
        temporary = destination.with_suffix(".pth.tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)


def test_suite_passed():
    root = ElementTree.parse(RESULT / "tests.xml").getroot()
    suites = list(root.iter("testsuite"))
    totals = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    if totals["tests"] == 0 or totals["failures"] or totals["errors"]:
        raise RuntimeError("full repository tests must pass before B20 training")
    return totals


def train(a):
    config = check_protocol()
    test_suite_passed()
    for filename in ("epoch0_validation.json", "loss_scale_audit.json", "stress_test.json"):
        if json.loads((RESULT / filename).read_text())["status"] != "PASS":
            raise RuntimeError(f"{filename} must pass before real training")
    if (RESULT / "frozen_b20_config.json").exists():
        raise RuntimeError("B20 has been frozen; further training prohibited")
    if (CHECKPOINTS / "epoch_000.pth").exists() and not a.resume_from:
        raise RuntimeError("existing B20 run requires explicit resume checkpoint")
    model, _ = fresh_model()
    optimizer = optimizer_for(model)
    schedule = B14CosineSchedule(optimizer, [config["backbone_lr"], config["head_lr"]])
    scaler = torch.amp.GradScaler("cuda", init_scale=config["AMP_initial_scale"])
    loss_fn = ETWeightedDiceBCE().cuda()
    transform, evaluation, _, _ = get_transformations((224, 224, 144))
    train_data, development = trainval_data()
    zero = json.loads((RESULT / "epoch0_validation.json").read_text())["metrics"]
    state = {"epoch": 0, "candidates": [{"epoch": 0, **zero}], "history": [], "best_epoch": 0,
             "last_improvement": 0, "consecutive_overflows": 0, "overflow_total": 0, "skip_total": 0,
             "optimizer_steps": 0, "stopped_by": None}
    if a.resume_from:
        state = load_checkpoint(a.resume_from, model, optimizer, schedule, scaler, transform)
        if state["history"]:
            # The atomic checkpoint is authoritative after a crash between CSV/checkpoint writes.
            write_csv(RESULT / "epoch_metrics.csv", state["history"])
        promote_best(state["best_epoch"])
        emit(f"resuming B20 completed_epoch={state['epoch']} optimizer_steps={state['optimizer_steps']}")
    else:
        save_checkpoint(CHECKPOINTS / "epoch_000.pth", model, optimizer, schedule, scaler, transform, state)
        shutil.copyfile(CHECKPOINTS / "epoch_000.pth", CHECKPOINTS / "last.pth")
        promote_best(0)
        emit(f"B20 real_training_start clean_B14_reloaded=YES epoch0_ET={zero['ET']:.8f} threshold=0.5")
    for epoch in range(state["epoch"]+1, MAX_EPOCHS+1):
        if state["stopped_by"] is not None:
            break
        began = time.perf_counter()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        losses = {k: 0.0 for k in ("dice_loss", "weighted_bce", "total_loss")}
        steps = overflows = skips = successful = 0
        norms = []
        lrs = [g["lr"] for g in optimizer.param_groups]
        bounds = np.linspace(0, len(train_data), a.ministep).astype(int)
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(train_data, transform, bounds[chunk], bounds[chunk+1], a.num_workers, True):
                values, amp = train_step(model, optimizer, scaler, loss_fn, batch["image"].cuda(), batch["label"].cuda(), state["consecutive_overflows"])
                state["consecutive_overflows"] = amp["consecutive_overflows"]
                for key in losses:
                    losses[key] += values[key]
                steps += 1
                skips += int(amp["optimizer_step_skipped"])
                overflows += int(amp["amp_overflow"])
                successful += int(not amp["optimizer_step_skipped"])
                if amp["unclipped_gradient_norm"] is not None:
                    norms.append(amp["unclipped_gradient_norm"])
                if steps % 100 == 0 or steps == 792:
                    status("training", epoch=epoch, completed_batches=steps, total_batches=792, best_epoch=state["best_epoch"])
                    emit(f"train epoch={epoch} batches={steps}/792 total_loss={losses['total_loss']/steps:.8f} overflows={overflows} seconds={time.perf_counter()-began:.1f}")
                del batch
            release_memory()
        if steps != 792:
            raise RuntimeError(f"wrong B20 exposure count {steps}")
        metrics, rows, _ = validate(model, development, evaluation, a, f"development_epoch_{epoch}")
        state["candidates"].append({"epoch": epoch, **metrics})
        chosen = choose_epoch(state["candidates"])
        previous_best = state["best_epoch"]
        state["best_epoch"] = chosen["epoch"]
        if chosen["epoch"] == epoch:
            state["last_improvement"] = epoch
        no_improve = epoch - state["last_improvement"]
        allowed = epoch >= MIN_EPOCHS
        row = {"epoch": epoch, **metrics, **{k: value/steps for k, value in losses.items()},
               "best_epoch": state["best_epoch"], "no_improve": no_improve, "early_stop_allowed": allowed,
               "seconds": time.perf_counter()-began, "lr_backbone": lrs[0], "lr_head": lrs[1],
               "grad_norm": float(np.mean(norms)) if norms else None, "overflows": overflows, "skipped_steps": skips,
               "successful_optimizer_steps": successful, "amp_scale": float(scaler.get_scale()),
               "peak_vram": torch.cuda.max_memory_reserved(), "peak_allocated_vram": torch.cuda.max_memory_allocated()}
        state["history"].append(row)
        state["epoch"] = epoch
        state["overflow_total"] += overflows
        state["skip_total"] += skips
        state["optimizer_steps"] += successful
        schedule.advance(successful)
        if allowed and no_improve >= PATIENCE:
            state["stopped_by"] = "early_stopping"
        elif epoch == MAX_EPOCHS:
            state["stopped_by"] = "maximum_epochs"
        checkpoint = CHECKPOINTS / f"epoch_{epoch:03d}.pth"
        save_checkpoint(checkpoint, model, optimizer, schedule, scaler, transform, state)
        temporary = CHECKPOINTS / "last.pth.tmp"
        shutil.copyfile(checkpoint, temporary)
        temporary.replace(CHECKPOINTS / "last.pth")
        write_csv(RESULT / "epoch_metrics.csv", state["history"])
        write_csv(RESULT / f"development_epoch_{epoch:03d}.csv", rows)
        if state["best_epoch"] != previous_best:
            promote_best(state["best_epoch"])
        emit(f"epoch={epoch} ET={metrics['ET']:.8f} precision={metrics['precision']:.8f} recall={metrics['recall']:.8f} small={metrics['small_ET']:.8f} medium={metrics['medium_ET']:.8f} large={metrics['large_ET']:.8f} surface2mm={metrics['SurfaceDice2mm']:.8f} hd95={metrics['HD95']:.6f} dice_loss={row['dice_loss']:.8f} weighted_bce={row['weighted_bce']:.8f} total_loss={row['total_loss']:.8f} best_epoch={state['best_epoch']} no_improve={no_improve} early_stop_allowed={allowed} seconds={row['seconds']:.1f}")
        emit(f"lr_backbone={lrs[0]:.17g} lr_head={lrs[1]:.17g} grad_norm={row['grad_norm']} overflows={overflows} peak_vram={row['peak_vram']}")
    write_json(RESULT / "training_completed.json", {"stop_epoch": state["epoch"], "best_epoch": state["best_epoch"],
        "stopped_by": state["stopped_by"], "test_scans_accessed": 0})
    del model, optimizer, scaler, loss_fn
    release_memory()
    finalize(a)


def finalize(a):
    config = check_protocol()
    if (RESULT / "summary.json").exists():
        raise RuntimeError("B20 final result already recorded")
    completed = json.loads((RESULT / "training_completed.json").read_text())
    last = torch.load(CHECKPOINTS / "last.pth", map_location="cpu", weights_only=False)
    state = last["state"]
    if completed["stop_epoch"] != state["epoch"] or not state["stopped_by"]:
        raise RuntimeError("B20 training has not reached its stopping condition")
    chosen = choose_epoch(state["candidates"])
    promote_best(chosen["epoch"])
    frozen_path = RESULT / "frozen_b20_config.json"
    best_sha = sha256(CHECKPOINTS / "best_et.pth")
    frozen = {"experiment": "B20", "best_epoch": chosen["epoch"], "checkpoint_sha256": best_sha,
        "threshold": THRESHOLD, "loss": config["loss"], "pos_weight": POS_WEIGHT,
        "selection": config["selection"], "config_sha256": sha256(RESULT / "config.json"),
        "code_hashes": config["code_hashes"], "local_git_commit": git("rev-parse", "HEAD"),
        "B14_sha256": B14_SHA, "B9star_sha256": b14.B9_SHA, "test_scans_accessed": 0}
    if frozen_path.exists():
        if json.loads(frozen_path.read_text()) != frozen:
            raise RuntimeError("B20 frozen selection changed")
    else:
        write_json(frozen_path, frozen)
        frozen_path.chmod(0o444)
    model, _ = fresh_model()
    payload = torch.load(CHECKPOINTS / "best_et.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    _, development = trainval_data()
    _, transform, _, _ = get_transformations((224, 224, 144))
    metrics, rows, calibration = validate(model, development, transform, a, "frozen_B20_diagnostics", calibration=True)
    if abs(metrics["ET"] - chosen["ET"]) > 1e-6:
        raise RuntimeError("B20 best-checkpoint metric reproduction failure")
    baseline = json.loads((RESULT / "epoch0_validation.json").read_text())["metrics"]
    with (RESULT / "epoch0_per_case_metrics.csv").open(newline="") as handle:
        old = {r["case_ID"]: r for r in csv.DictReader(handle)}
    for row in rows:
        row["B14_Dice"] = float(old[row["case_ID"]]["Dice"])
        row["delta_vs_B14_Dice"] = row["Dice"] - row["B14_Dice"]
    write_csv(RESULT / "per_case_metrics.csv", rows)
    def comparison(subset):
        deltas = [r["delta_vs_B14_Dice"] for r in subset if np.isfinite(r["delta_vs_B14_Dice"])]
        return {"wins": sum(d > 1e-12 for d in deltas), "ties": sum(abs(d) <= 1e-12 for d in deltas),
                "losses": sum(d < -1e-12 for d in deltas)}
    write_json(RESULT / "calibration_diagnostic.json", {"B14": json.loads((RESULT / "b14_calibration_diagnostic.json").read_text()),
        "B20": calibration, "diagnostic_only": True, "probabilities_recalibrated": False})
    first, second = integrity()
    write_json(RESULT / "b14_integrity_after.json", first)
    write_json(RESULT / "b9star_integrity_after.json", second)
    check_protocol()
    delta = {key: metrics[key]-baseline[key] for key in ("ET", "precision", "recall", "small_ET", "medium_ET", "large_ET", "SurfaceDice2mm", "HD95", "TP", "FP", "FN", "hardest_quartile_ET")}
    summary = {"status": "completed", "set_role": "development/model-selection", "best_epoch": chosen["epoch"],
        "stop_epoch": state["epoch"], "stopped_by": state["stopped_by"], **metrics,
        "B14": baseline, "delta_B20_minus_B14": delta, "delta_B20_minus_B16_ET": metrics["ET"]-B16_ET,
        "small_ET_comparison": comparison([r for r in rows if r["ET_size_stratum"] == "small"]),
        "all_case_comparison": comparison(rows), "amp_overflows": state["overflow_total"],
        "optimizer_steps_skipped": state["skip_total"], "actual_optimizer_steps": state["optimizer_steps"],
        "peak_vram": max(r["peak_vram"] for r in state["history"]), "training_seconds": sum(r["seconds"] for r in state["history"]),
        "tests": test_suite_passed(), "B14_hash_unchanged": True, "B9star_hash_unchanged": True,
        "frozen_config_sha256": sha256(frozen_path), "test_scans_accessed": 0,
        "current_meaningful_champion": "B20" if metrics["ET"]-B16_ET >= .0005 else "B16",
        "champion_rule": "retain B16 unless improvement >=0.0005 (consistent with B19 meaningful-gain rule)",
        "reproducibility_disclosure": DISCLOSURE}
    write_json(RESULT / "summary.json", summary)
    final_report(summary)
    status("completed", best_epoch=chosen["epoch"], ET=metrics["ET"], stop_epoch=state["epoch"])


def final_report(s):
    b = s["B14"]
    delta = s["delta_B20_minus_B14"]
    comparison = [
        ("B9*", .895500123500824, .9154942173109509, .918197890561901, .8426420621869674),
        ("B14", b["ET"], b["precision"], b["recall"], b["small_ET"]),
        ("B16", B16_ET, .916373961715808, .922830682603654, .8487108385113233),
        ("B19*", B19_ET, .9086607945022561, .9305327368344215, .8488829024192202),
        ("B20", s["ET"], s["precision"], s["recall"], s["small_ET"]),
    ]
    table = "\n".join(f"| {name} | {et:.8f} | {precision:.8f} | {recall:.8f} | {small:.8f} |" for name, et, precision, recall, small in comparison)
    interpretation = ("The B20 continued fine-tuning run improved ET relative to the frozen B14 specialist." if s["ET"] > b["ET"]
                      else "The paper-derived ET weighting did not transfer beneficially to the already-specialized B14 model.")
    report = f"""# B20 development result

{DISCLOSURE}

Paper: Sadique et al., MICCAI 2026 BraTS-GoAT, section 3.5. Official repository commit `{SOURCE_COMMIT}`, MIT license.

| Model | ET | Precision | Recall | Small ET |
|---|---:|---:|---:|---:|
{table}

B19 is a development diagnostic and did not satisfy the predefined champion qualification rule.

B20 minus B14 ET: {delta['ET']:+.8f}; B20 minus B16 ET: {s['delta_B20_minus_B16_ET']:+.8f}.
Best epoch: {s['best_epoch']}; stop epoch: {s['stop_epoch']}; stopping condition: {s['stopped_by']}.

Small/medium/large ET: {s['small_ET']:.8f} / {s['medium_ET']:.8f} / {s['large_ET']:.8f}.
Their changes relative to B14: {delta['small_ET']:+.8f} / {delta['medium_ET']:+.8f} / {delta['large_ET']:+.8f}.
Small-case wins/ties/losses: {s['small_ET_comparison']}.
TP/FP/FN: {s['TP']} / {s['FP']} / {s['FN']}; changes: {delta['TP']:+d} / {delta['FP']:+d} / {delta['FN']:+d}.
Surface Dice @2mm: {s['SurfaceDice2mm']:.8f}; HD95: {s['HD95']:.6f}; hardest fixed B9* quartile ET: {s['hardest_quartile_ET']:.8f}.

## Interpretation and limits

{interpretation} Architecture, preprocessing, split, augmentation, optimizer settings, and threshold were preserved.
This is continued training from B14 with fresh optimizer moments and a 60-epoch budget. Without a matched Dice-only continuation,
the entire difference cannot be attributed causally to positive weighting alone. The B20 objective also adds BCE relative to B14.
The Sadique main table does not contain a clean unweighted-versus-weighted ResEnc ablation, so no isolated effect size for weight 2.0 is inferred.
Class-imbalance benefit should be assessed from the small/medium strata above, not inferred from aggregate ET alone.

All scores are development/model-selection estimates. Test scans accessed: 0. The sealed test was not opened.
Calibration means and probability quantiles are in calibration_diagnostic.json; negative quantiles carry explicit <1e-6 histogram intervals.
B14/B9* hashes unchanged: YES/YES. No further loss-weight trial, ensemble, or B21 was launched.

Current meaningful champion: {s['current_meaningful_champion']}.
"""
    (RESULT / "final_report.md").write_text(report)
    tests = s["tests"]
    emit(f"""B20 COMPLETE
SOURCE: Sadique et al.; A Systematic Evaluation of Learning Strategies for Generalizable Brain Tumor Segmentation Across Heterogeneous Tumor Populations; MICCAI 2026 BraTS-GoAT
PAPER METHOD: region-based Dice + BCE; ET positive BCE weight=2.0
ADAPTATION: standalone B14-initialized ET specialist; background=1.0; positive_ET=2.0
OFFICIAL REPO: https://github.com/shiblyg/generalizable-brain-tumor-seg
commit={SOURCE_COMMIT} license=MIT exact_ET_weighted_trainer_released=NO
B14: ET={b['ET']:.8f} precision={b['precision']:.8f} recall={b['recall']:.8f} small={b['small_ET']:.8f}
B20: ET={s['ET']:.8f} precision={s['precision']:.8f} recall={s['recall']:.8f} small={s['small_ET']:.8f} surface2mm={s['SurfaceDice2mm']:.8f} HD95={s['HD95']:.6f}
DELTA B20-B14: ET={delta['ET']:+.8f} precision={delta['precision']:+.8f} recall={delta['recall']:+.8f} small={delta['small_ET']:+.8f}
B16 champion ET={B16_ET:.8f}; B20-B16={s['delta_B20_minus_B16_ET']:+.8f}
ET > B14={'YES' if s['ET']>b['ET'] else 'NO'}; ET > B16={'YES' if s['ET']>B16_ET else 'NO'}
ET >=0.8995={'YES' if s['ET']>=.8995 else 'NO'}; ET >=0.9000={'YES' if s['ET']>=.9 else 'NO'}
Best epoch={s['best_epoch']} Stop epoch={s['stop_epoch']}
Tests={tests['tests']-tests['skipped']}/{tests['tests']-tests['skipped']} passed; skipped={tests['skipped']}
AMP overflows={s['amp_overflows']} Peak VRAM={s['peak_vram']}
Test scans accessed=0 B14 hash unchanged=YES B9star hash unchanged=YES
CURRENT MEANINGFUL CHAMPION={s['current_meaningful_champion']}""")


def main():
    a = arguments()
    if a.num_workers != 0:
        raise RuntimeError("B20 uses num-workers=0 to support exact epoch-boundary RNG restoration")
    RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if a.stage != "preflight" and not torch.cuda.is_available():
                raise RuntimeError("CUDA required")
            if a.stage == "pipeline":
                check_protocol()
                test_suite_passed()
                for phase, operation in (("epoch0", epoch0), ("audit", loss_audit), ("stress", stress), ("training", train)):
                    status(phase)
                    operation(a)
                    release_memory()
            else:
                {"preflight": preflight, "epoch0": lambda: epoch0(a), "audit": lambda: loss_audit(a),
                 "stress": lambda: stress(a), "full": lambda: train(a), "finalize": lambda: finalize(a)}[a.stage]()
        except Exception as exc:
            status("failed", error=str(exc), traceback=traceback.format_exc())
            emit(f"B20 FAILED: {exc}")
            raise


if __name__ == "__main__":
    main()
