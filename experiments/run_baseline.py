"""Run faithful SegResNet smoke, tiny-overfit, or full-training stages."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from monai.data import CacheDataset, DataLoader
from monai.losses import DiceLoss
from monai.utils import set_determinism

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "baseline/from-segmentation-to-explanation"
sys.path.insert(0, str(UPSTREAM))

from src.models.segresnet import SegResNet
from src.modules.preprocessing import get_transformations
from src.modules.training import training_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "tiny-overfit", "full"))
    parser.add_argument("--manifest", type=Path, default=PROJECT / "results/split_manifest.csv")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tiny-steps", type=int, default=40)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(manifest: Path, split: str) -> list[dict[str, Any]]:
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    return [
        {
            "image": [row[name] for name in ("t1c", "t1n", "t2f", "t2w")],
            "label": row["seg"],
            "subject": row["scan_id"],
        }
        for row in rows
    ]


def model_parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def make_paths(stage: str) -> tuple[Path, Path, Path]:
    checkpoint = PROJECT / f"checkpoints/baseline_segmentation/{stage}"
    reports = PROJECT / f"results/baseline_reproduction/{stage}/reports"
    logs = PROJECT / f"results/baseline_reproduction/{stage}/logs"
    for path in (checkpoint, reports, logs):
        path.mkdir(parents=True, exist_ok=True)
    return checkpoint, reports, logs


def run_training_stage(args: argparse.Namespace, smoke: bool) -> None:
    train = load_split(args.manifest, "train")
    val = load_split(args.manifest, "val")
    if smoke:
        train, val = train[:4], val[:1]
    model = SegResNet(in_channels=4, out_channels=3)
    train_transform, eval_transform, _, post_transform = get_transformations((224, 224, 144))
    checkpoint, reports, logs = make_paths("smoke" if smoke else "run_001")
    epochs = 1 if smoke else 100
    start = time.perf_counter()
    metrics = training_model(
        model=model,
        data=[train, val],
        transforms=[train_transform, eval_transform, post_transform],
        epochs=epochs,
        device="cuda",
        paths=[str(checkpoint), str(reports), str(logs)],
        early_stopping=10,
        num_workers=0 if smoke else args.num_workers,
        ministep=2 if smoke else 12,
        write_to_file=True,
        verbose=smoke,
    )
    last_path = checkpoint / "SegResNet_last.pth"
    torch.save(model.state_dict(), last_path)
    best_path = checkpoint / "SegResNet_best.pth"
    reloaded = SegResNet(in_channels=4, out_channels=3)
    reloaded.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    payload = {
        "stage": "smoke" if smoke else "full",
        "upstream_commit": "78f9bff7a83cfba9fb2cb83eb50e2bffddc1b936",
        "manifest_sha256": sha256(args.manifest),
        "seed": 3,
        "model": "SegResNet",
        "parameters": model_parameter_count(model),
        "train_cases": len(train),
        "validation_cases": len(val),
        "epochs_requested": epochs,
        "epochs_completed": len(metrics[0]),
        "best_validation_mean_dice": max(metrics[3]),
        "best_epoch": metrics[3].index(max(metrics[3])) + 1,
        "final_train_loss": metrics[0][-1],
        "final_validation_loss": metrics[1][-1],
        "elapsed_seconds": time.perf_counter() - start,
        "finite_losses": bool(torch.isfinite(torch.tensor(metrics[0] + metrics[1])).all()),
        "checkpoint_reload_verified": True,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256(best_path),
        "last_checkpoint": str(last_path),
        "last_checkpoint_sha256": sha256(last_path),
    }
    output = reports.parent / "summary.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


def run_tiny_overfit(args: argparse.Namespace) -> None:
    train = load_split(args.manifest, "train")[:2]
    model = SegResNet(in_channels=4, out_channels=3).cuda().train()
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    dataset = CacheDataset(train, transform=train_transform, cache_rate=1.0, num_workers=0)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), 1e-4, weight_decay=1e-5)
    loss_function = DiceLoss(
        smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True
    )
    scaler = torch.amp.GradScaler("cuda")
    history: list[dict[str, float | int]] = []
    iterator = iter(loader)
    for step in range(args.tiny_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["image"].cuda(non_blocking=True)
        labels = batch["label"].cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_function(model(images), labels)
        if step in {0, 1, 2, 5, 10, 20, args.tiny_steps}:
            history.append({"step": step, "loss": float(loss.detach())})
            print(f"step={step:03d} loss={float(loss.detach()):.6f}", flush=True)
        if step < args.tiny_steps:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    initial, final = float(history[0]["loss"]), float(history[-1]["loss"])
    payload = {
        "scope": "two training cases only; mechanical overfit check",
        "subjects": [item["subject"] for item in train],
        "steps": args.tiny_steps,
        "loss_history": history,
        "initial_loss": initial,
        "final_loss": final,
        "relative_loss_drop": (initial - final) / initial,
        "finite": bool(
            torch.isfinite(torch.tensor([item["loss"] for item in history])).all()
        ),
    }
    output = PROJECT / "results/baseline_reproduction/tiny_overfit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if final >= initial:
        raise RuntimeError("Tiny-overfit loss did not decrease")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the segmentation reproduction")
    set_determinism(seed=3)
    random.seed(3)
    if args.mode == "tiny-overfit":
        run_tiny_overfit(args)
    else:
        run_training_stage(args, smoke=args.mode == "smoke")


if __name__ == "__main__":
    main()
