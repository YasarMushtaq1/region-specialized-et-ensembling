"""Real-data LETR-Seg smoke test and CUDA memory profile; not a training run."""

from __future__ import annotations

import csv
import gc
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.losses import DiceLoss
from monai.utils import set_determinism

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.models.segresnet import SegResNet
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed import LETRSeg, change_aware_temporal_loss, hierarchy_consistency_loss
from src.proposed.letr_seg import load_verified_baseline_checkpoint
from src.proposed.paired_data import get_paired_train_transform, paired_item, read_csv, scan_item


def cuda_profile() -> dict[str, int]:
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def move_sample(sample: dict[str, Any], image_key: str = "image", label_key: str = "label") -> tuple[torch.Tensor, torch.Tensor]:
    return sample[image_key].unsqueeze(0).cuda(), sample[label_key].unsqueeze(0).cuda()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    set_determinism(seed=3)
    random.seed(3)
    train_rows = read_csv(PROJECT / "data/splits/train.csv")
    val_rows = read_csv(PROJECT / "data/splits/val.csv")
    pair_rows = read_csv(PROJECT / "data/metadata/longitudinal_pairs_train.csv")[:2]
    train_transform, eval_transform, _, _ = get_transformations((224, 224, 144))
    paired_transform = get_paired_train_transform((224, 224, 144))
    loss_function = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)

    # Baseline single-scan training memory profile.
    first_sample = train_transform(scan_item(train_rows[0], PROJECT))
    image, label = move_sample(first_sample)
    baseline = SegResNet(in_channels=4, out_channels=3).cuda().train()
    load_verified_baseline_checkpoint(baseline)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda"):
        baseline_loss = loss_function(baseline(image), label)
    baseline_loss.backward()
    baseline_memory = cuda_profile()
    del baseline, baseline_loss, image, label, first_sample
    gc.collect()
    torch.cuda.empty_cache()

    # Disposable LETR-Seg smoke optimization.
    model = LETRSeg().cuda().train()
    model.load_baseline()
    optimizer = torch.optim.Adam(model.parameters(), 1e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    normal_losses = []
    gamma_gradient = None
    residual_gradient_after_gate = None
    torch.cuda.reset_peak_memory_stats()
    for index, row in enumerate(train_rows[:2]):
        sample = train_transform(scan_item(row, PROJECT))
        image, label = move_sample(sample)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = loss_function(model(image), label)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if index == 0:
            gamma_gradient = float(model.gamma.grad.detach())
        else:
            gradients = [p.grad for p in model.et_refinement.parameters() if p.grad is not None]
            residual_gradient_after_gate = float(sum(g.detach().abs().sum() for g in gradients))
        scaler.step(optimizer)
        scaler.update()
        normal_losses.append(float(loss.detach()))
        del sample, image, label, loss
    letr_single_memory = cuda_profile()

    pair_losses = []
    temporal_losses = []
    hierarchy_losses = []
    stable_voxel_counts = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for pair in pair_rows:
        transformed = paired_transform(paired_item(pair, train_rows, PROJECT))
        anchor_image, anchor_label = move_sample(transformed, "anchor_image", "anchor_label")
        companion_image, companion_label = move_sample(transformed, "companion_image", "companion_label")
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            anchor_logits = model(anchor_image)
            companion_logits = model(companion_image)
            segmentation = loss_function(anchor_logits, anchor_label)
            temporal, valid_count = change_aware_temporal_loss(
                torch.sigmoid(anchor_logits), torch.sigmoid(companion_logits),
                anchor_label, companion_label, return_valid_count=True,
            )
            hierarchy = hierarchy_consistency_loss(torch.sigmoid(anchor_logits))
            total = segmentation + 0.1 * temporal + 0.1 * hierarchy
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        finite_gradients = all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        if not finite_gradients:
            raise RuntimeError("Non-finite paired gradients")
        scaler.step(optimizer)
        scaler.update()
        pair_losses.append(float(total.detach()))
        temporal_losses.append(float(temporal.detach()))
        hierarchy_losses.append(float(hierarchy.detach()))
        stable_voxel_counts.append(valid_count)
        del transformed, anchor_image, anchor_label, companion_image, companion_label
        del anchor_logits, companion_logits, segmentation, temporal, hierarchy, total
        gc.collect()
    letr_pair_memory = cuda_profile()

    model.eval()
    validation_losses = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for row in val_rows[:2]:
            sample = eval_transform(scan_item(row, PROJECT))
            image, label = move_sample(sample)
            logits = inference(image, "cuda", model)
            validation_losses.append(float(loss_function(logits, label)))
            del sample, image, label, logits
    validation_memory = cuda_profile()

    values = normal_losses + pair_losses + temporal_losses + hierarchy_losses + validation_losses
    payload = {
        "status": "passed",
        "single_training_scans": [row["scan_id"] for row in train_rows[:2]],
        "paired_training_patients": [row["patient_group_id"] for row in pair_rows],
        "validation_scans": [row["scan_id"] for row in val_rows[:2]],
        "normal_segmentation_losses": normal_losses,
        "paired_total_losses": pair_losses,
        "temporal_losses": temporal_losses,
        "hierarchy_losses": hierarchy_losses,
        "stable_voxel_counts": stable_voxel_counts,
        "zero_valid_temporal_pairs": sum(count == 0 for count in stable_voxel_counts),
        "gamma_gradient_at_zero": gamma_gradient,
        "gamma_gradient_finite": bool(np.isfinite(gamma_gradient)),
        "gamma_gradient_nonzero": bool(abs(gamma_gradient) > 0),
        "residual_head_gradient_after_gate": residual_gradient_after_gate,
        "residual_head_gradient_finite": bool(np.isfinite(residual_gradient_after_gate)),
        "residual_head_gradient_nonzero": bool(residual_gradient_after_gate > 0),
        "all_losses_finite": bool(np.isfinite(values).all()),
        "amp": True,
        "optimizer": "Adam(lr=1e-4, weight_decay=1e-5)",
        "baseline_single_scan": baseline_memory,
        "letr_single_scan": letr_single_memory,
        "letr_paired_training": letr_pair_memory,
        "letr_validation_inference": validation_memory,
        "baseline_parameters": model.backbone_parameter_count,
        "refinement_parameters": model.refinement_parameter_count,
        "letr_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "test_volumes_accessed": 0,
        "full_training_started": False,
    }
    output = PROJECT / "results/proposed_method/smoke_and_memory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    required = (
        payload["all_losses_finite"] and payload["gamma_gradient_finite"]
        and payload["gamma_gradient_nonzero"] and payload["residual_head_gradient_finite"]
        and payload["residual_head_gradient_nonzero"]
    )
    if not required:
        raise RuntimeError("LETR-Seg smoke test failed")


if __name__ == "__main__":
    main()
