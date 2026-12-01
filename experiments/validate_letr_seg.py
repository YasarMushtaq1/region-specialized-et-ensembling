"""Verify real-volume zero-gate equivalence against frozen run_004."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import torch
from monai.data import CacheDataset, DataLoader
from monai.utils import set_determinism

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.models.segresnet import SegResNet
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.letr_seg import LETRSeg, load_verified_baseline_checkpoint


def data_item(row: dict[str, str]) -> dict[str, object]:
    def path(column: str) -> str:
        value = Path(row[column])
        return str(value if value.is_absolute() else PROJECT / value)
    return {
        "image": [path(column) for column in ("t1ce_path", "t1_path", "flair_path", "t2_path")],
        "label": path("seg_path"),
        "subject": row["scan_id"],
    }


def main() -> None:
    set_determinism(seed=3)
    random.seed(3)
    with (PROJECT / "data/splits/val.csv").open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    _, eval_transform, _, _ = get_transformations((224, 224, 144))
    dataset = CacheDataset([data_item(row)], transform=eval_transform, cache_rate=1.0, num_workers=1, progress=False)
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)))
    image = batch["image"].cuda()

    baseline = SegResNet(in_channels=4, out_channels=3).cuda().eval()
    baseline_hash = load_verified_baseline_checkpoint(baseline)
    with torch.no_grad():
        baseline_logits = inference(image, "cuda", baseline).float().cpu()
    del baseline
    torch.cuda.empty_cache()

    proposed = LETRSeg().cuda().eval()
    proposed_hash = proposed.load_baseline()
    with torch.no_grad():
        proposed_logits = inference(image, "cuda", proposed).float().cpu()
    differences = (proposed_logits - baseline_logits).abs().flatten(start_dim=2).amax(dim=2)[0]
    payload = {
        "subject": row["scan_id"],
        "baseline_checkpoint_verified": baseline_hash == proposed_hash,
        "baseline_sha256": baseline_hash,
        "gamma": float(proposed.gamma.detach()),
        "tanh_gamma": float(torch.tanh(proposed.gamma.detach())),
        "ET_max_absolute_logit_difference": float(differences[0]),
        "TC_max_absolute_logit_difference": float(differences[1]),
        "WT_max_absolute_logit_difference": float(differences[2]),
        "tolerance": 1e-6,
        "equivalence_passed": bool(torch.all(differences <= 1e-6)),
        "test_volumes_accessed": 0,
    }
    output = PROJECT / "results/proposed_method/baseline_equivalence.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["equivalence_passed"]:
        raise RuntimeError("LETR-Seg is not baseline-equivalent at gamma=0")


if __name__ == "__main__":
    main()
