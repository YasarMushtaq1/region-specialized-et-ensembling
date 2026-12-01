"""B15 contrast-aware views and exact B14 warm-start utilities."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import torch

from src.proposed.b14_et_specialist import BinaryETSpecialist, tensor_hash

CHANNEL_ORDER = ("t1c", "t1n", "t2f", "t2w")
VIEW_MASKS = {
    "full": (1, 1, 1, 1),
    "contrast": (1, 1, 0, 0),
    "contrast_flair": (1, 1, 1, 0),
}
VIEW_PROBABILITIES = {
    "full": Fraction(40, 75),
    "contrast": Fraction(30, 75),
    "contrast_flair": Fraction(5, 75),
}
VIEW_NAMES = tuple(VIEW_PROBABILITIES)
B14_FORMAT = "LETR-Seg-B14-ET-Specialist-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_b14_best_checkpoint(project: Path) -> Path:
    """Resolve, rather than guess, the checkpoint matching authoritative B14 metadata."""
    summary_path = project / "results/proposed_method/b14_et_specialist/run_001/summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "completed":
        raise RuntimeError("B14 authoritative summary is not complete")
    checkpoint_dir = project / "checkpoints/proposed_method/b14_et_specialist/run_001"
    matches: list[Path] = []
    for candidate in sorted(checkpoint_dir.glob("*.pth")):
        payload = torch.load(candidate, map_location="cpu", weights_only=False)
        metrics = payload.get("metrics", {})
        if (
            payload.get("format") == B14_FORMAT
            and payload.get("epoch") == summary["best_epoch"]
            and payload.get("best_epoch") == summary["best_epoch"]
            and abs(float(metrics.get("ET", -1)) - float(summary["ET"])) < 1e-12
        ):
            matches.append(candidate.resolve())
    if len(matches) != 1:
        raise RuntimeError(f"Expected one metadata-matching B14 checkpoint, found {matches}")
    return matches[0]


def build_from_b14_checkpoint(
    checkpoint: Path, device: str | torch.device = "cpu"
) -> tuple[BinaryETSpecialist, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != B14_FORMAT:
        raise RuntimeError("Unexpected B14 checkpoint format")
    model = BinaryETSpecialist()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    expected = payload["model_state_dict"]
    actual = model.state_dict()
    if expected.keys() != actual.keys() or any(
        tensor_hash(expected[name]) != tensor_hash(actual[name]) for name in expected
    ):
        raise RuntimeError("B14 weight load was not exact")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model.to(device), payload


def deterministic_view(epoch: int, sample_identity: str | int, seed: int = 3) -> str:
    """Categorical draw derived solely from global seed, epoch, and stable sample ID."""
    key = f"B15|{seed}|{epoch}|{sample_identity}".encode()
    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
    boundary = 0.0
    for name in VIEW_NAMES:
        boundary += float(VIEW_PROBABILITIES[name])
        if draw < boundary:
            return name
    return VIEW_NAMES[-1]


def apply_view_mask(image: torch.Tensor, view: str) -> torch.Tensor:
    if image.ndim != 5 or image.shape[1] != len(CHANNEL_ORDER):
        raise ValueError("image must have shape Bx4xDxHxW")
    if view not in VIEW_MASKS:
        raise ValueError(f"unknown B15 view: {view}")
    mask = torch.tensor(VIEW_MASKS[view], dtype=image.dtype, device=image.device).view(
        1, 4, 1, 1, 1
    )
    return image * mask


def apply_training_views(
    image: torch.Tensor, subjects: Sequence[str], epoch: int, seed: int = 3
) -> tuple[torch.Tensor, list[str]]:
    if len(subjects) != image.shape[0]:
        raise ValueError("one stable subject identity is required per sample")
    views = [deterministic_view(epoch, subject, seed) for subject in subjects]
    masked = torch.cat(
        [apply_view_mask(image[index : index + 1], view) for index, view in enumerate(views)],
        dim=0,
    )
    return masked, views


def view_sampler_audit(subjects: Sequence[str], epoch: int, seed: int = 3) -> dict[str, Any]:
    counts = {name: 0 for name in VIEW_NAMES}
    for subject in subjects:
        counts[deterministic_view(epoch, subject, seed)] += 1
    total = len(subjects)
    return {
        "epoch": epoch,
        "seed": seed,
        "counts": counts,
        "fractions": {name: counts[name] / total for name in VIEW_NAMES},
        "declared_probabilities": {
            name: float(VIEW_PROBABILITIES[name]) for name in VIEW_NAMES
        },
    }
