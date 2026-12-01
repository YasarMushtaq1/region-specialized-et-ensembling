"""Boundary-band supervision for the ET output of LETR-Seg."""

from __future__ import annotations

import torch
from torch.nn import functional as F


BOUNDARY_RADIUS = 2
BOUNDARY_KERNEL_SIZE = 2 * BOUNDARY_RADIUS + 1


def et_boundary_band(target_et: torch.Tensor, radius: int = BOUNDARY_RADIUS) -> torch.Tensor:
    """Return the symmetric binary 3D band D_r(Y) - E_r(Y)."""
    if target_et.ndim != 5 or target_et.shape[1] != 1:
        raise ValueError("Expected ET target with shape [B, 1, D, H, W]")
    if radius < 0:
        raise ValueError("Boundary radius must be non-negative")
    target = (target_et.float() > 0.5).float()
    if radius == 0:
        return torch.zeros_like(target)
    kernel_size = 2 * radius + 1
    dilated = F.max_pool3d(
        target, kernel_size=kernel_size, stride=1, padding=radius
    )
    eroded = 1.0 - F.max_pool3d(
        1.0 - target, kernel_size=kernel_size, stride=1, padding=radius
    )
    return (dilated - eroded).clamp_(0.0, 1.0)


def et_boundary_loss(
    refined_et_logits: torch.Tensor,
    target_et: torch.Tensor,
    radius: int = BOUNDARY_RADIUS,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Mean per-case BCE-with-logits inside the ground-truth ET boundary band."""
    if refined_et_logits.shape != target_et.shape:
        raise ValueError("ET logits and target must have identical shapes")
    band = et_boundary_band(target_et, radius=radius).float()
    device_type = refined_et_logits.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        voxel_bce = F.binary_cross_entropy_with_logits(
            refined_et_logits.float(), target_et.float(), reduction="none"
        )
        reduce_dimensions = tuple(range(1, band.ndim))
        boundary_voxels = band.sum(dim=reduce_dimensions)
        weighted_bce = (voxel_bce * band).sum(dim=reduce_dimensions)
        per_case = torch.where(
            boundary_voxels > 0,
            weighted_bce / (boundary_voxels + epsilon),
            torch.zeros_like(weighted_bce),
        )
        return per_case.mean()


def boundary_voxel_counts(
    target_et: torch.Tensor, radius: int = BOUNDARY_RADIUS
) -> torch.Tensor:
    """Return one FP32 boundary-voxel count per case."""
    band = et_boundary_band(target_et, radius=radius)
    return band.sum(dim=tuple(range(1, band.ndim)), dtype=torch.float32)
