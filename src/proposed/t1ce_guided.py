"""B5 T1ce-guided, zero-gated ET refinement on a frozen B0 SegResNet."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from .et_refinement import ETRefinementHead
from .letr_seg import LETRSeg


class T1ceFeatureStem(nn.Module):
    """Small full-resolution stem for the already transformed T1ce channel."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=8),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=8),
            nn.ReLU(inplace=True),
        )

    def forward(self, t1ce: torch.Tensor) -> torch.Tensor:
        if t1ce.ndim != 5 or t1ce.shape[1] != 1:
            raise ValueError("T1ce stem expects [B,1,D,H,W]")
        return self.net(t1ce)


class T1ceGuidedLETRSeg(LETRSeg):
    """B5: frozen B0 plus fresh T1ce stem and fresh ET-only adapter."""

    def __init__(self, *, gate_init: float = 0.0) -> None:
        super().__init__(gate_init=gate_init)
        self.t1ce_stem = T1ceFeatureStem()
        self.et_refinement = ETRefinementHead(feature_channels=16 + 8)
        self.name = "LETR-Seg-B5-T1ce-guided"
        self.last_shape_trace: dict[str, tuple[int, ...]] | None = None

    @staticmethod
    def extract_t1ce(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 5 or image.shape[1] != 4:
            raise ValueError("B5 expects MRI input [B,4,D,H,W]")
        return image[:, 0:1]

    @staticmethod
    def align_t1ce_features(
        features: torch.Tensor, spatial_shape: tuple[int, int, int]
    ) -> torch.Tensor:
        if tuple(features.shape[2:]) == tuple(spatial_shape):
            return features
        return functional.interpolate(
            features, size=spatial_shape, mode="trilinear", align_corners=False
        )

    def refinement_residual(
        self,
        decoder_feature: torch.Tensor,
        baseline_logits: torch.Tensor,
        t1ce: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t1ce_features = self.align_t1ce_features(
            self.t1ce_stem(t1ce), tuple(decoder_feature.shape[2:])
        )
        combined = torch.cat((decoder_feature, t1ce_features), dim=1)
        residual = self.et_refinement(combined, baseline_logits)
        self.last_shape_trace = {
            "t1ce": tuple(t1ce.shape),
            "t1ce_features": tuple(t1ce_features.shape),
            "decoder_features": tuple(decoder_feature.shape),
            "baseline_probabilities": tuple(baseline_logits.shape),
            "adapter_concat": (
                baseline_logits.shape[0], combined.shape[1] + 3,
                *combined.shape[2:],
            ),
            "residual": tuple(residual.shape),
        }
        return residual, t1ce_features

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._decoder_feature = None
        baseline_logits = self.backbone(image)
        if self._decoder_feature is None:
            raise RuntimeError("Final decoder feature hook did not run")
        residual, t1ce_features = self.refinement_residual(
            self._decoder_feature, baseline_logits, self.extract_t1ce(image)
        )
        gate = torch.tanh(self.gamma)
        output = torch.cat(
            (
                baseline_logits[:, 0:1] + gate * residual,
                baseline_logits[:, 1:2],
                baseline_logits[:, 2:3],
            ),
            dim=1,
        )
        if self.record_diagnostics:
            detached_residual = residual.detach().float()
            detached_t1ce = t1ce_features.detach().float()
            self.last_residual_stats = {
                "gamma": float(self.gamma.detach()),
                "tanh_gamma": float(gate.detach()),
                "et_residual_mean": float(detached_residual.mean()),
                "et_residual_std": float(detached_residual.std()),
                "et_residual_abs_mean": float(detached_residual.abs().mean()),
                "et_residual_max_abs": float(detached_residual.abs().max()),
                "t1ce_feature_mean": float(detached_t1ce.mean()),
                "t1ce_feature_std": float(detached_t1ce.std()),
                "t1ce_feature_abs_mean": float(detached_t1ce.abs().mean()),
            }
        return output

    def freeze_for_b5(self) -> None:
        self.freeze_backbone_for_b1()
        for parameter in self.t1ce_stem.parameters():
            parameter.requires_grad_(True)

    def diagnostics(self) -> dict[str, Any]:
        values = super().diagnostics()
        return {
            **values,
            "t1ce_feature_mean": values.get("t1ce_feature_mean"),
            "t1ce_feature_std": values.get("t1ce_feature_std"),
            "t1ce_feature_abs_mean": values.get("t1ce_feature_abs_mean"),
        }

    @property
    def t1ce_stem_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.t1ce_stem.parameters())

    @property
    def adapter_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.et_refinement.parameters())
