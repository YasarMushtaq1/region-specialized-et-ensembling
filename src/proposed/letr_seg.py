"""Baseline-preserving Longitudinally Regularized ET-Refinement SegResNet."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.segresnet import SegResNet
from .et_refinement import ETRefinementHead

EXPECTED_BASELINE_SHA256 = "9f856005305e19dbb9373fd31e1b0d8e00aa0b4a6e6271b8ec19cccd814df939"
# Baseline SegResNet weights; override with the BASELINE_CHECKPOINT environment variable.
DEFAULT_BASELINE_CHECKPOINT = Path(
    os.environ.get(
        "BASELINE_CHECKPOINT",
        Path(__file__).resolve().parents[2] / "checkpoints/segresnet_baseline/SegResNet_best.pth",
    )
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_verified_baseline_checkpoint(
    model: nn.Module,
    checkpoint: str | Path = DEFAULT_BASELINE_CHECKPOINT,
    expected_sha256: str = EXPECTED_BASELINE_SHA256,
) -> str:
    """Verify and load the frozen run_004 state dict into a SegResNet-compatible model."""
    path = Path(checkpoint)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"Baseline checkpoint SHA256 mismatch: {actual}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return actual


class LETRSeg(nn.Module):
    """Official SegResNet plus a zero-gated ET-only residual refinement head."""

    def __init__(
        self,
        backbone: SegResNet | None = None,
        *,
        refine_et: bool = True,
        gate_init: float = 0.0,
        refinement_hidden_channels: tuple[int, int] = (16, 8),
    ) -> None:
        super().__init__()
        self.backbone = backbone or SegResNet(in_channels=4, out_channels=3)
        self.refine_et = refine_et
        self.gamma = nn.Parameter(torch.tensor(float(gate_init)))
        self.et_refinement = ETRefinementHead(
            feature_channels=self.backbone.init_filters,
            hidden_channels=refinement_hidden_channels,
        )
        self.name = "LETR-Seg"
        self._decoder_feature: torch.Tensor | None = None
        final_output_conv = self.backbone.conv_final[-1]
        self._feature_hook = final_output_conv.register_forward_pre_hook(self._capture_feature)
        self.last_residual_stats: dict[str, float] | None = None
        self.record_diagnostics = True
        self._backbone_frozen = False

    def _capture_feature(self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        self._decoder_feature = inputs[0]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._decoder_feature = None
        baseline_logits = self.backbone(image)
        if not self.refine_et:
            self.last_residual_stats = None
            return baseline_logits
        if self._decoder_feature is None:
            raise RuntimeError("Final decoder feature hook did not run")
        residual = self.et_refinement(self._decoder_feature, baseline_logits)
        gate = torch.tanh(self.gamma)
        et_refined = baseline_logits[:, 0:1] + gate * residual
        output = torch.cat((et_refined, baseline_logits[:, 1:2], baseline_logits[:, 2:3]), dim=1)
        if self.record_diagnostics:
            detached = residual.detach().float()
            self.last_residual_stats = {
                "gamma": float(self.gamma.detach()),
                "tanh_gamma": float(gate.detach()),
                "et_residual_mean": float(detached.mean()),
                "et_residual_std": float(detached.std()),
                "et_residual_abs_mean": float(detached.abs().mean()),
                "et_residual_max_abs": float(detached.abs().max()),
            }
        return output

    def freeze_backbone_for_b1(self) -> None:
        """Freeze the complete baseline and keep its dropout/inference behavior stable."""
        self._backbone_frozen = True
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        for parameter in self.et_refinement.parameters():
            parameter.requires_grad_(True)
        self.gamma.requires_grad_(True)

    def train(self, mode: bool = True) -> "LETRSeg":
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def load_baseline(self, checkpoint: str | Path = DEFAULT_BASELINE_CHECKPOINT) -> str:
        return load_verified_baseline_checkpoint(self.backbone, checkpoint)

    def diagnostics(self) -> dict[str, Any]:
        return self.last_residual_stats or {
            "gamma": float(self.gamma.detach()),
            "tanh_gamma": float(torch.tanh(self.gamma.detach())),
            "et_residual_mean": None,
            "et_residual_std": None,
            "et_residual_abs_mean": None,
            "et_residual_max_abs": None,
        }

    @property
    def backbone_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.backbone.parameters())

    @property
    def refinement_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.et_refinement.parameters()) + self.gamma.numel()
