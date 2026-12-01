"""ET-only Cross-Scale Dual Fusion (CSDF) refinement for frozen B9*.

The CSDF equations and convolution settings follow Jin et al., SwinCLNet,
Scientific Reports (2026), DOI 10.1038/s41598-025-31937-8.  The feature
mapping and gated residual integration are project-specific adaptations.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .b9_regional_et import B9RegionalET

CSDF_LR = 0.00016608642926442115
EXISTING_ET_LR = 0.000016608642926442115
WEIGHT_DECAY = 0.008403019628403166


class CSDFBlock(nn.Module):
    """SwinCLNet CSDF equation mapped to a pair of adjacent 3-D features."""

    def __init__(self, low_channels: int, high_channels: int) -> None:
        super().__init__()
        self.refine_conv = nn.Conv3d(low_channels, high_channels, 3, 1, 1, dilation=1, bias=False)
        self.refine_norm = nn.InstanceNorm3d(high_channels, affine=True)
        self.merge_conv = nn.Conv3d(2 * high_channels, high_channels, 3, 1, 1, dilation=1, bias=False)
        self.merge_norm = nn.InstanceNorm3d(high_channels, affine=True)
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=False)

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        refined = F.interpolate(low, size=high.shape[2:], mode="trilinear", align_corners=False)
        refined = self.refine_norm(self.refine_conv(refined))
        return self.activation(self.merge_norm(self.merge_conv(torch.cat((refined, high), dim=1))))


class ETCSDFPath(nn.Module):
    """Progressive deep(64)->intermediate(32)->guided-high(16) CSDF path."""

    def __init__(self) -> None:
        super().__init__()
        self.deep_to_intermediate = CSDFBlock(64, 32)
        self.intermediate_to_high = CSDFBlock(32, 16)
        self.output_projection = nn.Conv3d(16, 1, 1)

    def forward(self, deep: torch.Tensor, intermediate: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            value = checkpoint(self.deep_to_intermediate, deep, intermediate, use_reentrant=False)
            value = checkpoint(self.intermediate_to_high, value, high, use_reentrant=False)
        else:
            value = self.deep_to_intermediate(deep, intermediate)
            value = self.intermediate_to_high(value, high)
        return self.output_projection(value)


class B10CSDFET(nn.Module):
    """Exact loaded B9* plus a gated, parallel, ET-only CSDF residual."""

    def __init__(self, b9star: B9RegionalET) -> None:
        super().__init__()
        self.b9star = b9star
        self.csdf = ETCSDFPath()
        self.gamma_csdf = nn.Parameter(torch.zeros(()))
        self.name = b9star.name
        self._regional_features: dict[str, torch.Tensor] = {}
        self._handles = [
            b9star.regional_et.deep_stage.register_forward_hook(self._capture("deep")),
            b9star.regional_et.intermediate_stage.register_forward_hook(self._capture("intermediate")),
            b9star.regional_et.guided_stage.register_forward_hook(self._capture("high_guided")),
        ]
        self.last_csdf_stats: dict[str, float] = {}

    def _capture(self, name: str):
        def hook(_module, _inputs, output):
            self._regional_features[name] = output
        return hook

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._regional_features = {}
        b9_logits = self.b9star(image)
        expected = {"deep", "intermediate", "high_guided"}
        if set(self._regional_features) != expected:
            raise RuntimeError(f"Incomplete B9* regional hierarchy: {sorted(self._regional_features)}")
        delta = self.csdf(self._regional_features["deep"], self._regional_features["intermediate"],
                          self._regional_features["high_guided"])
        gate = torch.tanh(self.gamma_csdf)
        et = b9_logits[:, 0:1] + gate * delta
        detached = delta.detach().float()
        self.last_csdf_stats = {"gamma_csdf": float(self.gamma_csdf.detach()), "tanh_gamma_csdf": float(gate.detach()),
                                "delta_mean": float(detached.mean()), "delta_std": float(detached.std()),
                                "delta_abs_mean": float(detached.abs().mean())}
        return torch.cat((et, b9_logits[:, 1:2], b9_logits[:, 2:3]), dim=1)

    def diagnostics(self) -> dict[str, Any]:
        return {**self.b9star.diagnostics(), **self.last_csdf_stats}


def configure_b10_trainable_scope(model: B10CSDFET) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.csdf.parameters():
        parameter.requires_grad_(True)
    model.gamma_csdf.requires_grad_(True)
    for parameter in model.b9star.regional_et.parameters():
        parameter.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if any(not (name.startswith("csdf.") or name == "gamma_csdf" or
                name.startswith("b9star.regional_et.")) for name in names):
        raise RuntimeError(f"B10 trainable scope expanded unexpectedly: {names}")
    return parameter_accounting(model)


def set_b10_train_mode(model: B10CSDFET) -> None:
    model.train()
    model.b9star.eval()
    model.b9star.regional_et.train()
    model.csdf.train()


def create_b10_optimizer(model: B10CSDFET) -> torch.optim.AdamW:
    configure_b10_trainable_scope(model)
    group_new = [model.gamma_csdf, *model.csdf.parameters()]
    group_existing = list(model.b9star.regional_et.parameters())
    first, second = {id(p) for p in group_new}, {id(p) for p in group_existing}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if first & second or first | second != trainable:
        raise RuntimeError("B10 optimizer groups overlap or do not cover trainable scope")
    return torch.optim.AdamW([
        {"params": group_new, "lr": CSDF_LR, "name": "new_csdf_and_gamma"},
        {"params": group_existing, "lr": EXISTING_ET_LR, "name": "existing_b9_regional_et"},
    ], weight_decay=WEIGHT_DECAY)


def _count(parameters: Iterable[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters)


def parameter_accounting(model: B10CSDFET) -> dict[str, int | float]:
    b9 = _count(model.b9star.parameters())
    new = _count(model.csdf.parameters()) + model.gamma_csdf.numel()
    total = _count(model.parameters())
    trainable = _count(parameter for parameter in model.parameters() if parameter.requires_grad)
    return {"B9star_total_parameters": b9, "new_B10_parameters": new, "B10_total_parameters": total,
            "total_trainable_parameters": trainable, "total_frozen_parameters": total - trainable,
            "percentage_trainable": 100.0 * trainable / total}


def parameter_manifest(model: B10CSDFET) -> list[dict[str, Any]]:
    new_ids = {id(model.gamma_csdf), *(id(p) for p in model.csdf.parameters())}
    existing_ids = {id(p) for p in model.b9star.regional_et.parameters()}
    rows = []
    for name, parameter in model.named_parameters():
        pid = id(parameter)
        group = "new_csdf_and_gamma" if pid in new_ids else (
            "existing_b9_regional_et" if pid in existing_ids else "frozen_b9star")
        lr = CSDF_LR if pid in new_ids else (EXISTING_ET_LR if pid in existing_ids else 0.0)
        rows.append({"name": name, "shape": list(parameter.shape), "parameter_count": parameter.numel(),
                     "group": group, "learning_rate": lr, "status": "trainable" if parameter.requires_grad else "frozen"})
    return rows
