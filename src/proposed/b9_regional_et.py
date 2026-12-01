# Copyright 2022 NVIDIA Corporation and contributors to Regional_aware_U-NET.
# Licensed under the Apache License, Version 2.0.
#
# Modified in 2026 for an ET-only SegResNet/B7 adaptation. The original
# implementation is recorded at external_refs/Regional_aware-U-NET_rezk2026
# (official repository commit fe65cdee3e14625bb323b8e23cce868a0b901bbb).

"""Paper-derived regional ET decoder adapted to the frozen B7 hierarchy."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .b7_finetune import configure_b7_trainable_scope
from .letr_seg import LETRSeg

NEW_PATH_LR = 1e-4
B7_MODULE_LR = 1e-5
WEIGHT_DECAY = 1e-5
T1C_CHANNEL = 0
FINAL_PROJECTION_INIT_STD = 1e-9


class RezkConvLayer(nn.Module):
    """Source ConvLayer: 3D convolution, affine InstanceNorm, LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(value)))


class RezkDoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = RezkConvLayer(in_channels, out_channels)
        self.conv2 = RezkConvLayer(out_channels, out_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(value))


class RezkInputBlock(nn.Module):
    """Source InputBlock behavior, including its shared normalization layer."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.activation(self.norm(self.conv1(value)))
        return self.activation(self.norm(self.conv2(value)))


class RezkSqueezeExcitation(nn.Module):
    """Exact source recalibration formula with B9-adapted channel widths."""

    def __init__(self, input_channels: int = 32, squeeze_channels: int = 2) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv3d(squeeze_channels, input_channels, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.scale_activation = nn.Sigmoid()

    def forward(self, guidance: torch.Tensor) -> torch.Tensor:
        scale = self.avgpool(guidance)
        scale = self.activation(self.fc1(scale))
        return self.scale_activation(self.fc2(scale))


class RezkUpsampleBlock(nn.Module):
    def __init__(self, decoder_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_block = RezkDoubleConv(decoder_channels + skip_channels, out_channels)

    def forward(self, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(value, size=skip.shape[2:], mode="trilinear", align_corners=True)
        return self.conv_block(torch.cat((value, skip), dim=1))


class RezkGuidedUpsampleBlock(nn.Module):
    """Source final guided ET stage mapped from 96/64 to 32/16 channels."""

    def __init__(self) -> None:
        super().__init__()
        self.guidance_input_block_et = RezkInputBlock(1, 32)
        self.SE = RezkSqueezeExcitation(32, 2)
        self.conv_with_guidance = RezkDoubleConv(32 + 16, 16)
        self.last_guidance_stats: dict[str, float] = {}
        self.last_gate_stats: dict[str, float] = {}

    def forward(self, value: torch.Tensor, high_skip: torch.Tensor, t1c: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(value, size=high_skip.shape[2:], mode="trilinear", align_corners=True)
        guidance = self.guidance_input_block_et(t1c)
        gate = self.SE(guidance)
        value = gate * value
        output = self.conv_with_guidance(torch.cat((value, high_skip), dim=1))
        if not torch.jit.is_scripting():
            detached_guidance, detached_gate = guidance.detach().float(), gate.detach().float()
            self.last_guidance_stats = {
                "sib_mean": float(detached_guidance.mean()), "sib_std": float(detached_guidance.std()),
                "sib_abs_mean": float(detached_guidance.abs().mean()),
            }
            self.last_gate_stats = {
                "se_gate_mean": float(detached_gate.mean()), "se_gate_std": float(detached_gate.std()),
                "se_gate_min": float(detached_gate.min()), "se_gate_max": float(detached_gate.max()),
            }
        return output


class RegionalETDecoder(nn.Module):
    """Dedicated three-stage ET decoder consuming all four B7 encoder scales."""

    def __init__(self) -> None:
        super().__init__()
        self.deep_stage = RezkUpsampleBlock(128, 64, 64)
        self.intermediate_stage = RezkUpsampleBlock(64, 32, 32)
        self.guided_stage = RezkGuidedUpsampleBlock()
        self.output_projection = nn.Conv3d(16, 1, 1, bias=True)
        nn.init.normal_(self.output_projection.weight, mean=0.0, std=FINAL_PROJECTION_INIT_STD)
        nn.init.zeros_(self.output_projection.bias)
        self.last_stats: dict[str, float] = {}

    def forward(
        self,
        deep: torch.Tensor,
        deep_skip: torch.Tensor,
        intermediate_skip: torch.Tensor,
        high_skip: torch.Tensor,
        t1c: torch.Tensor,
        *,
        ablate: str | None = None,
    ) -> torch.Tensor:
        tensors = {"deep": deep, "deep_skip": deep_skip, "intermediate": intermediate_skip, "high": high_skip}
        if ablate in tensors:
            tensors[ablate] = torch.zeros_like(tensors[ablate])
        value = self.deep_stage(tensors["deep"], tensors["deep_skip"])
        value = self.intermediate_stage(value, tensors["intermediate"])
        if self.training and torch.is_grad_enabled():
            value = checkpoint(self.guided_stage, value, tensors["high"], t1c, use_reentrant=False)
        else:
            value = self.guided_stage(value, tensors["high"], t1c)
        # Tiny weights must not underflow to zero under CUDA float16 autocast.
        with torch.amp.autocast(device_type=value.device.type, enabled=False):
            residual = F.conv3d(
                value.float(), self.output_projection.weight.float(), self.output_projection.bias.float()
            )
        detached = residual.detach().float()
        self.last_stats = {
            "regional_residual_mean": float(detached.mean()),
            "regional_residual_std": float(detached.std()),
            "regional_residual_abs_mean": float(detached.abs().mean()),
            **self.guided_stage.last_guidance_stats,
            **self.guided_stage.last_gate_stats,
        }
        return residual


class B9RegionalET(nn.Module):
    """Frozen-checkpoint B7 plus a paper-derived ET-only residual decoder."""

    def __init__(self, b7_model: LETRSeg) -> None:
        super().__init__()
        self.b7 = b7_model
        # The official sliding-window helper branches on this metadata.
        self.name = b7_model.name
        self.regional_et = RegionalETDecoder()
        self._features: dict[str, torch.Tensor] = {}
        self._feature_handles = [
            self.b7.backbone.down_layers[index].register_forward_hook(self._capture(str(index)))
            for index in range(4)
        ]
        self.last_regional_stats: dict[str, float] = {}

    def _capture(self, name: str):
        def hook(_module, _inputs, output):
            self._features[name] = output
        return hook

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._features = {}
        b7_logits = self.b7(image)
        if set(self._features) != {"0", "1", "2", "3"}:
            raise RuntimeError(f"Incomplete B7 feature hierarchy: {sorted(self._features)}")
        # The baseline B7 path remains under CUDA autocast.  Keep the new branch
        # in FP32 so its deliberately tiny baseline-preserving projection does
        # not make upstream SIB/SE gradients underflow in float16.
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            residual = self.regional_et(
                self._features["3"].float(), self._features["2"].float(),
                self._features["1"].float(), self._features["0"].float(),
                image[:, T1C_CHANNEL:T1C_CHANNEL + 1].float(),
            )
        self.last_regional_stats = self.regional_et.last_stats.copy()
        return torch.cat((b7_logits[:, 0:1] + residual, b7_logits[:, 1:2], b7_logits[:, 2:3]), dim=1)

    def diagnostics(self) -> dict[str, Any]:
        return {**self.b7.diagnostics(), **self.last_regional_stats}


def configure_b9_trainable_scope(model: B9RegionalET) -> dict[str, Any]:
    for parameter in model.parameters(): parameter.requires_grad_(False)
    configure_b7_trainable_scope(model.b7)
    for parameter in model.regional_et.parameters(): parameter.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    allowed_b7 = ("b7.gamma", "b7.et_refinement.", "b7.backbone.up_layers.2.", "b7.backbone.conv_final.")
    if any(not (name.startswith("regional_et.") or name == allowed_b7[0] or name.startswith(allowed_b7[1:])) for name in names):
        raise RuntimeError(f"B9 trainable scope expanded unexpectedly: {names}")
    return {**parameter_accounting(model), "trainable_parameter_names": names}


def set_b9_train_mode(model: B9RegionalET) -> None:
    model.train()
    model.b7.backbone.eval()
    model.b7.backbone.up_layers[2].train()
    model.b7.backbone.conv_final.train()
    model.b7.et_refinement.train()
    model.regional_et.train()


def _parameters(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters()]


def create_b9_optimizer(model: B9RegionalET) -> torch.optim.Adam:
    group_a = list(model.regional_et.parameters())
    group_b = [model.b7.gamma, *model.b7.et_refinement.parameters(),
               *_parameters((model.b7.backbone.up_layers[2], model.b7.backbone.conv_final))]
    ids_a, ids_b = {id(parameter) for parameter in group_a}, {id(parameter) for parameter in group_b}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if ids_a & ids_b or ids_a | ids_b != trainable:
        raise RuntimeError("B9 optimizer groups overlap or do not cover the exact trainable scope")
    if any(not parameter.requires_grad for parameter in group_a + group_b):
        raise RuntimeError("B9 optimizer includes a frozen parameter")
    return torch.optim.Adam([
        {"params": group_a, "lr": NEW_PATH_LR, "name": "new_regional_et"},
        {"params": group_b, "lr": B7_MODULE_LR, "name": "existing_b7"},
    ], weight_decay=WEIGHT_DECAY)


def parameter_accounting(model: B9RegionalET) -> dict[str, int | float]:
    regional = model.regional_et
    sib = sum(p.numel() for p in regional.guided_stage.guidance_input_block_et.parameters())
    se = sum(p.numel() for p in regional.guided_stage.SE.parameters())
    decoder_modules = (regional.deep_stage, regional.intermediate_stage,
                       regional.guided_stage.conv_with_guidance, regional.output_projection)
    decoder = sum(p.numel() for p in _parameters(decoder_modules))
    projections = 0
    b7_total = sum(p.numel() for p in model.b7.parameters())
    group_a = sum(p.numel() for p in regional.parameters())
    group_b = sum(p.numel() for p in model.b7.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "B7_total_parameters": b7_total,
        "new_projection_parameters": projections,
        "new_ET_decoder_parameters": decoder,
        "new_SIB_parameters": sib,
        "new_modified_SE_parameters": se,
        "B9_total_parameters": total,
        "trainable_group_A_parameters": group_a,
        "trainable_group_B_parameters": group_b,
        "total_trainable_parameters": group_a + group_b,
        "total_frozen_parameters": total - group_a - group_b,
        "percentage_parameter_increase_vs_B7": 100.0 * (total - b7_total) / b7_total,
    }


def named_gradient_groups(model: B9RegionalET) -> dict[str, list[nn.Parameter]]:
    return {
        "regional_decoder": _parameters((model.regional_et.deep_stage, model.regional_et.intermediate_stage,
                                          model.regional_et.guided_stage.conv_with_guidance,
                                          model.regional_et.output_projection)),
        "SIB": list(model.regional_et.guided_stage.guidance_input_block_et.parameters()),
        "SE": list(model.regional_et.guided_stage.SE.parameters()),
        "B7_decoder": list(model.b7.backbone.up_layers[2].parameters()),
        "output_head": list(model.b7.backbone.conv_final.parameters()),
        "ET_adapter": [model.b7.gamma, *model.b7.et_refinement.parameters()],
    }
