"""Trainable-scope and optimizer controls for B7 decoder fine-tuning."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from .letr_seg import LETRSeg

FINAL_DECODER_MODULE = "backbone.up_layers.2"
OUTPUT_HEAD_MODULE = "backbone.conv_final"
EXCLUDED_FINAL_UPSAMPLE = "backbone.up_samples.2"
ADAPTER_LR = 1e-4
BACKBONE_LR = 1e-5
WEIGHT_DECAY = 1e-5


def _parameters(modules: Iterable[torch.nn.Module]) -> list[torch.nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters()]


def verify_b1_feature_path(model: LETRSeg) -> dict[str, str | bool]:
    """Confirm the actual module path feeding B1's registered feature hook."""
    if len(model.backbone.up_layers) != 3 or len(model.backbone.up_samples) != 3:
        raise RuntimeError("Unexpected SegResNet decoder structure")
    final_convolution = model.backbone.conv_final[-1]
    hook_matches = any(
        getattr(hook, "__self__", None) is model
        and getattr(hook, "__func__", None) is getattr(model._capture_feature, "__func__", None)
        for hook in final_convolution._forward_pre_hooks.values()
    )
    if not hook_matches:
        raise RuntimeError("B1 feature hook is not attached to the original output convolution")
    return {
        "final_decoder_stage": FINAL_DECODER_MODULE,
        "output_segmentation_head": OUTPUT_HEAD_MODULE,
        "excluded_upsampling_transition": EXCLUDED_FINAL_UPSAMPLE,
        "feature_hook_target": "backbone.conv_final.2 pre-forward input",
        "feature_hook_verified": True,
    }


def configure_b7_trainable_scope(model: LETRSeg) -> dict[str, int | list[str]]:
    """Train only B1 adapter/gamma, final decoder block, and original head."""
    verify_b1_feature_path(model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.gamma.requires_grad_(True)
    for parameter in model.et_refinement.parameters():
        parameter.requires_grad_(True)
    for parameter in model.backbone.up_layers[2].parameters():
        parameter.requires_grad_(True)
    for parameter in model.backbone.conv_final.parameters():
        parameter.requires_grad_(True)
    model._backbone_frozen = True
    model.backbone.eval()
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    allowed = (
        "gamma",
        "et_refinement.",
        "backbone.up_layers.2.",
        "backbone.conv_final.",
    )
    if any(not (name == "gamma" or name.startswith(allowed[1:])) for name in names):
        raise RuntimeError(f"B7 trainable scope expanded unexpectedly: {names}")
    counts = b7_parameter_counts(model)
    if counts != {
        "adapter_and_gamma": 11746,
        "final_decoder_stage": 13888,
        "output_head": 83,
        "total_trainable": 25717,
        "total_frozen": 4688256,
        "total_model": 4713973,
    }:
        raise RuntimeError(f"B7 parameter counts changed: {counts}")
    return {**counts, "trainable_parameter_names": names}


def set_b7_train_mode(model: LETRSeg) -> None:
    """Keep frozen B0 dropout disabled while training selected GroupNorm blocks."""
    model.train()
    model.backbone.eval()
    model.backbone.up_layers[2].train()
    model.backbone.conv_final.train()
    model.et_refinement.train()


def b7_parameter_counts(model: LETRSeg) -> dict[str, int]:
    adapter = sum(parameter.numel() for parameter in model.et_refinement.parameters()) + model.gamma.numel()
    decoder = sum(parameter.numel() for parameter in model.backbone.up_layers[2].parameters())
    head = sum(parameter.numel() for parameter in model.backbone.conv_final.parameters())
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "adapter_and_gamma": adapter,
        "final_decoder_stage": decoder,
        "output_head": head,
        "total_trainable": trainable,
        "total_frozen": total - trainable,
        "total_model": total,
    }


def create_b7_optimizer(model: LETRSeg) -> torch.optim.Adam:
    adapter = [model.gamma, *model.et_refinement.parameters()]
    pretrained = _parameters((model.backbone.up_layers[2], model.backbone.conv_final))
    first_ids, second_ids = {id(parameter) for parameter in adapter}, {id(parameter) for parameter in pretrained}
    if first_ids & second_ids:
        raise RuntimeError("B7 optimizer groups overlap")
    trainable_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if first_ids | second_ids != trainable_ids:
        raise RuntimeError("B7 optimizer does not exactly cover trainable parameters")
    if any(not parameter.requires_grad for parameter in adapter + pretrained):
        raise RuntimeError("B7 optimizer contains frozen parameters")
    return torch.optim.Adam(
        [
            {"params": adapter, "lr": ADAPTER_LR, "name": "adapter_gamma"},
            {"params": pretrained, "lr": BACKBONE_LR, "name": "decoder_head"},
        ],
        weight_decay=WEIGHT_DECAY,
    )


def arithmetic_mean(et: float, tc: float, wt: float) -> float:
    return (float(et) + float(tc) + float(wt)) / 3.0


def checkpoint_decisions(
    arithmetic_mean_value: float, et_value: float, best_mean: float, best_et: float
) -> tuple[bool, bool]:
    """Return independent primary-mean and diagnostic-ET improvement decisions."""
    return arithmetic_mean_value > best_mean, et_value > best_et
