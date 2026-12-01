"""ET-only learnable boundary-aware global attention initialized from B9*.

Paper basis: Khamzaev et al., BioMedInformatics 6(4), 46 (2026),
DOI 10.3390/biomedinformatics6040046. No verified official code was used.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .b9_regional_et import B9RegionalET

NEW_LR = 0.00016608642926442115
EXISTING_ET_LR = 0.000016608642926442115
WEIGHT_DECAY = 0.008403019628403166
NUM_HEADS = 4
FEATURE_CHANNELS = 128
FEATURE_SPATIAL = (28, 28, 18)
TOKEN_COUNT = math.prod(FEATURE_SPATIAL)
QUERY_CHUNK = 256
BETA_INITIAL = 0.1


def sobel_3d(axis: str) -> torch.Tensor:
    """Return a normalized 3-D Sobel-like derivative kernel [1,1,3,3,3]."""
    smooth = torch.tensor([1.0, 2.0, 1.0])
    derivative = torch.tensor([-1.0, 0.0, 1.0])
    z = derivative if axis == "z" else smooth
    y = derivative if axis == "y" else smooth
    x = derivative if axis == "x" else smooth
    kernel = z[:, None, None] * y[None, :, None] * x[None, None, :]
    return (kernel / kernel.abs().sum()).reshape(1, 1, 3, 3, 3)


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class LearnableBoundaryMap(nn.Module):
    def __init__(self, channels: int = FEATURE_CHANNELS) -> None:
        super().__init__()
        self.carrier = nn.Conv3d(channels, 1, 1)
        self.conv_sobel_x = nn.Conv3d(1, 1, 3, padding=1, bias=False)
        self.conv_sobel_y = nn.Conv3d(1, 1, 3, padding=1, bias=False)
        self.conv_sobel_z = nn.Conv3d(1, 1, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv_sobel_x.weight.copy_(sobel_3d("x"))
            self.conv_sobel_y.weight.copy_(sobel_3d("y"))
            self.conv_sobel_z.weight.copy_(sobel_3d("z"))
        self.s_b = nn.Parameter(torch.ones(()))
        self.b_b = nn.Parameter(torch.zeros(()))
        self.initial_hashes = {axis: tensor_sha256(getattr(self, f"conv_sobel_{axis}").weight)
                               for axis in ("x", "y", "z")}
        self.last_stats: dict[str, float] = {}
        self.debug_finite_checks = False

    def _check(self, name: str, value: torch.Tensor) -> None:
        if self.debug_finite_checks and not torch.isfinite(value).all():
            raise FloatingPointError(f"B11 non-finite tensor: {name}")

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        carrier = self.carrier(feature)
        self._check("boundary_carrier_S", carrier)
        gx, gy, gz = self.conv_sobel_x(carrier), self.conv_sobel_y(carrier), self.conv_sobel_z(carrier)
        self._check("Gx", gx); self._check("Gy", gy); self._check("Gz", gz)
        magnitude = torch.sqrt(gx.square() + gy.square() + gz.square() + 1e-6)
        magnitude = magnitude / magnitude.mean(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
        self._check("G", magnitude)
        boundary = torch.sigmoid(self.s_b * magnitude + self.b_b)
        self._check("boundary_map_B", boundary)
        detached = boundary.detach().float().flatten()
        self.last_stats = {"boundary_mean": float(detached.mean()), "boundary_std": float(detached.std()),
                           "boundary_p95": float(torch.quantile(detached, 0.95)), "boundary_max": float(detached.max())}
        return boundary


class BoundaryAwareAttention(nn.Module):
    """Exact global four-head attention evaluated in query chunks for memory safety."""

    def __init__(self, channels: int = FEATURE_CHANNELS, heads: int = NUM_HEADS,
                 query_chunk: int = QUERY_CHUNK) -> None:
        super().__init__()
        if channels % heads: raise ValueError("Attention channels must be divisible by heads")
        self.channels, self.num_heads, self.head_dim, self.query_chunk = channels, heads, channels // heads, query_chunk
        self.boundary = LearnableBoundaryMap(channels)
        self.qkv = nn.Conv3d(channels, 3 * channels, 1)
        self.output_projection = nn.Conv3d(channels, channels, 1)
        self.alpha_boundary = nn.Parameter(torch.zeros(()))
        self.beta_boundary = nn.Parameter(torch.tensor(BETA_INITIAL))
        self.last_attention_finite = True
        self.debug_finite_checks = False
        self.last_numerical_stats: dict[str, float] = {}

    def _check(self, name: str, value: torch.Tensor) -> None:
        if self.debug_finite_checks and not torch.isfinite(value).all():
            raise FloatingPointError(f"B11 non-finite tensor: {name}")

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # The equations are unchanged; only the numerically sensitive branch is
        # excluded from AMP so Q/K/V are generated (not merely cast) in FP32.
        with torch.autocast(device_type=feature.device.type, enabled=False):
            feature32 = feature.float(); self._check("ET_feature_input", feature32)
            batch, channels, depth, height, width = feature32.shape
            tokens = depth * height * width
            self.boundary.debug_finite_checks = self.debug_finite_checks
            boundary = self.boundary(feature32).flatten(1)
            qkv = self.qkv(feature32).reshape(batch, 3, self.num_heads, self.head_dim, tokens)
            query = qkv[:, 0].transpose(-1, -2); key = qkv[:, 1]; value = qkv[:, 2].transpose(-1, -2)
            self._check("Q", query); self._check("K", key); self._check("V", value)
            scale = self.head_dim ** -0.5; outputs = []; finite = True; peak_logit = 0.0
            key_bias = self.alpha_boundary * boundary[:, None, None, :]
            for start in range(0, tokens, self.query_chunk):
                raw = torch.matmul(query[:, :, start:start + self.query_chunk], key); self._check("raw_QK_T", raw)
                logits = raw * scale; self._check("scaled_attention_logits", logits)
                logits = logits + key_bias; self._check("boundary_biased_attention_logits", logits)
                weights = torch.softmax(logits, dim=-1); self._check("softmax_output", weights)
                output = torch.matmul(weights, value); self._check("attention_output_chunk", output)
                finite = finite and bool(torch.isfinite(logits).all().detach()) and bool(torch.isfinite(weights).all().detach())
                if self.debug_finite_checks: peak_logit = max(peak_logit, float(logits.detach().abs().max()))
                outputs.append(output)
            self.last_attention_finite = finite
            attended = torch.cat(outputs, dim=2).transpose(-1, -2).reshape(batch, channels, depth, height, width)
            self._check("attention_output", attended)
            projected = self.output_projection(attended); self._check("attention_output_projection", projected)
            residual = feature32 + torch.tanh(self.beta_boundary) * projected; self._check("residual_feature", residual)
            if self.debug_finite_checks:
                self.last_numerical_stats = {"peak_Q": float(query.detach().abs().max()),
                    "peak_K": float(key.detach().abs().max()), "peak_V": float(value.detach().abs().max()),
                    "peak_attention_logit": peak_logit, **self.boundary.last_stats}
            return residual


class B11BoundaryAttentionET(nn.Module):
    """Frozen-source B9* plus an ET-only zero-gated boundary-attention correction."""

    def __init__(self, b9star: B9RegionalET) -> None:
        super().__init__()
        self.b9star = b9star
        self.boundary_attention = BoundaryAwareAttention()
        self.delta_projection = nn.Conv3d(FEATURE_CHANNELS, 1, 1)
        self.gamma_boundary = nn.Parameter(torch.zeros(()))
        self.name = b9star.name
        self._deep_feature: torch.Tensor | None = None
        self._handle = b9star.regional_et.deep_stage.register_forward_pre_hook(self._capture_deep)
        self.last_stats: dict[str, float] = {}
        self.debug_finite_checks = False

    def _capture_deep(self, _module, inputs) -> None:
        self._deep_feature = inputs[0]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._deep_feature = None
        b9_logits = self.b9star(image)
        if self._deep_feature is None: raise RuntimeError("B9* deepest regional input was not captured")
        feature = self._deep_feature
        self.boundary_attention.debug_finite_checks = self.debug_finite_checks
        if self.training and torch.is_grad_enabled():
            refined = checkpoint(self.boundary_attention, feature, use_reentrant=False)
        else:
            refined = self.boundary_attention(feature)
        delta = self.delta_projection(refined)
        delta = F.interpolate(delta, size=b9_logits.shape[2:], mode="trilinear", align_corners=False)
        gate = torch.tanh(self.gamma_boundary)
        et = b9_logits[:, :1] + gate * delta
        if self.debug_finite_checks:
            for name, value in (("delta_ET", delta), ("final_ET_logit", et)):
                if not torch.isfinite(value).all(): raise FloatingPointError(f"B11 non-finite tensor: {name}")
        self.last_stats = {**self.boundary_attention.boundary.last_stats,
                           "alpha_boundary": float(self.boundary_attention.alpha_boundary.detach()),
                           "beta_boundary": float(self.boundary_attention.beta_boundary.detach()),
                           "gamma_boundary": float(self.gamma_boundary.detach()),
                           "attention_finite": self.boundary_attention.last_attention_finite}
        return torch.cat((et, b9_logits[:, 1:2], b9_logits[:, 2:3]), dim=1)

    def diagnostics(self) -> dict[str, Any]: return {**self.b9star.diagnostics(), **self.last_stats}


def configure_trainable_scope(model: B11BoundaryAttentionET) -> dict[str, Any]:
    for parameter in model.parameters(): parameter.requires_grad_(False)
    for parameter in model.boundary_attention.parameters(): parameter.requires_grad_(True)
    for parameter in model.delta_projection.parameters(): parameter.requires_grad_(True)
    model.gamma_boundary.requires_grad_(True)
    for parameter in model.b9star.regional_et.parameters(): parameter.requires_grad_(True)
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    allowed = ("boundary_attention.", "delta_projection.", "b9star.regional_et.")
    if any(name != "gamma_boundary" and not name.startswith(allowed) for name in names):
        raise RuntimeError(f"B11 trainable scope expanded unexpectedly: {names}")
    return parameter_accounting(model)


def set_train_mode(model: B11BoundaryAttentionET) -> None:
    model.train(); model.b9star.eval(); model.b9star.regional_et.train(); model.boundary_attention.train(); model.delta_projection.train()


def create_optimizer(model: B11BoundaryAttentionET) -> torch.optim.AdamW:
    configure_trainable_scope(model)
    new = [model.gamma_boundary, *model.boundary_attention.parameters(), *model.delta_projection.parameters()]
    existing = list(model.b9star.regional_et.parameters())
    new_ids, existing_ids = {id(p) for p in new}, {id(p) for p in existing}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if new_ids & existing_ids or new_ids | existing_ids != trainable: raise RuntimeError("B11 optimizer group integrity failure")
    return torch.optim.AdamW([{"params": new, "lr": NEW_LR, "name": "new_boundary_attention"},
                              {"params": existing, "lr": EXISTING_ET_LR, "name": "existing_b9_regional_et"}],
                             weight_decay=WEIGHT_DECAY)


def _count(parameters: Iterable[nn.Parameter]) -> int: return sum(p.numel() for p in parameters)


def parameter_accounting(model: B11BoundaryAttentionET) -> dict[str, int | float]:
    b9 = _count(model.b9star.parameters()); new = _count(model.boundary_attention.parameters()) + _count(model.delta_projection.parameters()) + 1
    total = _count(model.parameters()); trainable = _count(p for p in model.parameters() if p.requires_grad)
    return {"B9star_total_parameters": b9, "new_B11_parameters": new, "B11_total_parameters": total,
            "total_trainable_parameters": trainable, "total_frozen_parameters": total-trainable,
            "percentage_trainable": 100.0*trainable/total}


def parameter_manifest(model: B11BoundaryAttentionET) -> list[dict[str, Any]]:
    new_ids = {id(model.gamma_boundary), *(id(p) for p in model.boundary_attention.parameters()), *(id(p) for p in model.delta_projection.parameters())}
    existing_ids = {id(p) for p in model.b9star.regional_et.parameters()}; rows=[]
    for name,p in model.named_parameters():
        group = "new_boundary_attention" if id(p) in new_ids else ("existing_b9_regional_et" if id(p) in existing_ids else "frozen_b9star")
        lr = NEW_LR if id(p) in new_ids else (EXISTING_ET_LR if id(p) in existing_ids else 0.0)
        rows.append({"name":name,"shape":list(p.shape),"parameter_count":p.numel(),"group":group,"learning_rate":lr,
                     "source":"new" if id(p) in new_ids else "existing","status":"trainable" if p.requires_grad else "frozen"})
    return rows
