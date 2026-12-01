"""B12: ET-only paired 3-D window and shifted-window attention refinement."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


WINDOW_SIZE = (4, 4, 4)
SHIFT_SIZE = (2, 2, 2)
TOKENS_PER_WINDOW = 64
FEATURE_CHANNELS = 64
NUM_HEADS = 4
HEAD_DIM = 16
EXPANSION_RATIO = 4
DROPOUT = 0.1
INITIAL_BETA = 0.1
NEW_LR = 0.00016608642926442115
EXISTING_ET_LR = 0.000016608642926442115
WEIGHT_DECAY = 0.008403019628403166


def _padding(shape: tuple[int, int, int], window: tuple[int, int, int] = WINDOW_SIZE) -> tuple[int, int, int]:
    return tuple((size - dim % size) % size for dim, size in zip(shape, window))


def window_partition(value: torch.Tensor, window: tuple[int, int, int] = WINDOW_SIZE) -> torch.Tensor:
    """Partition channel-last [B,D,H,W,C] data into [B*nW,64,C]."""
    b, d, h, w, c = value.shape
    wd, wh, ww = window
    if d % wd or h % wh or w % ww:
        raise ValueError("window_partition requires already padded spatial dimensions")
    return (value.view(b, d // wd, wd, h // wh, wh, w // ww, ww, c)
            .permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
            .view(-1, wd * wh * ww, c))


def window_reverse(windows: torch.Tensor, batch: int, shape: tuple[int, int, int],
                   window: tuple[int, int, int] = WINDOW_SIZE) -> torch.Tensor:
    """Reverse :func:`window_partition` into channel-last spatial data."""
    d, h, w = shape; wd, wh, ww = window; c = windows.shape[-1]
    return (windows.view(batch, d // wd, h // wh, w // ww, wd, wh, ww, c)
            .permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(batch, d, h, w, c))


def _region_slices(length: int, window: int, shift: int) -> tuple[slice, slice, slice]:
    return (slice(0, length - window), slice(length - window, length - shift), slice(length - shift, None))


def shifted_window_mask(shape: tuple[int, int, int], device: torch.device,
                        shift: tuple[int, int, int] = SHIFT_SIZE,
                        valid_shape: tuple[int, int, int] | None = None) -> torch.Tensor:
    """Return additive [nW,64,64] mask blocking cyclic wrap and padded keys."""
    d, h, w = shape; sd, sh, sw = shift
    region = torch.zeros((1, d, h, w, 1), dtype=torch.int16, device=device)
    marker = 0
    for ds in _region_slices(d, WINDOW_SIZE[0], sd):
        for hs in _region_slices(h, WINDOW_SIZE[1], sh):
            for ws in _region_slices(w, WINDOW_SIZE[2], sw):
                region[:, ds, hs, ws, :] = marker; marker += 1
    region_windows = window_partition(region).squeeze(-1)
    mask = region_windows.unsqueeze(1) - region_windows.unsqueeze(2)
    mask = mask.ne(0).to(torch.float32).mul_(-100.0)
    if valid_shape is not None and valid_shape != shape:
        vd, vh, vw = valid_shape
        valid = torch.zeros((1, d, h, w, 1), dtype=torch.bool, device=device)
        valid[:, :vd, :vh, :vw] = True
        valid = torch.roll(valid, shifts=(-sd, -sh, -sw), dims=(1, 2, 3))
        keys = window_partition(valid).squeeze(-1)
        mask = mask.masked_fill(~keys.unsqueeze(1), -100.0)
    return mask


def nonshifted_padding_mask(shape: tuple[int, int, int], valid_shape: tuple[int, int, int],
                            device: torch.device) -> torch.Tensor | None:
    if shape == valid_shape: return None
    d, h, w = shape; vd, vh, vw = valid_shape
    valid = torch.zeros((1, d, h, w, 1), dtype=torch.bool, device=device)
    valid[:, :vd, :vh, :vw] = True
    keys = window_partition(valid).squeeze(-1)
    return torch.zeros((keys.shape[0], TOKENS_PER_WINDOW, TOKENS_PER_WINDOW), device=device).masked_fill(
        ~keys.unsqueeze(1), -100.0)


class WindowAttention3D(nn.Module):
    """Pre-LN local attention, with optional masked cyclic shift."""

    def __init__(self, dim: int = FEATURE_CHANNELS, num_heads: int = NUM_HEADS,
                 shift_size: tuple[int, int, int] = (0, 0, 0), dropout: float = DROPOUT) -> None:
        super().__init__()
        if dim % num_heads: raise ValueError("dim must be divisible by num_heads")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.window_size, self.shift_size = WINDOW_SIZE, shift_size
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.last_diagnostics: dict[str, Any] = {}
        self.last_q_shape = self.last_k_shape = self.last_v_shape = self.last_attention_shape = None

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 5 or feature.shape[1] != self.dim: raise ValueError("Expected [B,C,D,H,W]")
        residual = feature.float(); b, _, d, h, w = residual.shape
        pd, ph, pw = _padding((d, h, w)); padded_shape = (d + pd, h + ph, w + pw)
        spatial = F.pad(residual, (0, pw, 0, ph, 0, pd)).permute(0, 2, 3, 4, 1).contiguous()
        shifted = any(self.shift_size)
        if shifted: spatial = torch.roll(spatial, shifts=tuple(-x for x in self.shift_size), dims=(1, 2, 3))
        windows = window_partition(spatial)
        # Attention logits and softmax intentionally remain FP32 inside normal AMP.
        with torch.amp.autocast(device_type=feature.device.type, enabled=False):
            tokens = self.norm(windows.float())
            qkv = self.qkv(tokens).reshape(-1, TOKENS_PER_WINDOW, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4); q, k, v = qkv.unbind(0)
            q = q * (self.head_dim ** -0.5)
            logits = q @ k.transpose(-2, -1)
            if shifted:
                mask = shifted_window_mask(padded_shape, feature.device, self.shift_size, (d, h, w))
            else:
                mask = nonshifted_padding_mask(padded_shape, (d, h, w), feature.device)
            if mask is not None:
                nw = mask.shape[0]
                logits = logits.view(b, nw, self.num_heads, TOKENS_PER_WINDOW, TOKENS_PER_WINDOW)
                logits = logits + mask[None, :, None]
                logits = logits.view(-1, self.num_heads, TOKENS_PER_WINDOW, TOKENS_PER_WINDOW)
            attention = self.attn_drop(torch.softmax(logits, dim=-1))
            attended = (attention @ v).transpose(1, 2).reshape(-1, TOKENS_PER_WINDOW, self.dim)
            output = self.proj_drop(self.proj(attended))
        reconstructed = window_reverse(output, b, padded_shape)
        if shifted: reconstructed = torch.roll(reconstructed, shifts=self.shift_size, dims=(1, 2, 3))
        reconstructed = reconstructed[:, :d, :h, :w].permute(0, 4, 1, 2, 3).contiguous()
        detached = attention.detach()
        probabilities = detached.clamp_min(1e-12)
        self.last_q_shape, self.last_k_shape, self.last_v_shape = tuple(q.shape), tuple(k.shape), tuple(v.shape)
        self.last_attention_shape = tuple(attention.shape)
        self.last_diagnostics = {
            "q_max": float(q.detach().abs().max()), "k_max": float(k.detach().abs().max()),
            "v_max": float(v.detach().abs().max()), "logit_max_abs": float(logits.detach().abs().max()),
            "softmax_min": float(detached.min()), "softmax_max": float(detached.max()),
            "attention_entropy": float((-(probabilities * probabilities.log()).sum(-1)).mean()),
            "q_finite": bool(torch.isfinite(q).all()), "k_finite": bool(torch.isfinite(k).all()),
            "v_finite": bool(torch.isfinite(v).all()), "logits_finite": bool(torch.isfinite(logits).all()),
            "softmax_finite": bool(torch.isfinite(attention).all()), "output_finite": bool(torch.isfinite(output).all()),
            "original_shape": [d, h, w], "padded_shape": list(padded_shape), "padding": [pd, ph, pw],
            "windows_per_case": math.prod(x // 4 for x in padded_shape),
        }
        if not all(self.last_diagnostics[key] for key in
                   ("q_finite", "k_finite", "v_finite", "logits_finite", "softmax_finite", "output_finite")):
            raise FloatingPointError("Non-finite B12 window-attention tensor")
        return residual + reconstructed


class GatedDepthwiseFFN3D(nn.Module):
    def __init__(self, dim: int = FEATURE_CHANNELS, expansion_ratio: int = EXPANSION_RATIO,
                 dropout: float = DROPOUT) -> None:
        super().__init__(); self.dim = dim; self.expansion_ratio = expansion_ratio; hidden = dim * expansion_ratio
        self.norm = nn.LayerNorm(dim)
        self.project_in = nn.Conv3d(dim, hidden * 2, 1)
        self.depthwise = nn.Conv3d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.dropout = nn.Dropout3d(dropout)
        self.project_out = nn.Conv3d(hidden, dim, 1)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(feature.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3).contiguous()
        left, right = self.depthwise(self.project_in(normalized)).chunk(2, dim=1)
        return feature + self.dropout(self.project_out(self.dropout(F.gelu(left) * right)))


class PairedShiftedWindowBlock3D(nn.Module):
    def __init__(self, dim: int = FEATURE_CHANNELS) -> None:
        super().__init__()
        self.w_msa = WindowAttention3D(dim, NUM_HEADS, (0, 0, 0))
        self.gdffn1 = GatedDepthwiseFFN3D(dim)
        self.sw_msa = WindowAttention3D(dim, NUM_HEADS, SHIFT_SIZE)
        self.gdffn2 = GatedDepthwiseFFN3D(dim)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        feature = self.gdffn1(self.w_msa(feature))
        return self.gdffn2(self.sw_msa(feature))


class B12ShiftedWindowET(nn.Module):
    """Apply one paired local-attention block to B9*'s ET deep-stage output."""

    def __init__(self, b9star: nn.Module) -> None:
        super().__init__(); self.b9star = b9star; self.name = b9star.name
        self.swin = PairedShiftedWindowBlock3D(FEATURE_CHANNELS)
        self.beta_swin = nn.Parameter(torch.tensor(INITIAL_BETA))
        self.gamma_swin = nn.Parameter(torch.tensor(0.0))
        self.delta_projection = nn.Conv3d(FEATURE_CHANNELS, 1, 1)
        self._et_feature: torch.Tensor | None = None
        self._feature_handle = self.b9star.regional_et.deep_stage.register_forward_hook(self._capture_feature)
        self.last_stats: dict[str, Any] = {}

    def _capture_feature(self, _module, _inputs, output) -> None: self._et_feature = output

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self._et_feature = None; base = self.b9star(image)
        if self._et_feature is None: raise RuntimeError("B9* regional deep_stage feature was not captured")
        feature = self._et_feature.float()
        if self.training and torch.is_grad_enabled(): transformed = checkpoint(self.swin, feature, use_reentrant=False)
        else: transformed = self.swin(feature)
        refined = feature + torch.tanh(self.beta_swin) * transformed
        delta = self.delta_projection(refined)
        delta = F.interpolate(delta, size=base.shape[2:], mode="trilinear", align_corners=False)
        et = base[:, :1] + torch.tanh(self.gamma_swin) * delta
        self.last_stats = {
            "gamma_swin": float(self.gamma_swin.detach()), "beta_swin": float(self.beta_swin.detach()),
            "W_attn_entropy": self.swin.w_msa.last_diagnostics.get("attention_entropy", float("nan")),
            "SW_attn_entropy": self.swin.sw_msa.last_diagnostics.get("attention_entropy", float("nan")),
            "Qmax": max(self.swin.w_msa.last_diagnostics.get("q_max", 0.), self.swin.sw_msa.last_diagnostics.get("q_max", 0.)),
            "Kmax": max(self.swin.w_msa.last_diagnostics.get("k_max", 0.), self.swin.sw_msa.last_diagnostics.get("k_max", 0.)),
        }
        return torch.cat((et, base[:, 1:2], base[:, 2:3]), dim=1)


def configure_trainable_scope(model: B12ShiftedWindowET) -> dict[str, int | float]:
    for parameter in model.parameters(): parameter.requires_grad_(False)
    for parameter in model.b9star.regional_et.parameters(): parameter.requires_grad_(True)
    for parameter in model.swin.parameters(): parameter.requires_grad_(True)
    model.beta_swin.requires_grad_(True); model.gamma_swin.requires_grad_(True)
    for parameter in model.delta_projection.parameters(): parameter.requires_grad_(True)
    return parameter_accounting(model)


def set_train_mode(model: B12ShiftedWindowET) -> None:
    model.eval(); model.b9star.regional_et.train(); model.swin.train(); model.delta_projection.train()


def _parameters(modules: Iterable[nn.Module]) -> list[nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters()]


def create_optimizer(model: B12ShiftedWindowET) -> torch.optim.AdamW:
    configure_trainable_scope(model)
    new = [*model.swin.parameters(), model.beta_swin, model.gamma_swin, *model.delta_projection.parameters()]
    existing = list(model.b9star.regional_et.parameters())
    if {id(p) for p in new} & {id(p) for p in existing}: raise RuntimeError("B12 optimizer groups overlap")
    if {id(p) for p in new + existing} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("B12 optimizer does not exactly cover trainable parameters")
    return torch.optim.AdamW([
        {"params": new, "lr": NEW_LR, "name": "new_B12"},
        {"params": existing, "lr": EXISTING_ET_LR, "name": "existing_B9_ET"},
    ], weight_decay=WEIGHT_DECAY)


def parameter_accounting(model: B12ShiftedWindowET) -> dict[str, int | float]:
    b9 = sum(p.numel() for p in model.b9star.parameters()); new = sum(p.numel() for n,p in model.named_parameters() if not n.startswith("b9star."))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad); total = b9 + new
    return {"B9star_parameters": b9, "new_B12_parameters": new, "B12_total_parameters": total,
            "trainable_parameters": trainable, "frozen_parameters": total-trainable,
            "trainable_percentage": 100.0*trainable/total}


def parameter_manifest(model: B12ShiftedWindowET) -> list[dict[str, Any]]:
    rows=[]
    for name,p in model.named_parameters():
        source="B9*" if name.startswith("b9star.") else "B12"
        if source=="B12": group="new_B12"; lr=NEW_LR
        elif name.startswith("b9star.regional_et."): group="existing_B9_ET"; lr=EXISTING_ET_LR
        else: group="frozen"; lr=0.
        rows.append({"name":name,"shape":list(p.shape),"count":p.numel(),"source":source,"group":group,"lr":lr,"trainable":p.requires_grad})
    return rows
