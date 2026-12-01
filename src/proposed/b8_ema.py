"""EMA controls for the B8 controlled comparison against B7."""

from __future__ import annotations

import copy
from collections.abc import Mapping

import torch

from .b7_finetune import arithmetic_mean

EMA_DECAY = 0.999


class ModelEMA:
    """Inference-only full-model copy with EMA applied to trainable parameters.

    Frozen parameters and all buffers are copied exactly from the online model at
    every successful update. Floating and non-floating buffers are deliberately
    copied, not averaged: this model uses GroupNorm and has no BatchNorm running
    statistics for which an EMA would have a useful interpretation.
    """

    def __init__(self, online_model: torch.nn.Module, decay: float = EMA_DECAY) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be between zero and one")
        self.decay = float(decay)
        self.model = copy.deepcopy(online_model)
        self._tracked_names = {
            name for name, parameter in online_model.named_parameters()
            if parameter.requires_grad
        }
        self.num_updates = 0
        self._freeze()

    def _freeze(self) -> None:
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def initialize(self, online_model: torch.nn.Module) -> None:
        self.model.load_state_dict(online_model.state_dict(), strict=True)
        self._tracked_names = {
            name for name, parameter in online_model.named_parameters()
            if parameter.requires_grad
        }
        self.num_updates = 0
        self._freeze()

    @torch.no_grad()
    def update(self, online_model: torch.nn.Module, step_succeeded: bool = True) -> bool:
        """Update exactly once after a successful optimizer step."""
        if not step_succeeded:
            return False
        online_parameters = dict(online_model.named_parameters())
        ema_parameters = dict(self.model.named_parameters())
        if online_parameters.keys() != ema_parameters.keys():
            raise RuntimeError("Online and EMA parameter inventories differ")
        for name, ema_parameter in ema_parameters.items():
            online_parameter = online_parameters[name].detach()
            if name in self._tracked_names:
                ema_parameter.mul_(self.decay).add_(online_parameter, alpha=1.0 - self.decay)
            else:
                ema_parameter.copy_(online_parameter)
        online_buffers = dict(online_model.named_buffers())
        ema_buffers = dict(self.model.named_buffers())
        if online_buffers.keys() != ema_buffers.keys():
            raise RuntimeError("Online and EMA buffer inventories differ")
        for name, ema_buffer in ema_buffers.items():
            ema_buffer.copy_(online_buffers[name].detach())
        self.num_updates += 1
        self._freeze()
        return True

    @torch.no_grad()
    def copy_to(self, target_model: torch.nn.Module) -> None:
        target_model.load_state_dict(self.model.state_dict(), strict=True)

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "tracked_parameter_names": sorted(self._tracked_names),
            "model_state_dict": self.model.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        decay = float(state["decay"])
        if decay != self.decay:
            raise RuntimeError(f"EMA decay mismatch: checkpoint={decay}, configured={self.decay}")
        self.model.load_state_dict(state["model_state_dict"], strict=True)  # type: ignore[arg-type]
        self.num_updates = int(state["num_updates"])
        self._tracked_names = set(state["tracked_parameter_names"])  # type: ignore[arg-type]
        self._freeze()


def ema_checkpoint_decisions(
    online_mean: float,
    ema_mean: float,
    ema_et: float,
    best_online_mean: float,
    best_ema_mean: float,
    best_ema_et: float,
) -> tuple[bool, bool, bool]:
    """Return online-mean, primary EMA-mean, and diagnostic EMA-ET decisions."""
    return (
        float(online_mean) > float(best_online_mean),
        float(ema_mean) > float(best_ema_mean),
        float(ema_et) > float(best_ema_et),
    )


__all__ = ["EMA_DECAY", "ModelEMA", "arithmetic_mean", "ema_checkpoint_decisions"]
