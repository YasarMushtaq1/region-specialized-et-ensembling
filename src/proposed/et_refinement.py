"""Lightweight residual head that refines only the ET logit."""

from __future__ import annotations

import torch
from torch import nn


class ETRefinementHead(nn.Module):
    """Predict a one-channel ET residual from decoder features and baseline probabilities."""

    def __init__(self, feature_channels: int = 16, hidden_channels: tuple[int, int] = (16, 8)) -> None:
        super().__init__()
        first, second = hidden_channels
        self.feature_channels = feature_channels
        self.hidden_channels = hidden_channels
        self.net = nn.Sequential(
            nn.Conv3d(feature_channels + 3, first, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=first),
            nn.ReLU(inplace=True),
            nn.Conv3d(first, second, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=4, num_channels=second),
            nn.ReLU(inplace=True),
            nn.Conv3d(second, 1, kernel_size=1),
        )

    def forward(self, feature: torch.Tensor, baseline_logits: torch.Tensor) -> torch.Tensor:
        if baseline_logits.shape[1] != 3:
            raise ValueError("Expected baseline logits in ET, TC, WT channel order")
        probabilities = torch.sigmoid(baseline_logits)
        return self.net(torch.cat((feature, probabilities), dim=1))
