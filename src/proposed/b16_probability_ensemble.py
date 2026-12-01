"""B16 fixed probability-level ET ensemble primitives."""
from __future__ import annotations

import torch

B9STAR_WEIGHT = 0.5
B14_WEIGHT = 0.5
THRESHOLD = 0.5


def fixed_probability_ensemble(b9star_probability: torch.Tensor,
                               b14_probability: torch.Tensor) -> torch.Tensor:
    """Average sigmoid probabilities with the predeclared equal weights."""
    if b9star_probability.shape != b14_probability.shape:
        raise ValueError("B9* and B14 probability maps must have identical shapes")
    for name, probability in (("B9*", b9star_probability), ("B14", b14_probability)):
        if not torch.isfinite(probability).all():
            raise RuntimeError(f"{name} probability map is non-finite")
        if bool((probability < 0).any()) or bool((probability > 1).any()):
            raise RuntimeError(f"{name} probability map is outside [0,1]")
    return B9STAR_WEIGHT * b9star_probability + B14_WEIGHT * b14_probability


def fixed_et_mask(b9star_probability: torch.Tensor,
                  b14_probability: torch.Tensor) -> torch.Tensor:
    return fixed_probability_ensemble(b9star_probability, b14_probability) >= THRESHOLD
