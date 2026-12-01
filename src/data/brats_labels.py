"""BraTS 2023 raw-label semantics and overlapping evaluation regions."""

from __future__ import annotations

from typing import Any

import numpy as np

RAW_LABELS = {
    0: "background",
    1: "necrotic/non-enhancing tumor core (NCR)",
    2: "peritumoral edematous/invaded tissue (ED)",
    3: "GD-enhancing tumor (ET)",
}
CHANNEL_ORDER = ("ET", "TC", "WT")


def _remove_singleton_channel(mask: Any) -> Any:
    if getattr(mask, "ndim", 0) == 4 and mask.shape[0] == 1:
        return mask[0]
    return mask


def observed_labels(mask: Any) -> set[int]:
    """Return integer labels from a NumPy array or Torch/MONAI tensor."""
    try:
        import torch

        if isinstance(mask, torch.Tensor):
            return {int(value) for value in torch.unique(mask).detach().cpu().tolist()}
    except ImportError:  # pragma: no cover - NumPy-only installations
        pass
    return {int(value) for value in np.unique(np.asarray(mask)).tolist()}


def validate_raw_labels(mask: Any) -> None:
    unexpected = observed_labels(mask) - set(RAW_LABELS)
    if unexpected:
        raise ValueError(f"unexpected BraTS labels: {sorted(unexpected)}")


def raw_to_et_tc_wt(mask: Any, *, validate: bool = True) -> Any:
    """Convert raw 0/1/2/3 labels to float channels ordered ET, TC, WT.

    The implementation exactly follows upstream ``get_brats_classes``:
    ET = label 3, TC = labels 1 or 3, WT = labels 1, 2, or 3.
    """
    mask = _remove_singleton_channel(mask)
    if validate:
        validate_raw_labels(mask)
    try:
        import torch

        if isinstance(mask, torch.Tensor):
            return torch.stack(
                (mask == 3, torch.logical_or(mask == 1, mask == 3), mask != 0), dim=0
            ).float()
    except ImportError:  # pragma: no cover
        pass
    array = np.asarray(mask)
    return np.stack((array == 3, np.logical_or(array == 1, array == 3), array != 0), axis=0).astype(
        np.float32, copy=False
    )
