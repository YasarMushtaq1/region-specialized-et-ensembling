"""Baseline-faithful MONAI transformations for BraTS 2023 GLI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    Spacingd,
)

from .brats_labels import raw_to_et_tc_wt

DEFAULT_ROI_SIZE = (224, 224, 144)


class ConvertToETTCWTd(MapTransform):
    """Dictionary transform reproducing upstream ET/TC/WT conversion."""

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        result = dict(data)
        for key in self.key_iterator(result):
            converted = raw_to_et_tc_wt(result[key])
            if hasattr(result[key], "affine"):
                from monai.data import MetaTensor

                if not isinstance(converted, MetaTensor):
                    converted = MetaTensor(converted, affine=result[key].affine)
                    converted.meta.update(result[key].meta)
            result[key] = converted
        return result


def normalize_nonzero_channelwise(image: Any, eps: float = 1e-8) -> Any:
    """Per-channel z-score over nonzero voxels; zero background stays zero."""
    is_tensor = isinstance(image, torch.Tensor)
    output = image.clone().float() if is_tensor else np.asarray(image, dtype=np.float32).copy()
    if output.ndim < 2:
        raise ValueError("expected channel-first image with at least two dimensions")
    for channel in range(output.shape[0]):
        values = output[channel]
        mask = values != 0
        if is_tensor:
            selected = values[mask]
            if selected.numel() == 0:
                continue
            mean = selected.mean()
            std = selected.std(unbiased=False)
            values[mask] = (selected - mean) / torch.clamp(std, min=eps)
        else:
            selected = values[mask]
            if selected.size == 0:
                continue
            mean = selected.mean(dtype=np.float64)
            std = selected.std(dtype=np.float64)
            values[mask] = (selected - mean) / max(float(std), eps)
    return output


def _shared_before_normalization() -> list[Any]:
    # Order is deliberately identical to upstream preprocessing.py:52-62/71-81.
    return [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys="image"),
        EnsureTyped(keys=["image", "label"]),
        ConvertToETTCWTd(keys="label"),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("bilinear", "nearest"),
        ),
    ]


def build_train_transforms(roi_size: Sequence[int] = DEFAULT_ROI_SIZE) -> Compose:
    """Exact upstream SegResNet training transform order and parameters."""
    return Compose(
        _shared_before_normalization()
        + [
            RandSpatialCropd(keys=["image", "label"], roi_size=tuple(roi_size), random_size=False),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
        ]
    )


def build_validation_transforms() -> Compose:
    """Deterministic upstream evaluation transform."""
    return Compose(
        _shared_before_normalization()
        + [NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True)]
    )


def build_test_transforms() -> Compose:
    """Testing is identical to deterministic validation preparation upstream."""
    return build_validation_transforms()
