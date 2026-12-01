"""Fixed paper-derived ET confidence-aware connected-component filtering."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

ET_THRESHOLD = 0.4
SIZE_UPPER = 95
SIZE_LOWER = 70
PROB_UPPER = 0.71
PROB_MID = 0.50
CONNECTIVITY = 26


@dataclass(frozen=True)
class ComponentDetail:
    label: int
    size: int
    mean_probability: float
    retained: bool
    rule: str


def connectivity_structure() -> np.ndarray:
    """The predeclared engineering adaptation: full 3x3x3 (26-neighbour) connectivity."""
    return np.ones((3, 3, 3), dtype=np.uint8)


def keep_component(size: int, mean_probability: float, probability_dtype: np.dtype | type = np.float64) -> tuple[bool, str]:
    upper = float(np.asarray(PROB_UPPER, dtype=probability_dtype))
    middle = float(np.asarray(PROB_MID, dtype=probability_dtype))
    if size >= SIZE_UPPER:
        return mean_probability >= upper, "size>=95_requires_mean>=0.71"
    if SIZE_LOWER <= size < SIZE_UPPER:
        return mean_probability >= middle, "70<=size<95_requires_mean>=0.50"
    return False, "size<70_removed"


def filter_et_probability(probability: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """Threshold at >=0.4, then apply the one fixed component filter."""
    probability = np.asarray(probability)
    if probability.ndim != 3: raise ValueError("Expected a 3-D ET probability map")
    if not np.isfinite(probability).all(): raise ValueError("P_ET must be finite")
    if float(probability.min()) < 0.0 or float(probability.max()) > 1.0: raise ValueError("P_ET must be within [0,1]")
    initial = probability >= ET_THRESHOLD
    labels, count = ndimage.label(initial, structure=connectivity_structure())
    final = np.zeros_like(initial, dtype=bool); details: list[dict[str, Any]] = []
    retained_components = removed_voxels = retained_voxels = 0
    for component_label in range(1, count + 1):
        component = labels == component_label; size = int(component.sum())
        mean_probability = float(probability[component].mean()); retained, rule = keep_component(size, mean_probability, probability.dtype)
        if retained: final[component] = True; retained_components += 1; retained_voxels += size
        else: removed_voxels += size
        details.append(asdict(ComponentDetail(component_label,size,mean_probability,retained,rule)))
    audit = {"threshold_component_count":int(count),"retained_component_count":retained_components,
             "removed_component_count":int(count)-retained_components,"removed_voxel_count":removed_voxels,
             "retained_voxel_count":retained_voxels}
    return final, details, audit
