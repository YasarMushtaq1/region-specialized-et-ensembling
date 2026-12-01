"""B17 scalar probability fusion, bootstrap, and stable-plateau selection."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch

THRESHOLD = 0.5
WEIGHTS_B14 = tuple(value / 100 for value in range(20, 81))
BOOTSTRAP_SEED = 314159
BOOTSTRAP_RESAMPLES = 2000
PLATEAU_TOLERANCE = 0.0002


def weighted_probability_fusion(p9: torch.Tensor, p14: torch.Tensor,
                                weight_b14: float) -> torch.Tensor:
    if p9.shape != p14.shape:
        raise ValueError("B9* and B14 probability shapes differ")
    if weight_b14 not in WEIGHTS_B14:
        raise ValueError("B14 weight must be one of the 61 predeclared candidates")
    for name, value in (("B9*", p9), ("B14", p14)):
        if not torch.isfinite(value).all():
            raise RuntimeError(f"{name} probabilities are non-finite")
        if bool((value < 0).any()) or bool((value > 1).any()):
            raise RuntimeError(f"{name} probabilities are outside [0,1]")
    return (1.0 - weight_b14) * p9 + weight_b14 * p14


def bootstrap_stability(case_dice: np.ndarray) -> list[dict[str, float]]:
    if case_dice.shape[0] != len(WEIGHTS_B14):
        raise ValueError("case_dice must have one row per candidate weight")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, case_dice.shape[1], size=(BOOTSTRAP_RESAMPLES, case_dice.shape[1]))
    rows = []
    for weight, values in zip(WEIGHTS_B14, case_dice):
        samples = np.nanmean(values[indices], axis=1)
        rows.append({"B14_weight": weight, "B9star_weight": 1.0 - weight,
                     "bootstrap_mean_ET": float(np.mean(samples)),
                     "bootstrap_std_ET": float(np.std(samples, ddof=1)),
                     "bootstrap_CI_2.5": float(np.percentile(samples, 2.5)),
                     "bootstrap_CI_97.5": float(np.percentile(samples, 97.5)),
                     "probability_beats_B16": float(np.mean(samples > 0.8992948532104492)),
                     "probability_ET_at_least_0.9000": float(np.mean(samples >= 0.9000))})
    return rows


def select_stable_weight(sweep_rows: list[dict[str, Any]],
                         bootstrap_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_weight = {round(float(row["B14_weight"]), 2): row for row in bootstrap_rows}
    et_max = max(float(row["ET"]) for row in sweep_rows)
    near = [row for row in sweep_rows if float(row["ET"]) >= et_max - PLATEAU_TOLERANCE]
    selected = max(near, key=lambda row: (
        float(by_weight[round(float(row["B14_weight"]), 2)]["bootstrap_CI_2.5"]),
        float(row["small_ET"]),
        -abs(float(row["B14_weight"]) - .5),
        -float(row["B14_weight"]),
    ))
    weight = round(float(selected["B14_weight"]), 2)
    reason = {"ET_max": et_max, "plateau_tolerance": PLATEAU_TOLERANCE,
              "near_optimal_weights": [float(row["B14_weight"]) for row in near],
              "selected_B14_weight": weight, "selected_B9star_weight": 1.0 - weight,
              "selection_order": ["highest bootstrap 2.5% lower bound", "highest small-ET Dice",
                                    "closest to 0.50", "lower B14 weight"],
              "selected_metrics": selected, "selected_bootstrap": by_weight[weight]}
    return selected, reason


def canonical_config_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()
