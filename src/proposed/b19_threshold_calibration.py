"""Pure B19 threshold grid, paired bootstrap, and stable-plateau selection."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch

THRESHOLDS = tuple((450 + index) / 1000 for index in range(151))
B16_THRESHOLD = 0.500
B16_ET = 0.8992948532104492
BOOTSTRAP_SEED = 314159
BOOTSTRAP_RESAMPLES = 5000
PLATEAU_TOLERANCE = 0.0002


def b16_probability(p9: torch.Tensor, p14: torch.Tensor) -> torch.Tensor:
    if p9.shape != p14.shape:
        raise ValueError("B9* and B14 probability shapes differ")
    for name, value in (("B9*", p9), ("B14", p14)):
        if not torch.isfinite(value).all():
            raise RuntimeError(f"{name} probabilities are non-finite")
        if bool((value < 0).any()) or bool((value > 1).any()):
            raise RuntimeError(f"{name} probabilities are outside [0,1]")
    result = 0.5 * p9 + 0.5 * p14
    if not torch.isfinite(result).all() or bool((result < 0).any()) or bool((result > 1).any()):
        raise RuntimeError("P16 is invalid")
    return result


def bootstrap_stability(case_dice: np.ndarray) -> list[dict[str, float]]:
    if case_dice.shape[0] != len(THRESHOLDS):
        raise ValueError("case_dice must have one row per threshold")
    anchor = THRESHOLDS.index(B16_THRESHOLD)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, case_dice.shape[1], size=(BOOTSTRAP_RESAMPLES, case_dice.shape[1]))
    anchor_samples = np.nanmean(case_dice[anchor][indices], axis=1)
    rows = []
    for threshold, values in zip(THRESHOLDS, case_dice):
        samples = np.nanmean(values[indices], axis=1)
        delta = samples - anchor_samples
        rows.append({"threshold": threshold,
                     "bootstrap_mean_ET": float(np.mean(samples)),
                     "bootstrap_std_ET": float(np.std(samples, ddof=1)),
                     "bootstrap_CI_2.5": float(np.percentile(samples, 2.5)),
                     "bootstrap_CI_97.5": float(np.percentile(samples, 97.5)),
                     "delta_mean_vs_B16": float(np.mean(delta)),
                     "delta_CI_2.5": float(np.percentile(delta, 2.5)),
                     "delta_CI_97.5": float(np.percentile(delta, 97.5)),
                     "probability_beats_B16": float(np.mean(delta > 0)),
                     "probability_ET_at_least_0.900": float(np.mean(samples >= 0.900))})
    return rows


def select_stable_threshold(sweep_rows: list[dict[str, Any]],
                            bootstrap_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_threshold = {round(float(row["threshold"]), 3): row for row in bootstrap_rows}
    et_max = max(float(row["ET"]) for row in sweep_rows)
    plateau = [row for row in sweep_rows if float(row["ET"]) >= et_max - PLATEAU_TOLERANCE]
    selected = max(plateau, key=lambda row: (
        float(by_threshold[round(float(row["threshold"]), 3)]["bootstrap_CI_2.5"]),
        float(row["small_ET"]),
        float(row["SurfaceDice2mm"]),
        -abs(float(row["threshold"]) - B16_THRESHOLD),
        -float(row["threshold"]),
    ))
    threshold = round(float(selected["threshold"]), 3)
    reason = {"ET_max": et_max, "plateau_floor": et_max - PLATEAU_TOLERANCE,
              "plateau_tolerance": PLATEAU_TOLERANCE,
              "near_optimal_thresholds": [float(row["threshold"]) for row in plateau],
              "selected_threshold": threshold,
              "selection_order": ["ET >= ET_max - 0.0002", "highest bootstrap 2.5% lower bound",
                                    "highest small-ET Dice", "highest Surface Dice @2mm",
                                    "closest to 0.500", "lower threshold"],
              "selected_metrics": selected, "selected_bootstrap": by_threshold[threshold]}
    return selected, reason


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()
