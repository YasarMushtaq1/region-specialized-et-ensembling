"""Paper-specified B20 loss and reproducible fine-tuning controls."""
from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
from monai.losses import DiceLoss

POS_WEIGHT = 2.0
LAMBDA_DICE = LAMBDA_BCE = 1.0
THRESHOLD = 0.5
MAX_EPOCHS, MIN_EPOCHS, PATIENCE, SEED = 60, 15, 10, 3
TIE = 0.0002
B9_RECALL = 0.918197890561901
DICE_SETTINGS = dict(smooth_nr=0, smooth_dr=1e-5, squared_pred=True,
                     to_onehot_y=False, sigmoid=True)


class ETWeightedDiceBCE(torch.nn.Module):
    """B14's unchanged Dice definition plus positive-only weighted logit BCE."""

    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(**DICE_SETTINGS)
        self.bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT))

    def components(self, logits, target):
        if logits.shape != target.shape or logits.ndim != 5 or logits.shape[1] != 1:
            raise ValueError("B20 requires matching Bx1xDxHxW binary ET logits/targets")
        # FP32 reductions avoid half-precision accumulation overflow on full volumes.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            dice = self.dice(logits.float(), target.float())
            bce = self.bce(logits.float(), target.float())
            total = LAMBDA_DICE * dice + LAMBDA_BCE * bce
        return {"dice_loss": dice, "weighted_bce": bce, "total_loss": total}

    def forward(self, logits, target):
        return self.components(logits, target)["total_loss"]


def choose_epoch(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Global ET plateau prevents successive pairwise ties drifting downward."""
    maximum = max(row["ET"] for row in history)
    candidates = [row for row in history if row["ET"] >= maximum - TIE]
    return max(candidates, key=lambda row: (
        row["small_ET"], row["SurfaceDice2mm"], -row["HD95"],
        row["precision"] if row["recall"] >= B9_RECALL else float("-inf"),
        -row["epoch"],
    ))


class B14CosineSchedule:
    """B14 lr_multiplier's exact formula, capped at B20's declared 60 epochs.

    Epoch-level schedule: skipped minibatches never call advance. A completely
    skipped epoch does not consume a schedule position.
    """

    def __init__(self, optimizer, base_lrs, max_epochs=MAX_EPOCHS):
        self.optimizer = optimizer
        self.base_lrs = list(base_lrs)
        self.max_epochs = max_epochs
        self.completed = 0
        self.apply()

    def apply(self):
        from src.proposed.b9_hpo import lr_multiplier
        factor = lr_multiplier(min(self.completed + 1, self.max_epochs), self.max_epochs, 0, "cosine")
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * factor

    def advance(self, successful_steps):
        if successful_steps > 0:
            self.completed += 1
            self.apply()

    def state_dict(self):
        return {"base_lrs": self.base_lrs, "max_epochs": self.max_epochs, "completed": self.completed}

    def load_state_dict(self, state):
        if state["base_lrs"] != self.base_lrs or state["max_epochs"] != self.max_epochs:
            raise RuntimeError("B20 schedule configuration changed during resume")
        self.completed = state["completed"]
        self.apply()


def capture_random_state(transform=None):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            # Dictionary transforms may have nested random array transforms outside
            # Compose.transforms (e.g. RandShiftIntensityd.shifter). Preserve all.
            "transform": copy.deepcopy(transform)}


def restore_random_state(state, transform=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    if transform is not None and state["transform"] is not None:
        transform.__dict__.clear()
        transform.__dict__.update(copy.deepcopy(state["transform"].__dict__))


class ProbabilityAudit:
    """Pooled means and exact positive quantiles; bounded negative quantiles.

    2^20 uniform bins bound negative quantile error to <9.54e-7 while avoiding
    storing ~1.8 billion negative voxel probabilities per development pass.
    """

    BINS = 1 << 20

    def __init__(self):
        self.positive = []
        self.negative_hist = np.zeros(self.BINS, dtype=np.int64)
        self.negative_sum = 0.0
        self.negative_count = 0

    def update(self, probability, truth):
        positive = np.asarray(probability[truth], dtype=np.float32)
        negative = np.asarray(probability[~truth], dtype=np.float32)
        self.positive.append(positive.copy())
        self.negative_sum += float(negative.sum(dtype=np.float64))
        self.negative_count += negative.size
        bins = np.minimum((negative * self.BINS).astype(np.int32), self.BINS - 1)
        self.negative_hist += np.bincount(bins, minlength=self.BINS)

    def summary(self):
        positive = np.concatenate(self.positive)
        cumulative = np.cumsum(self.negative_hist)
        negative = {}
        for percentile in (90, 95, 99):
            index = int(np.searchsorted(cumulative, (self.negative_count - 1) * percentile / 100 + 1))
            negative[f"p{percentile}"] = {"estimate": (index + .5) / self.BINS,
                                            "lower_bound": index / self.BINS,
                                            "upper_bound": (index + 1) / self.BINS}
        return {"positive_voxels": int(positive.size), "negative_voxels": self.negative_count,
                "mean_on_GT_positive": float(positive.mean(dtype=np.float64)),
                "mean_on_GT_negative": self.negative_sum / self.negative_count,
                "positive_quantiles": {f"p{p}": float(np.percentile(positive, p)) for p in (10, 25, 50, 75, 90)},
                "negative_quantiles": negative, "negative_quantile_bin_width": 1 / self.BINS,
                "negative_quantile_method": "pooled histogram; interval bounds explicitly reported",
                "diagnostic_only": True, "probability_transform_applied": False}
