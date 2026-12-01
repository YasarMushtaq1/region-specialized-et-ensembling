"""Run the resumable B9-HPO anchor, TPE, confirmation, and final phases."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import monai
import numpy as np
import optuna
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.proposed.b9_hpo import (
    INNER_SHA256, TrainingConfig, architecture_hash, fresh_model, gpu_cleanup_report,
    load_inner_split, lr_multiplier, train_run,
)

ROOT = PROJECT / "results/proposed_method/b9_hpo"
ANCHORS = ROOT / "anchors"
TRIALS = ROOT / "trials"
CONFIRMATIONS = ROOT / "confirmations"
FINAL = ROOT / "b9_hpo_final"
STORAGE = f"sqlite:///{ROOT / 'optuna.db'}"
STUDY_NAME = "b9_hpo_rezk_training_only_v1"
HPO_SEED = 314159
B9_METRICS = {"ET": 0.8927213549613953, "TC": 0.9203187823295593,
              "WT": 0.921424388885498, "Mean": 0.9114881753921509,
              "Small_ET": 0.8335345480380145}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "anchors", "phase2", "confirm", "final", "all"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2) + "\n")


def anchor_configs() -> list[TrainingConfig]:
    common = dict(lr_ratio=10, max_epochs=45, min_epochs=15, patience=8, seed=3)
    return [
        TrainingConfig("ANCHOR_A_CURRENT", "Adam", "cosine", 1e-4, weight_decay=1e-5,
                       warmup_epochs=0, poly_power=None, gradient_clip=None, **common),
        TrainingConfig("ANCHOR_B_ADAM_POLY", "Adam", "polynomial", 1e-4, weight_decay=1e-5,
                       warmup_epochs=0, poly_power=0.9, gradient_clip=None, **common),
        TrainingConfig("ANCHOR_C_ADAMW_WARMUP_COSINE", "AdamW", "cosine", 2e-4, weight_decay=1e-2,
                       warmup_epochs=2, poly_power=None, gradient_clip=1.0, **common),
    ]


def preflight() -> dict[str, Any]:
    train, val, categories = load_inner_split()
    first, first_hash = fresh_model(3); del first; gc.collect(); torch.cuda.empty_cache()
    second, second_hash = fresh_model(3); del second; gc.collect(); torch.cuda.empty_cache()
    if first_hash != second_hash: raise RuntimeError("B9-HPO deterministic initialization failed")
    report = {"status": "passed", "hpo_train_scans": len(train), "hpo_val_scans": len(val),
              "hpo_val_categories": dict(sorted({key: list(categories.values()).count(key) for key in set(categories.values())}.items())),
              "inner_split_sha256": INNER_SHA256, "architecture_sha256": architecture_hash(),
              "seed3_initial_state_sha256": first_hash,
              "scheduler_checks": {
                  "cosine_start": lr_multiplier(1, 45, 0, "cosine"),
                  "cosine_end": lr_multiplier(45, 45, 0, "cosine"),
                  "poly_start": lr_multiplier(1, 45, 0, "polynomial", 0.9),
                  "poly_end": lr_multiplier(45, 45, 0, "polynomial", 0.9),
                  "warmup_epoch1": lr_multiplier(1, 45, 2, "cosine"),
                  "warmup_epoch2": lr_multiplier(2, 45, 2, "cosine")},
              "official_validation_scans_accessed": 0, "test_samples_accessed": 0}
    if report["scheduler_checks"] != {"cosine_start": 1.0, "cosine_end": 0.0, "poly_start": 1.0,
                                      "poly_end": 0.0, "warmup_epoch1": 0.5, "warmup_epoch2": 1.0}:
        raise RuntimeError(f"Scheduler formula preflight failed: {report}")
    write_json(ROOT / "preflight.json", report); print(json.dumps(report, indent=2), flush=True); return report


def load_summary(path: Path) -> dict[str, Any]: return json.loads(path.read_text())


def run_anchors(args) -> list[dict[str, Any]]:
    if load_summary(ROOT / "preflight.json")["status"] != "passed": raise RuntimeError("HPO preflight required")
    train, val, categories = load_inner_split(); summaries = []; epoch0 = None
    for config in anchor_configs():
        directory = ANCHORS / config.run_name
        if (directory / "summary.json").exists(): summary = load_summary(directory / "summary.json")
        else: summary = train_run(config, directory, train, val, categories, args.num_workers, args.ministep, epoch0)
        if summary["pruned"]: raise RuntimeError("Anchor runs may not be pruned")
        if epoch0 is None: epoch0 = summary["epoch0_metrics"]
        summaries.append(summary)
    baseline = summaries[0]; threshold = baseline["Mean"] - 0.001
    eligible = [row for row in summaries if row["Mean"] >= threshold]
    winner = eligible[0]
    for candidate in eligible[1:]:
        if candidate["ET"] > winner["ET"] + 0.0005: winner = candidate
        elif abs(candidate["ET"] - winner["ET"]) <= 0.0005 and candidate["Mean"] > winner["Mean"]: winner = candidate
    family = {"ANCHOR_A_CURRENT": "current_cosine", "ANCHOR_B_ADAM_POLY": "adam_polynomial",
              "ANCHOR_C_ADAMW_WARMUP_COSINE": "adamw_warmup_cosine"}[winner["run_name"]]
    decision = {"status": "completed", "HPO_BASELINE": baseline, "anchors": summaries,
                "eligibility_mean_threshold": threshold, "winning_anchor": winner["run_name"],
                "winning_family": family, "reason": "highest ET among anchors satisfying the predefined mean constraint and tie rules",
                "official_validation_scans_accessed": 0, "test_samples_accessed": 0}
    write_json(ROOT / "phase1_summary.json", decision)
    with (ROOT / "phase1_anchors.csv").open("w", newline="") as handle:
        fields = ["run_name", "optimizer", "scheduler", "regional_lr", "B7_lr", "weight_decay", "ET", "TC", "WT", "Mean", "Small_ET", "best_epoch"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows({key: row[key] for key in fields} for row in summaries)
    print(json.dumps(decision, indent=2), flush=True); return summaries


def family_config(trial: optuna.Trial, family: str) -> TrainingConfig:
    regional_lr = trial.suggest_float("regional_lr", 5e-5, 3e-4, log=True)
    ratio = trial.suggest_categorical("lr_ratio", [5, 10, 20])
    clip_choice = trial.suggest_categorical("gradient_clip", ["none", "1.0"])
    warmup = trial.suggest_categorical("warmup_epochs", [0, 2, 5])
    if family == "adamw_warmup_cosine":
        optimizer, scheduler = "AdamW", "cosine"
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True); power = None
    else:
        optimizer = "Adam"; scheduler = "polynomial" if family == "adam_polynomial" else "cosine"
        wd_mode = trial.suggest_categorical("weight_decay_mode", ["zero", "log"])
        weight_decay = 0.0 if wd_mode == "zero" else trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
        power = trial.suggest_float("poly_power", 0.8, 1.0) if scheduler == "polynomial" else None
    return TrainingConfig(f"trial_{trial.number:03d}", optimizer, scheduler, regional_lr, ratio, weight_decay,
                          warmup, power, None if clip_choice == "none" else 1.0,
                          max_epochs=50, min_epochs=15, patience=8, seed=3)


def export_study(study, phase1):
    study.trials_dataframe().to_csv(ROOT / "trials_dataframe.csv", index=False)
    states = {state.name: sum(trial.state == state for trial in study.trials) for state in optuna.trial.TrialState}
    summaries = [load_summary(path) for path in sorted(TRIALS.glob("trial_*/summary.json"))]
    feasible = sorted([row for row in summaries if not row["pruned"] and row.get("feasible")], key=lambda row: (-row["ET"], -row["Mean"]))
    write_json(ROOT / "study_summary.json", {"study_name": STUDY_NAME, "winning_family": phase1["winning_family"],
               "total_trials": len(study.trials), "states": states, "feasible_completed": len(feasible),
               "official_validation_scans_accessed": 0, "test_samples_accessed": 0})
    if feasible: write_json(ROOT / "best_params.json", feasible[0])
    anchors = phase1["anchors"]
    fields = ["section", "run_name", "trial_number", "status", "feasible", "optimizer", "scheduler", "regional_lr", "B7_lr",
              "lr_ratio", "weight_decay", "warmup_epochs", "poly_power", "gradient_clip", "best_epoch", "ET", "TC", "WT", "Mean", "Small_ET"]
    rows = []
    for row in anchors: rows.append({**{key: "" for key in fields}, **{key: row.get(key, "") for key in fields}, "section": "ANCHOR", "status": "COMPLETE"})
    for row in summaries: rows.append({**{key: "" for key in fields}, **{key: row.get(key, "") for key in fields}, "section": "PHASE_II",
                                       "trial_number": row["run_name"].split("_")[-1], "status": "PRUNED" if row["pruned"] else "COMPLETE"})
    with (ROOT / "hpo_leaderboard.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def run_phase2(args):
    phase1 = load_summary(ROOT / "phase1_summary.json"); baseline = phase1["HPO_BASELINE"]
    train, val, categories = load_inner_split(); epoch0 = baseline["epoch0_metrics"]
    sampler = optuna.samplers.TPESampler(seed=HPO_SEED, n_startup_trials=4, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=15, interval_steps=1)
    ROOT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=STUDY_NAME, storage=STORAGE, direction="maximize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)
    def objective(trial):
        config = family_config(trial, phase1["winning_family"]); directory = TRIALS / config.run_name
        def prune(epoch, metrics):
            trial.report(metrics["ET_Dice"], epoch)
            if metrics["Arithmetic_Mean_Dice"] < baseline["Mean"] - 0.005: return True
            return trial.should_prune()
        try:
            summary = train_run(config, directory, train, val, categories, args.num_workers, args.ministep, epoch0, prune)
            feasible = (not summary["pruned"] and summary["Mean"] >= baseline["Mean"] - 0.001)
            summary.update({"trial_number": trial.number, "feasible": feasible,
                            "scientific_status": "PRUNED" if summary["pruned"] else ("FEASIBLE" if feasible else "INFEASIBLE_MEAN")})
            write_json(directory / "summary.json", summary)
            for key in ("Mean", "TC", "WT", "Small_ET", "feasible", "scientific_status", "initial_state_sha256", "architecture_sha256"):
                trial.set_user_attr(key, summary[key])
            if summary["pruned"]: raise optuna.TrialPruned()
            return summary["ET"]
        except optuna.TrialPruned: raise
        except Exception as error:
            write_json(directory / "failure.json", {"status": "FAIL", "type": type(error).__name__, "message": str(error),
                                                     "scientific_state_affected": False})
            raise
        finally:
            cleanup = gpu_cleanup_report(); trial.set_user_attr("post_trial_gpu_cleanup", cleanup)
    remaining = max(0, 10 - len(study.trials))
    if remaining: study.optimize(objective, n_trials=remaining, gc_after_trial=True, catch=(RuntimeError, torch.cuda.OutOfMemoryError))
    export_study(study, phase1); return study


def run_confirmations(args):
    phase1 = load_summary(ROOT / "phase1_summary.json"); baseline = phase1["HPO_BASELINE"]
    trials = [load_summary(path) for path in sorted(TRIALS.glob("trial_*/summary.json"))]
    top = sorted([row for row in trials if row.get("feasible") and not row["pruned"]], key=lambda row: (-row["ET"], -row["Mean"]))[:3]
    if len(top) < 3: raise RuntimeError("Fewer than three feasible completed HPO configurations")
    train, val, categories = load_inner_split(); epoch0 = baseline["epoch0_metrics"]; results = []
    for rank, candidate in enumerate(top, 1):
        base = TrainingConfig(candidate["run_name"], candidate["optimizer"], candidate["scheduler"], candidate["regional_lr"],
                              candidate["lr_ratio"], candidate["weight_decay"], candidate["warmup_epochs"], candidate["poly_power"],
                              candidate["gradient_clip"], 70, 15, 10, 3)
        for seed in (3, 17):
            config = replace(base, run_name=f"config_{rank}_trial_{candidate['trial_number']:03d}_seed_{seed}", seed=seed)
            directory = CONFIRMATIONS / f"config_{rank}_trial_{candidate['trial_number']:03d}" / f"seed_{seed}"
            summary = load_summary(directory / "summary.json") if (directory / "summary.json").exists() else train_run(
                config, directory, train, val, categories, args.num_workers, args.ministep, epoch0)
            summary["source_trial"] = candidate["trial_number"]; summary["config_rank"] = rank; results.append(summary)
    aggregates = []
    for rank in (1, 2, 3):
        rows = [row for row in results if row["config_rank"] == rank]
        aggregates.append({"config_rank": rank, "source_trial": rows[0]["source_trial"],
                           "mean_ET": float(np.mean([row["ET"] for row in rows])), "sd_ET": float(np.std([row["ET"] for row in rows])),
                           "mean_Mean": float(np.mean([row["Mean"] for row in rows])), "sd_Mean": float(np.std([row["Mean"] for row in rows])),
                           "mean_Small_ET": float(np.mean([row["Small_ET"] for row in rows])),
                           "eligible": float(np.mean([row["Mean"] for row in rows])) >= baseline["Mean"] - 0.001,
                           "config": asdict(replace(TrainingConfig(rows[0]["run_name"], rows[0]["optimizer"], rows[0]["scheduler"], rows[0]["regional_lr"],
                                                rows[0]["lr_ratio"], rows[0]["weight_decay"], rows[0]["warmup_epochs"], rows[0]["poly_power"],
                                                rows[0]["gradient_clip"], 100, 15, 10, 3), run_name="B9_HPO_FINAL"))})
    eligible = [row for row in aggregates if row["eligible"]]; winner = eligible[0]
    for candidate in eligible[1:]:
        if candidate["mean_ET"] > winner["mean_ET"] + 0.0005: winner = candidate
        elif abs(candidate["mean_ET"] - winner["mean_ET"]) <= 0.0005:
            if candidate["mean_Mean"] > winner["mean_Mean"]: winner = candidate
            elif candidate["mean_Mean"] == winner["mean_Mean"] and candidate["sd_ET"] < winner["sd_ET"]: winner = candidate
    report = {"status": "completed", "replicates": results, "aggregates": aggregates,
              "frozen_winner": winner, "official_validation_scans_accessed": 0, "test_samples_accessed": 0}
    write_json(ROOT / "confirmation_summary.json", report); write_json(ROOT / "frozen_hyperparameters.json", winner["config"])
    print(json.dumps(report, indent=2), flush=True); return report


def official_val_categories() -> dict[str, str]:
    path = PROJECT / "results/proposed_method/b9_regional_et/run_001/validation_per_case.csv"
    with path.open(newline="") as handle: return {row["case_ID"]: row["ET_volume_group"] for row in csv.DictReader(handle)}


def run_final(args):
    frozen = load_summary(ROOT / "frozen_hyperparameters.json")
    config = TrainingConfig(**frozen)
    train, _ = b1.load_split("train"); val, _ = b1.load_split("val"); categories = official_val_categories()
    summary = load_summary(FINAL / "summary.json") if (FINAL / "summary.json").exists() else train_run(
        config, FINAL, train, val, categories, args.num_workers, args.ministep, official_validation_scans=204)
    comparisons = {"B9star_minus_B9_ET": summary["ET"] - B9_METRICS["ET"],
                   "B9star_minus_B9_TC": summary["TC"] - B9_METRICS["TC"],
                   "B9star_minus_B9_WT": summary["WT"] - B9_METRICS["WT"],
                   "B9star_minus_B9_Mean": summary["Mean"] - B9_METRICS["Mean"],
                   "B9star_minus_B9_Small_ET": summary["Small_ET"] - B9_METRICS["Small_ET"]}
    final = {**summary, **comparisons, "minimum_success": summary["ET"] > B9_METRICS["ET"],
             "strong_success": comparisons["B9star_minus_B9_ET"] >= 0.002 and summary["Mean"] >= B9_METRICS["Mean"],
             "ET_at_least_0.895": summary["ET"] >= 0.895, "ET_at_least_0.900": summary["ET"] >= 0.900,
             "test_samples_accessed": 0, "next_study_started": False}
    write_json(ROOT / "final_b9star_summary.json", final); print(json.dumps(final, indent=2), flush=True); return final


def environment_report():
    ROOT.mkdir(parents=True, exist_ok=True)
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=PROJECT, text=True
        ).strip()
        git_commit = f"UNBORN:{branch}"
    report = {"optuna": optuna.__version__, "torch": torch.__version__, "monai": monai.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
              "git_commit": git_commit,
              "architecture_sha256": architecture_hash(), "inner_split_sha256": INNER_SHA256,
              "official_validation_scans_accessed_during_HPO": 0, "test_samples_accessed": 0}
    write_json(ROOT / "environment.json", report)


def main():
    args = parse_args(); environment_report()
    if args.stage == "preflight": preflight(); return
    if args.stage in ("anchors", "all"): run_anchors(args)
    if args.stage in ("phase2", "all"): run_phase2(args)
    if args.stage in ("confirm", "all"): run_confirmations(args)
    if args.stage in ("final", "all"): run_final(args)


if __name__ == "__main__": main()
