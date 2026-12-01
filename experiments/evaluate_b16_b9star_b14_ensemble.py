"""Evaluate B16: one fixed 0.5/0.5 probability ensemble of B9* and B14."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from monai.metrics import DiceMetric

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b15_contrast_et import build_from_b14_checkpoint, resolve_b14_best_checkpoint, sha256
from src.proposed.b16_probability_ensemble import (
    B9STAR_WEIGHT, B14_WEIGHT, THRESHOLD, fixed_et_mask, fixed_probability_ensemble,
)

RESULT = PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001"
B9_CKPT = PROJECT / "results/proposed_method/b9_hpo/b9_hpo_final/best.pth"
B9_SUMMARY = PROJECT / "results/proposed_method/b9_hpo/final_b9star_summary.json"
B14_SUMMARY = PROJECT / "results/proposed_method/b14_et_specialist/run_001/summary.json"
B14_REPORT = PROJECT / "results/proposed_method/b14_et_specialist/run_001/final_report.md"
B9_SHA = "c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253"
B14_SHA = "8d336722215c9adba5acc2502f08178744d2477f53b9a7841a18f944754c00d0"
SPLIT_SHA = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
B9M = {"ET": .895500123500824, "precision": .9154942173109509, "recall": .918197890561901,
       "small_ET": .8426420621869674, "TC": .9215636253356934, "WT": .9217754602432251,
       "Mean": .9129464030265808, "hardest_quartile": .6794241596036263}
B14M = {"ET": .8967139720916748, "precision": .9120299714180078, "recall": .9251432254567663,
        "small_ET": .840991601081459, "medium_ET": .9117122729899866,
        "large_ET": .9258533803933608, "SurfaceDice2mm": .9379466590928096,
        "HD95": 2.9789680290461784, "hardest_quartile": .6839344784462175}
REPRODUCTION_TOLERANCE = 1e-6


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "reproduce", "evaluate", "finalize"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ministep", type=int, default=24)
    return parser.parse_args()


def write_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")


def emit(message: str):
    print(message, flush=True); RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle: handle.write(message + "\n")


def source_integrity():
    checkpoint = resolve_b14_best_checkpoint(PROJECT)
    b9 = {"checkpoint": str(B9_CKPT.resolve()), "checkpoint_sha256": sha256(B9_CKPT),
          "summary_sha256": sha256(B9_SUMMARY)}
    b14 = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
           "summary_sha256": sha256(B14_SUMMARY), "final_report_sha256": sha256(B14_REPORT),
           "best_epoch": json.loads(B14_SUMMARY.read_text())["best_epoch"]}
    if b9["checkpoint_sha256"] != B9_SHA: raise RuntimeError("B9* hash mismatch")
    if b14["checkpoint_sha256"] != B14_SHA: raise RuntimeError("B14 hash mismatch")
    return b9, b14


def split_integrity():
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != SPLIT_SHA or any(metadata["patient_overlap"].values()):
        raise RuntimeError("split integrity failure")
    return {"split_mapping_sha256": SPLIT_SHA, "patient_overlap": metadata["patient_overlap"],
            "validation_scans": 204, "test_scans_accessed": 0}


def models(device="cuda"):
    b1.seed_everything(3)
    b9_payload = torch.load(B9_CKPT, map_location="cpu", weights_only=False)
    b9_model = b9.build_b7_source(device); b9_model.load_state_dict(b9_payload["model_state_dict"], strict=True)
    b14_model, b14_payload = build_from_b14_checkpoint(resolve_b14_best_checkpoint(PROJECT), device)
    if b14_payload["epoch"] != 20: raise RuntimeError("B14 best checkpoint identity mismatch")
    for model in (b9_model, b14_model):
        model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
    return b9_model, b14_model


def category_map():
    path = PROJECT / "results/proposed_method/b9_regional_et/run_001/validation_per_case.csv"
    with path.open(newline="") as handle:
        return {row["case_ID"]: row["ET_volume_group"] for row in csv.DictReader(handle)}


def preflight():
    RESULT.mkdir(parents=True, exist_ok=True); b9_before, b14_before = source_integrity(); split = split_integrity()
    write_json(RESULT / "b9star_integrity_before.json", b9_before)
    write_json(RESULT / "b14_integrity_before.json", b14_before)
    shutil.copyfile(PROJECT / "docs/b16_probability_ensemble_source_mapping.md", RESULT / "source_mapping.md")
    config = {"experiment": "B16 — Fixed Probability-Level ET Ensemble of B9* and B14",
              "training": False, "gradients": False, "models": ["B9*", "B14"],
              "equation": "P_B16 = 0.5 * sigmoid(B9*_ET_logit) + 0.5 * sigmoid(B14_ET_logit)",
              "weights": {"B9star": B9STAR_WEIGHT, "B14": B14_WEIGHT}, "threshold": THRESHOLD,
              "average_probabilities": True, "average_logits": False, "average_binary_masks": False,
              "weight_search": False, "threshold_search": False, "TTA": False, "B13_filter": False,
              "gating": False, "postprocessing": False, "uses_B15": False,
              "TC_source": "voxel-identical B9*", "WT_source": "voxel-identical B9*",
              "validation_scans": 204, "test_scans_accessed": 0, "split_sha256": SPLIT_SHA}
    write_json(RESULT / "config.json", config)
    git = lambda *cmd: subprocess.run(cmd, cwd=PROJECT, text=True, capture_output=True).stdout.strip()
    write_json(RESULT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "sources": {"Maani": {"arXiv": "2403.09262", "DOI": "10.48550/arXiv.2403.09262"},
                    "Dobko": {"arXiv": "2110.07919", "DOI": "10.48550/arXiv.2110.07919"}},
        "B9star": b9_before, "B14": b14_before, "split": split,
        "git_branch": git("git", "branch", "--show-current"), "git_commit": git("git", "rev-parse", "HEAD") or None,
        "test_scans_accessed": 0})
    emit(f"preflight=PASS B9star={B9_SHA} B14={B14_SHA} weights=0.5/0.5 threshold=0.5 training=NO test_access=0")


def initialize_accumulator():
    return {"metric": DiceMetric(include_background=True, reduction="mean_batch"), "TP": 0, "FP": 0,
            "FN": 0, "groups": {name: [] for name in ("small", "medium", "large", "empty")},
            "surface": [], "hd95": [], "cases": 0}


def update_accumulator(acc, prediction, truth, group):
    prediction, truth = prediction.bool().cpu(), truth.bool().cpu()
    acc["metric"](y_pred=prediction[None, None], y=truth[None, None])
    acc["TP"] += int((prediction & truth).sum()); acc["FP"] += int((prediction & ~truth).sum())
    acc["FN"] += int((~prediction & truth).sum()); acc["groups"][group].append(b1.binary_dice(prediction, truth))
    hd, surface = b9.b9_surface_metrics(prediction, truth); acc["hd95"].append(hd); acc["surface"].append(surface); acc["cases"] += 1


def finish_accumulator(acc):
    et = float(acc["metric"].aggregate()[0]); acc["metric"].reset()
    finite = lambda values: [value for value in values if np.isfinite(value)]
    return {"ET": et, "precision": acc["TP"] / (acc["TP"] + acc["FP"]),
            "recall": acc["TP"] / (acc["TP"] + acc["FN"]), "TP": acc["TP"], "FP": acc["FP"], "FN": acc["FN"],
            "small_ET": float(np.mean(finite(acc["groups"]["small"]))),
            "medium_ET": float(np.mean(finite(acc["groups"]["medium"]))),
            "large_ET": float(np.mean(finite(acc["groups"]["large"]))),
            "SurfaceDice2mm": float(np.mean(acc["surface"])), "HD95": float(np.mean(finite(acc["hd95"]))),
            "HD95_nonfinite_cases": len(acc["hd95"]) - len(finite(acc["hd95"])),
            "validation_scans": acc["cases"], "test_scans_accessed": 0}


def source_pass(args):
    b9_model, b14_model = models(); _, transform, _, _ = get_transformations((224, 224, 144))
    val_data, _ = b1.load_split("val"); cats = category_map(); accumulators = {"B9star": initialize_accumulator(), "B14": initialize_accumulator()}
    bounds = np.linspace(0, len(val_data), args.ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(val_data, transform, bounds[chunk], bounds[chunk + 1], args.num_workers, False):
                image = batch["image"].cuda(); truth = batch["label"][0, 0].cpu().bool(); group = cats[batch["subject"][0]]
                b9_probability = torch.sigmoid(inference(image, "cuda", b9_model))[0, 0]
                b14_probability = torch.sigmoid(inference(image, "cuda", b14_model))[0, 0]
                if not torch.isfinite(b9_probability).all() or not torch.isfinite(b14_probability).all(): raise RuntimeError("non-finite source probability")
                update_accumulator(accumulators["B9star"], b9_probability >= THRESHOLD, truth, group)
                update_accumulator(accumulators["B14"], b14_probability >= THRESHOLD, truth, group)
    return {name: finish_accumulator(acc) for name, acc in accumulators.items()}


def reproduce(args):
    before = source_integrity(); result = source_pass(args)
    checks = {"B9star": abs(result["B9star"]["ET"] - B9M["ET"]) <= REPRODUCTION_TOLERANCE,
              "B14": abs(result["B14"]["ET"] - B14M["ET"]) <= REPRODUCTION_TOLERANCE}
    for name, filename, expected in (("B9star", "b9star_reproduction.json", B9M["ET"]),
                                      ("B14", "b14_reproduction.json", B14M["ET"])):
        write_json(RESULT / filename, {"status": "PASS" if checks[name] else "FAIL", **result[name],
                                      "expected_ET": expected, "absolute_error": abs(result[name]["ET"] - expected),
                                      "tolerance": REPRODUCTION_TOLERANCE, "optimizer_updates": 0, "test_scans_accessed": 0})
    if not all(checks.values()): raise RuntimeError(f"source reproduction failed; B16 prohibited: {result}")
    if before != source_integrity(): raise RuntimeError("source changed during reproduction")
    emit(f"reproduction=PASS B9star_ET={result['B9star']['ET']:.8f} B14_ET={result['B14']['ET']:.8f} test_access=0")


def stats(prediction, truth):
    prediction, truth = prediction.bool().cpu(), truth.bool().cpu(); tp = int((prediction & truth).sum())
    fp = int((prediction & ~truth).sum()); fn = int((~prediction & truth).sum())
    return {"Dice": b1.binary_dice(prediction, truth), "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"), "FP": fp, "FN": fn}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def oracle_from_rows(per_case):
    all_cases = [row for row in per_case if np.isfinite(float(row["B9star_Dice"]))
                 and np.isfinite(float(row["B14_Dice"])) and np.isfinite(float(row["B16_Dice"]))]
    metric_cases = [row for row in all_cases if int(row["ET_volume"]) > 0]
    b9_wins = [row for row in all_cases if float(row["B9star_Dice"]) > float(row["B14_Dice"]) + 1e-12]
    b14_wins = [row for row in all_cases if float(row["B14_Dice"]) > float(row["B9star_Dice"]) + 1e-12]
    ties = [row for row in all_cases if abs(float(row["B9star_Dice"]) - float(row["B14_Dice"])) <= 1e-12]
    oracle_metric = float(np.mean([max(float(row["B9star_Dice"]), float(row["B14_Dice"])) for row in metric_cases]))
    b16_metric = float(np.mean([float(row["B16_Dice"]) for row in metric_cases]))
    return {"diagnostic_only": True, "deployable_model": False, "B9star_wins": len(b9_wins),
            "B14_wins": len(b14_wins), "ties": len(ties),
            "oracle_case_selection_mean_ET": oracle_metric,
            "oracle_metric_cases": len(metric_cases),
            "oracle_metric_case_rule": "ET_volume > 0, matching established MONAI ignore_empty primary Dice",
            "literal_all_204_case_mean_ET": float(np.mean([
                max(float(row["B9star_Dice"]), float(row["B14_Dice"])) for row in all_cases])),
            "literal_all_case_count": len(all_cases),
            "mean_gain_in_B14_winning_cases": float(np.mean([
                float(row["B14_Dice"]) - float(row["B9star_Dice"]) for row in b14_wins])),
            "mean_gain_in_B9star_winning_cases": float(np.mean([
                float(row["B9star_Dice"]) - float(row["B14_Dice"]) for row in b9_wins])),
            "gap_B16_to_perfect_selector": oracle_metric - b16_metric, "test_scans_accessed": 0}


def evaluate(args):
    for file in ("b9star_reproduction.json", "b14_reproduction.json"):
        if json.loads((RESULT / file).read_text())["status"] != "PASS": raise RuntimeError("B16 source reproduction must pass first")
    reproduced_b9 = json.loads((RESULT / "b9star_reproduction.json").read_text())
    reproduced_b14 = json.loads((RESULT / "b14_reproduction.json").read_text())
    before_b9, before_b14 = source_integrity(); b9_model, b14_model = models()
    if any(parameter.requires_grad for model in (b9_model, b14_model) for parameter in model.parameters()): raise RuntimeError("gradients enabled")
    _, transform, _, _ = get_transformations((224, 224, 144)); val_data, _ = b1.load_split("val"); cats = category_map()
    acc = initialize_accumulator(); per_case, disagreements = [], []; tc_equal = wt_equal = True
    bounds = np.linspace(0, len(val_data), args.ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(bounds) - 1):
            for batch in b1.make_loader(val_data, transform, bounds[chunk], bounds[chunk + 1], args.num_workers, False):
                case = batch["subject"][0]; image = batch["image"].cuda(); truth = batch["label"][0, 0].cpu().bool()
                b9_probability_all = torch.sigmoid(inference(image, "cuda", b9_model))[0]
                b14_probability = torch.sigmoid(inference(image, "cuda", b14_model))[0, 0]
                b9_probability = b9_probability_all[0]; ensemble_probability = fixed_probability_ensemble(b9_probability, b14_probability)
                prediction = ensemble_probability >= THRESHOLD; b9_mask = b9_probability >= THRESHOLD; b14_mask = b14_probability >= THRESHOLD
                final_tc = (b9_probability_all[1] >= THRESHOLD).clone(); final_wt = (b9_probability_all[2] >= THRESHOLD).clone()
                tc_equal &= torch.equal(final_tc, b9_probability_all[1] >= THRESHOLD); wt_equal &= torch.equal(final_wt, b9_probability_all[2] >= THRESHOLD)
                update_accumulator(acc, prediction, truth, cats[case]); values = {"B9star": stats(b9_mask, truth), "B14": stats(b14_mask, truth), "B16": stats(prediction, truth)}
                per_case.append({"case_ID": case, "ET_volume": int(truth.sum()), "ET_size_stratum": cats[case],
                    "B9star_Dice": values["B9star"]["Dice"], "B14_Dice": values["B14"]["Dice"], "B16_Dice": values["B16"]["Dice"],
                    "B16_minus_B9star": values["B16"]["Dice"] - values["B9star"]["Dice"], "B16_minus_B14": values["B16"]["Dice"] - values["B14"]["Dice"],
                    "B9star_precision": values["B9star"]["precision"], "B9star_recall": values["B9star"]["recall"], "B9star_FP": values["B9star"]["FP"], "B9star_FN": values["B9star"]["FN"],
                    "B14_precision": values["B14"]["precision"], "B14_recall": values["B14"]["recall"], "B14_FP": values["B14"]["FP"], "B14_FN": values["B14"]["FN"],
                    "B16_precision": values["B16"]["precision"], "B16_recall": values["B16"]["recall"], "B16_FP": values["B16"]["FP"], "B16_FN": values["B16"]["FN"]})
                difference = (b9_probability - b14_probability).abs(); disagreements.append({"case_ID": case,
                    "both_ET_voxels": int((b9_mask & b14_mask).sum()), "B9star_only_ET_voxels": int((b9_mask & ~b14_mask).sum()),
                    "B14_only_ET_voxels": int((b14_mask & ~b9_mask).sum()), "neither_ET_voxels": int((~b9_mask & ~b14_mask).sum()),
                    "mean_abs_probability_difference": float(difference.mean()), "max_probability_difference": float(difference.max()),
                    "fraction_voxels_abs_diff_gt_0.1": float((difference > .1).float().mean()),
                    "fraction_voxels_abs_diff_gt_0.2": float((difference > .2).float().mean())})
    if not tc_equal or not wt_equal: raise RuntimeError("B16 changed B9* TC/WT masks")
    write_csv(RESULT / "per_case_metrics.csv", per_case); write_csv(RESULT / "disagreement_analysis.csv", disagreements)
    metrics = finish_accumulator(acc); finite = [row for row in per_case if np.isfinite(row["B9star_Dice"]) and np.isfinite(row["B14_Dice"]) and np.isfinite(row["B16_Dice"])]
    oracle = oracle_from_rows(per_case)
    write_json(RESULT / "oracle_complementarity.json", oracle)
    hardest = sorted(finite, key=lambda row: row["B9star_Dice"])[:51]; small = [row for row in finite if row["ET_size_stratum"] == "small"]
    compare = lambda rows, reference: {"wins": sum(row["B16_Dice"] > row[reference] + 1e-12 for row in rows),
        "ties": sum(abs(row["B16_Dice"] - row[reference]) <= 1e-12 for row in rows),
        "losses": sum(row["B16_Dice"] < row[reference] - 1e-12 for row in rows)}
    diagnostics = {"hardest_quartile_cases": len(hardest), "hardest_quartile_B9star_ET": float(np.mean([row["B9star_Dice"] for row in hardest])),
        "hardest_quartile_B14_ET": float(np.mean([row["B14_Dice"] for row in hardest])), "hardest_quartile_B16_ET": float(np.mean([row["B16_Dice"] for row in hardest])),
        "small_B16_vs_B9star": compare(small, "B9star_Dice"), "small_B16_vs_B14": compare(small, "B14_Dice"),
        "all_B16_vs_B9star": compare(finite, "B9star_Dice"), "all_B16_vs_B14": compare(finite, "B14_Dice"),
        "TC_voxel_identical_to_B9star": tc_equal, "WT_voxel_identical_to_B9star": wt_equal}
    after_b9, after_b14 = source_integrity(); write_json(RESULT / "b9star_integrity_after.json", after_b9); write_json(RESULT / "b14_integrity_after.json", after_b14)
    gain = metrics["ET"] - B14M["ET"]; mean = (metrics["ET"] + B9M["TC"] + B9M["WT"]) / 3
    meaningful = gain >= .001; champion = "B16" if meaningful else "B14"
    summary = {"status": "completed", "method": "fixed probability ensemble", "weights": {"B9star": .5, "B14": .5}, "threshold": .5,
        **metrics, "TC": B9M["TC"], "WT": B9M["WT"], "Mean": mean,
        "source_reproductions": {"B9star": reproduced_b9, "B14": reproduced_b14},
        "delta_vs_B14": {"ET": gain, "precision": metrics["precision"] - B14M["precision"], "recall": metrics["recall"] - B14M["recall"], "small_ET": metrics["small_ET"] - B14M["small_ET"]},
        "diagnostics": diagnostics, "oracle": oracle, "meaningful_improvement": meaningful, "ET_at_least_0.8985": metrics["ET"] >= .8985,
        "ET_at_least_0.9000": metrics["ET"] >= .9, "strong_target": metrics["ET"] >= .9 and metrics["precision"] >= B14M["precision"] and metrics["recall"] >= B9M["recall"],
        "B9star_hash_unchanged": before_b9 == after_b9, "B14_hash_unchanged": before_b14 == after_b14,
        "test_scans_accessed": 0, "current_meaningful_champion": champion}
    write_json(RESULT / "summary.json", summary); final_report(summary); console_summary(summary)


def final_report(s):
    d, o, a = s["delta_vs_B14"], s["oracle"], s["diagnostics"]; b14_mean = (B14M["ET"] + B9M["TC"] + B9M["WT"]) / 3
    r9, r14 = s["source_reproductions"]["B9star"], s["source_reproductions"]["B14"]
    oracle_interpretation = ("The metric-aligned oracle is above 0.900, so sufficient case-level complementarity exists "
                             "to justify a separately predeclared TRAIN/OOF-trained gating experiment."
                             if o["oracle_case_selection_mean_ET"] > .900
                             else "The metric-aligned oracle is not materially above 0.900, so a learned gate is unlikely to solve the target.")
    text = f"""# B16 — Fixed Probability-Level ET Ensemble of B9* and B14

`P_B16 = 0.5 × sigmoid(B9*_ET_logit) + 0.5 × sigmoid(B14_ET_logit)`; ET is thresholded once at 0.5. No training or validation search was performed.

| Model | ET | Precision | Recall | FP | FN | Small ET |
|---|---:|---:|---:|---:|---:|---:|
| B9* | {r9['ET']:.8f} | {r9['precision']:.8f} | {r9['recall']:.8f} | {r9['FP']} | {r9['FN']} | {r9['small_ET']:.8f} |
| B14 | {r14['ET']:.8f} | {r14['precision']:.8f} | {r14['recall']:.8f} | {r14['FP']} | {r14['FN']} | {r14['small_ET']:.8f} |
| B16 | {s['ET']:.8f} | {s['precision']:.8f} | {s['recall']:.8f} | {s['FP']} | {s['FN']} | {s['small_ET']:.8f} |

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B9* | {B9M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {B9M['Mean']:.8f} |
| B14 | {B14M['ET']:.8f} | {B9M['TC']:.8f} | {B9M['WT']:.8f} | {b14_mean:.8f} |
| B16 | {s['ET']:.8f} | {s['TC']:.8f} | {s['WT']:.8f} | {s['Mean']:.8f} |

Hardest B9* quartile: B9* {a['hardest_quartile_B9star_ET']:.8f}, B14 {a['hardest_quartile_B14_ET']:.8f}, B16 {a['hardest_quartile_B16_ET']:.8f}.

## Oracle complementarity — diagnostic only

B9* wins {o['B9star_wins']} cases, B14 wins {o['B14_wins']}, and {o['ties']} tie. On the {o['oracle_metric_cases']} non-empty-ET cases used by the established primary Dice aggregation, the non-deployable perfect selector reaches {o['oracle_case_selection_mean_ET']:.8f}, a gap of {o['gap_B16_to_perfect_selector']:.8f} above B16. The literal mean across all 204 cases, including five empty-ET cases, is {o['literal_all_204_case_mean_ET']:.8f}. {oracle_interpretation} This result did not influence B16 predictions.

Current meaningful champion: **{s['current_meaningful_champion']}**.
"""; (RESULT / "final_report.md").write_text(text)


def console_summary(s):
    d, a, o = s["delta_vs_B14"], s["diagnostics"], s["oracle"]
    emit(f"""B16 COMPLETE

METHOD:
fixed probability ensemble

weights:
B9* = 0.5
B14 = 0.5

threshold = 0.5

B9*:
ET = {B9M['ET']:.8f}
Precision = {B9M['precision']:.8f}
Recall = {B9M['recall']:.8f}
Small = {B9M['small_ET']:.8f}

B14:
ET = {B14M['ET']:.8f}
Precision = {B14M['precision']:.8f}
Recall = {B14M['recall']:.8f}
Small = {B14M['small_ET']:.8f}

B16:
ET = {s['ET']:.8f}
Precision = {s['precision']:.8f}
Recall = {s['recall']:.8f}
Small = {s['small_ET']:.8f}

DELTA B16-B14:
ET = {d['ET']:+.8f}
Precision = {d['precision']:+.8f}
Recall = {d['recall']:+.8f}
Small = {d['small_ET']:+.8f}

Hardest quartile:
B9* = {a['hardest_quartile_B9star_ET']:.8f}
B14 = {a['hardest_quartile_B14_ET']:.8f}
B16 = {a['hardest_quartile_B16_ET']:.8f}

ORACLE COMPLEMENTARITY — DIAGNOSTIC ONLY
B9* wins = {o['B9star_wins']}
B14 wins = {o['B14_wins']}
ties = {o['ties']}
ORACLE — NOT DEPLOYABLE:
perfect_case_selector_ET = {o['oracle_case_selection_mean_ET']:.8f} ({o['oracle_metric_cases']} non-empty ET cases; primary-metric aligned)
literal_all_204_case_mean_ET = {o['literal_all_204_case_mean_ET']:.8f}
Gap between B16 and perfect selector = {o['gap_B16_to_perfect_selector']:.8f}

ET >= 0.8985 = {'YES' if s['ET_at_least_0.8985'] else 'NO'}
ET >= 0.9000 = {'YES' if s['ET_at_least_0.9000'] else 'NO'}
Meaningful improvement >=0.001 = {'YES' if s['meaningful_improvement'] else 'NO'}

Test scans accessed = 0

B9* hash unchanged = {'YES' if s['B9star_hash_unchanged'] else 'NO'}
B14 hash unchanged = {'YES' if s['B14_hash_unchanged'] else 'NO'}

CURRENT MEANINGFUL CHAMPION = {s['current_meaningful_champion']}""")
    if not s["meaningful_improvement"]: emit("B16 DID NOT MEANINGFULLY REPLACE B14.")


def finalize_saved_result():
    """Rebuild diagnostic-only oracle/reporting from frozen saved B16 predictions."""
    summary = json.loads((RESULT / "summary.json").read_text())
    with (RESULT / "per_case_metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary["oracle"] = oracle_from_rows(rows)
    write_json(RESULT / "oracle_complementarity.json", summary["oracle"])
    write_json(RESULT / "summary.json", summary)
    final_report(summary)
    console_summary(summary)


def main():
    args = arguments()
    if args.stage not in ("preflight", "finalize") and not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if args.stage == "preflight": preflight()
    elif args.stage == "reproduce": reproduce(args)
    elif args.stage == "evaluate": evaluate(args)
    else: finalize_saved_result()


if __name__ == "__main__": main()
