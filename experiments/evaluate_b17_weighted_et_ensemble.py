"""B17 staged development selection, freeze, and one sealed-test evaluation."""
from __future__ import annotations

import argparse, csv, ctypes, gc, json, os, platform, socket, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from experiments import train_b1_et_refinement as b1
from experiments import train_b9_regional_et as b9
from experiments import evaluate_b16_b9star_b14_ensemble as b16
from src.modules.preprocessing import get_transformations
from src.modules.training import inference
from src.proposed.b15_contrast_et import sha256
from src.proposed.b17_weighted_fusion import (
    BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, PLATEAU_TOLERANCE, THRESHOLD, WEIGHTS_B14,
    bootstrap_stability, canonical_config_hash, select_stable_weight, weighted_probability_fusion,
)

RESULT = PROJECT / "results/proposed_method/b17_weighted_et_ensemble/run_001"
TEST_MANIFEST = PROJECT / "data/splits/test.csv"
TEST_MANIFEST_SHA = "f8b335905fe85867481f2c35cbf54bc11326b4581f5ecd735e8c5e6690ff3bbe"
B16_SUMMARY = PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/summary.json"
B16_CONFIG = PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/config.json"
B16_SUMMARY_SHA = "4361a62f382ab8d31ab3374b0324ae3c1df22d449fe1d1d33156198cd17b17ea"
B16_CONFIG_SHA = "1e171a79dafec2b79d484646916c0af6295ffc75e85b2dcc30d9d117d6c467fa"
B16_ET = .8992948532104492
SIZE_THRESHOLDS = {"small_upper_voxels": 10878.333333333332, "medium_upper_voxels": 24953.666666666664}


def args():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("stage", choices=("preflight", "develop", "test"))
    p.add_argument("--num-workers", type=int, default=0); p.add_argument("--ministep", type=int, default=24); return p.parse_args()
def write_json(path, value): path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
def emit(message):
    print(message, flush=True); RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle: handle.write(message + "\n")
def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
def git(*command): return subprocess.run(command, cwd=PROJECT, text=True, capture_output=True).stdout.strip()
def release_case_memory(*objects):
    """Release large transient 3D metric buffers between cases.

    MONAI's surface metrics allocate several full-volume CPU work arrays.  The C
    allocator can retain those freed arenas during a 61-weight sweep, so return
    them to the OS explicitly.  This affects resources only, never metric data.
    """
    del objects
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


def integrity():
    b9, b14 = b16.source_integrity()
    values = {"B9star_checkpoint": b9, "B14_checkpoint": b14,
              "B16_summary": {"path": str(B16_SUMMARY), "sha256": sha256(B16_SUMMARY)},
              "B16_config": {"path": str(B16_CONFIG), "sha256": sha256(B16_CONFIG)}}
    if values["B16_summary"]["sha256"] != B16_SUMMARY_SHA or values["B16_config"]["sha256"] != B16_CONFIG_SHA:
        raise RuntimeError("B16 artifacts changed")
    return values


def preflight():
    RESULT.mkdir(parents=True, exist_ok=True); before = integrity(); write_json(RESULT / "integrity_before.json", before)
    if sha256(TEST_MANIFEST) != TEST_MANIFEST_SHA: raise RuntimeError("sealed test manifest changed")
    meta = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if meta["scan_counts"] != {"train": 792, "val": 204, "test": 255} or any(meta["patient_overlap"].values()): raise RuntimeError("split failure")
    config = {"experiment": "B17 — Validation-Selected Probability Fusion of B9* and B14",
        "development_set_status": "development/model-selection; not unbiased final evaluation", "development_count": 204,
        "sealed_test_count": 255, "test_scans_accessed": 0, "training": False, "gradients": False,
        "fusion": "(1-w_B14)*sigmoid(B9*_ET_logit)+w_B14*sigmoid(B14_ET_logit)", "threshold": THRESHOLD,
        "B14_weight_candidates": list(WEIGHTS_B14), "candidate_count": len(WEIGHTS_B14), "step": .01,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "plateau_tolerance": PLATEAU_TOLERANCE,
        "selection_rule": ["ET within max-0.0002", "highest bootstrap lower CI", "highest small ET", "closest to 0.50", "lower B14 weight"],
        "no_threshold_search": True, "no_TTA": True, "no_postprocessing": True, "no_gate": True,
        "no_B13_filter": True, "no_B15_input": True, "TC_WT_source": "voxel-identical B9*"}
    write_json(RESULT / "config.json", config)
    (RESULT / "source_mapping.md").write_text((PROJECT / "docs/b17_weighted_fusion_source_mapping.md").read_text())
    write_json(RESULT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "platform": platform.platform(), "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "sources": {"Lindemann": "https://papers.miccai.org/miccai-2026-sat/BraTS_METS_016.html",
                    "Lou": "https://papers.miccai.org/miccai-2026-sat/BraTS_METS_017.html"},
        "integrity": before, "split_sha256": b16.SPLIT_SHA, "test_manifest_sha256": TEST_MANIFEST_SHA,
        "git_branch": git("git", "branch", "--show-current"), "git_commit": git("git", "rev-parse", "HEAD") or None,
        "test_scans_accessed": 0})
    emit("preflight=PASS development=204 sealed_test=255 candidates=61 threshold=0.5 test_access=0")


def volume_group(voxels):
    if voxels == 0: return "empty"
    if voxels <= SIZE_THRESHOLDS["small_upper_voxels"]: return "small"
    if voxels <= SIZE_THRESHOLDS["medium_upper_voxels"]: return "medium"
    return "large"
def case_stats(pred, truth):
    pred, truth = pred.bool().cpu(), truth.bool().cpu(); tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    return {"Dice": float("nan") if not truth.any() else b1.binary_dice(pred, truth), "TP": tp, "FP": fp, "FN": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan")}
def new_accumulator(): return {"TP": 0, "FP": 0, "FN": 0, "dice": [], "groups": {key: [] for key in ("small", "medium", "large", "empty")}, "surface": [], "hd95": [], "cases": []}
def add_case(acc, pred, truth, subject, group, b16_mask=None):
    values = case_stats(pred, truth); acc["TP"] += values["TP"]; acc["FP"] += values["FP"]; acc["FN"] += values["FN"]
    acc["dice"].append(values["Dice"]); acc["groups"][group].append(values["Dice"])
    hd, surface = b9.b9_surface_metrics(pred, truth); acc["hd95"].append(hd); acc["surface"].append(surface)
    record = {"case_ID": subject, "ET_volume": int(truth.sum()), "ET_size_stratum": group, **values,
              "SurfaceDice2mm": surface, "HD95": hd}
    if b16_mask is not None:
        record["voxels_added_vs_B16"] = int((pred & ~b16_mask).sum()); record["voxels_removed_vs_B16"] = int((~pred & b16_mask).sum())
    acc["cases"].append(record)
def finish_accumulator(acc, tc=b16.B9M["TC"], wt=b16.B9M["WT"]):
    finite = lambda values: [value for value in values if np.isfinite(value)]
    et = float(np.nanmean(acc["dice"])); tp, fp, fn = acc["TP"], acc["FP"], acc["FN"]
    return {"ET": et, "precision": tp/(tp+fp), "recall": tp/(tp+fn), "TP": tp, "FP": fp, "FN": fn,
        "small_ET": float(np.mean(finite(acc["groups"]["small"]))), "medium_ET": float(np.mean(finite(acc["groups"]["medium"]))),
        "large_ET": float(np.mean(finite(acc["groups"]["large"]))), "SurfaceDice2mm": float(np.mean(acc["surface"])),
        "HD95": float(np.mean(finite(acc["hd95"]))), "HD95_nonfinite_cases": len(acc["hd95"])-len(finite(acc["hd95"])),
        "TC": tc, "WT": wt, "Mean": (et+tc+wt)/3, "scans": len(acc["cases"])}


def plot_curves(rows, selected_weight):
    weights = [row["B14_weight"] for row in rows]; fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for axis, key, title in zip(axes.flat, ("ET", "precision", "recall", "small_ET"), ("ET Dice", "Precision", "Recall", "Small ET Dice")):
        axis.plot(weights, [row[key] for row in rows]); axis.axvline(.5, color="gray", linestyle="--", label="B16")
        axis.axvline(selected_weight, color="red", linestyle=":", label="B17 selected"); axis.set(xlabel="B14 fusion weight", ylabel=title); axis.grid(True, alpha=.3); axis.legend()
    fig.tight_layout(); fig.savefig(RESULT / "development_weight_curves.png", dpi=160); plt.close(fig)


def develop(a):
    if (RESULT / "frozen_b17_config.json").exists(): raise RuntimeError("B17 weight already frozen; development cannot rerun")
    if json.loads((RESULT / "config.json").read_text())["test_scans_accessed"] != 0: raise RuntimeError("test access before freeze")
    source_before = integrity(); model9, model14 = b16.models(); _, transform, _, _ = get_transformations((224,224,144))
    development, _ = b1.load_split("val"); accumulators = {weight: new_accumulator() for weight in WEIGHTS_B14}
    bounds = np.linspace(0, len(development), a.ministep).astype(int); began = time.perf_counter()
    with torch.inference_mode():
        seen = 0
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(development, transform, bounds[chunk], bounds[chunk+1], a.num_workers, False):
                image = batch["image"].cuda(); truth = batch["label"][0,0].cpu().bool(); subject = batch["subject"][0]; group = volume_group(int(truth.sum()))
                probability9 = torch.sigmoid(inference(image,"cuda",model9))[0,0]; probability14 = torch.sigmoid(inference(image,"cuda",model14))[0,0]
                b16_mask = weighted_probability_fusion(probability9, probability14, .5) >= THRESHOLD
                b16_cpu = b16_mask.cpu()
                for weight in WEIGHTS_B14:
                    pred = (weighted_probability_fusion(probability9, probability14, weight) >= THRESHOLD).cpu()
                    add_case(accumulators[weight], pred, truth, subject, group, b16_cpu)
                seen += 1
                if seen % 10 == 0 or seen == 204: emit(f"development_sweep cases={seen}/204 elapsed_seconds={time.perf_counter()-began:.1f}")
                del pred, b16_cpu, b16_mask, probability14, probability9, truth, image, batch
                torch.cuda.empty_cache()
                release_case_memory()
    sweep = []
    for weight in WEIGHTS_B14:
        row = {"B14_weight": weight, "B9star_weight": 1-weight, **finish_accumulator(accumulators[weight])}; sweep.append(row)
    b16_row = sweep[WEIGHTS_B14.index(.5)]
    reproduction = {"status": "PASS" if abs(b16_row["ET"]-B16_ET)<=1e-6 else "FAIL", **b16_row,
                    "expected_ET": B16_ET, "absolute_error": abs(b16_row["ET"]-B16_ET), "tolerance": 1e-6, "test_scans_accessed": 0}
    write_json(RESULT / "b16_reproduction.json", reproduction)
    if reproduction["status"] != "PASS": raise RuntimeError("B16 reproduction failed; weight sweep prohibited")
    write_csv(RESULT / "weight_sweep.csv", sweep)
    case_dice = np.asarray([[record["Dice"] for record in accumulators[weight]["cases"]] for weight in WEIGHTS_B14], dtype=np.float64)
    bootstrap = bootstrap_stability(case_dice); write_csv(RESULT / "bootstrap_weight_stability.csv", bootstrap)
    selected, reason = select_stable_weight(sweep, bootstrap); selected_weight = round(float(selected["B14_weight"]),2)
    write_json(RESULT / "selected_weight_reason.json", reason)
    selected_cases = accumulators[selected_weight]["cases"]; write_csv(RESULT / "per_case_development.csv", selected_cases)
    plot_curves(sweep, selected_weight)
    neighbors = [row for row in sweep if selected_weight-.0300001 <= row["B14_weight"] <= selected_weight+.0300001]
    development_summary = {"status":"completed","set_role":"development/model-selection; tuned result", "B16": b16_row,
        "B17_selected": selected, "selected_bootstrap": reason["selected_bootstrap"], "nearest_weights": neighbors,
        "B16_oracle_reference": {"perfect_case_selector_ET":.9013981469265527,"B9star_wins":86,"B14_wins":113,"ties":5},
        "development_ET_at_least_0.900": selected["ET"]>=.9,
        "meaningful_vs_B16_at_least_0.0005": selected["ET"]-B16_ET>=.0005,
        "test_open_authorized": selected["ET"]>=.9 or selected["ET"]-B16_ET>=.0005,
        "test_scans_accessed":0,"elapsed_seconds":time.perf_counter()-began}
    payload = {"experiment":"B17","frozen":True,"selected_B14_weight":selected_weight,"selected_B9star_weight":1-selected_weight,
        "threshold":THRESHOLD,"selection_rule":reason["selection_order"],"source_model_hashes":{"B9star":b16.B9_SHA,"B14":b16.B14_SHA},
        "source_model_paths":{"B9star":str(b16.B9_CKPT.resolve()),"B14":str(b16.resolve_b14_best_checkpoint(PROJECT))},
        "development_metrics":selected,"bootstrap":reason["selected_bootstrap"],"created_utc":datetime.now(timezone.utc).isoformat(),
        "git_sha":git("git","rev-parse","HEAD") or None,"test_scans_accessed_at_freeze":0}
    payload["config_sha256"] = canonical_config_hash(payload); payload["config_hash_scope"] = "canonical JSON excluding config_sha256 and config_hash_scope"
    frozen = RESULT / "frozen_b17_config.json"; write_json(frozen,payload); frozen.chmod(0o444)
    development_summary["frozen_config_file_sha256"] = sha256(frozen); development_summary["frozen_config_payload_sha256"] = payload["config_sha256"]
    write_json(RESULT / "development_summary.json", development_summary)
    if source_before != integrity(): raise RuntimeError("source artifact changed during development")
    emit(f"B17 FROZEN selected_B14_weight={selected_weight:.2f} selected_B9star_weight={1-selected_weight:.2f} development_ET={selected['ET']:.8f} frozen_sha={sha256(frozen)} test_access=0")
    if not development_summary["test_open_authorized"]:
        write_json(RESULT / "test_summary.json", {
            "status": "not_opened",
            "reason": "Frozen development ET was below 0.900 and improvement over B16 was below 0.0005.",
            "test_scans_accessed": 0,
            "metrics_computed": False,
        })
        (RESULT / "per_case_test.csv").write_text(
            "case_ID,ET_volume,ET_size_stratum,Dice,TP,FP,FN,precision,recall,SurfaceDice2mm,HD95\n"
        )
        write_json(RESULT / "integrity_after.json", integrity()); final_report(development_summary, None); console_summary(development_summary, None)
        emit("GLOBAL SCALAR FUSION APPEARS EXHAUSTED.")


def verify_freeze():
    path=RESULT/"frozen_b17_config.json"; frozen=json.loads(path.read_text()); expected=frozen["config_sha256"]
    payload={key:value for key,value in frozen.items() if key not in ("config_sha256","config_hash_scope")}
    if canonical_config_hash(payload)!=expected: raise RuntimeError("frozen config payload hash mismatch")
    development=json.loads((RESULT/"development_summary.json").read_text())
    if sha256(path)!=development["frozen_config_file_sha256"] or not development["test_open_authorized"]: raise RuntimeError("test opening not authorized by immutable freeze")
    return frozen,development


def load_sealed_test_after_freeze():
    if sha256(TEST_MANIFEST)!=TEST_MANIFEST_SHA: raise RuntimeError("sealed test manifest changed")
    with TEST_MANIFEST.open(newline="") as handle: rows=list(csv.DictReader(handle))
    if len(rows)!=255 or len({row["patient_group_id"] for row in rows})!=227: raise RuntimeError("sealed test count mismatch")
    data=[{"image":[str(PROJECT/row[column]) for column in b1.MODALITIES],"label":str(PROJECT/row["seg_path"]),"subject":row["scan_id"]} for row in rows]
    return data


def test_once(a):
    frozen,development=verify_freeze(); marker=RESULT/"sealed_test_opened.json"
    if marker.exists() or (RESULT/"test_summary.json").exists(): raise RuntimeError("sealed test evaluation already started/completed; rerun prohibited")
    emit("B17 FROZEN. OPENING SEALED TEST FOR ONE FINAL EVALUATION.")
    write_json(marker,{"opened_utc":datetime.now(timezone.utc).isoformat(),"frozen_config_file_sha256":sha256(RESULT/"frozen_b17_config.json"),"evaluation_number":1})
    test_data=load_sealed_test_after_freeze(); model9,model14=b16.models(); _,transform,_,_=get_transformations((224,224,144)); acc=new_accumulator(); tc_dice=[]; wt_dice=[]
    weight=float(frozen["selected_B14_weight"]); bounds=np.linspace(0,len(test_data),a.ministep).astype(int); began=time.perf_counter(); seen=0
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(test_data,transform,bounds[chunk],bounds[chunk+1],a.num_workers,False):
                image=batch["image"].cuda(); targets=batch["label"][0].cpu().bool(); truth=targets[0]; subject=batch["subject"][0]
                p9all=torch.sigmoid(inference(image,"cuda",model9))[0]; p14=torch.sigmoid(inference(image,"cuda",model14))[0,0]
                pred=(weighted_probability_fusion(p9all[0],p14,weight)>=THRESHOLD).cpu(); group=volume_group(int(truth.sum())); add_case(acc,pred,truth,subject,group)
                tc=(p9all[1]>=THRESHOLD).cpu(); wt=(p9all[2]>=THRESHOLD).cpu()
                tc_dice.append(float("nan") if not targets[1].any() else b1.binary_dice(tc,targets[1])); wt_dice.append(float("nan") if not targets[2].any() else b1.binary_dice(wt,targets[2]))
                seen+=1
                if seen%20==0 or seen==255: emit(f"sealed_test_evaluation cases={seen}/255 elapsed_seconds={time.perf_counter()-began:.1f}")
    tc=float(np.nanmean(tc_dice)); wt=float(np.nanmean(wt_dice)); metrics=finish_accumulator(acc,tc,wt)
    summary={"status":"completed","set_role":"sealed test; primary unbiased B17 assessment","evaluation_number":1,
        "frozen_B14_weight":weight,"frozen_B9star_weight":1-weight,"threshold":THRESHOLD,**metrics,
        "ET_at_least_0.900":metrics["ET"]>=.9,"test_scans_accessed":255,"elapsed_seconds":time.perf_counter()-began}
    write_csv(RESULT/"per_case_test.csv",acc["cases"]); write_json(RESULT/"test_summary.json",summary)
    write_json(RESULT/"integrity_after.json",integrity()); final_report(development,summary); console_summary(development,summary)


def final_report(development,test):
    selected=development["B17_selected"]; bootstrap=development["selected_bootstrap"]; neighbors=development["nearest_weights"]
    rows="\n".join(f"| {row['B14_weight']:.2f} | {row['B9star_weight']:.2f} | {row['ET']:.8f} | {row['precision']:.8f} | {row['recall']:.8f} | {row['small_ET']:.8f} |" for row in neighbors)
    if test:
        test_section=f"""# SEALED TEST RESULT

This is the primary unbiased B17 generalization result after model selection.

| ET | TC | WT | Mean | Precision | Recall | Small ET | Surface Dice 2mm | HD95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| {test['ET']:.8f} | {test['TC']:.8f} | {test['WT']:.8f} | {test['Mean']:.8f} | {test['precision']:.8f} | {test['recall']:.8f} | {test['small_ET']:.8f} | {test['SurfaceDice2mm']:.8f} | {test['HD95']:.6f} |
"""
    else: test_section="# SEALED TEST RESULT\n\nTest remained sealed because the frozen development improvement did not meet the predeclared opening rule."
    text=f"""# B17 — Validation-Selected Probability Fusion

# DEVELOPMENT / TUNED RESULT

The 204 cases are development/model-selection data, not an independent generalization estimate.

B16 used B9*/B14 weights 0.50/0.50 and reached ET {B16_ET:.8f}. B17 selected B9*/B14 weights {selected['B9star_weight']:.2f}/{selected['B14_weight']:.2f}, reaching ET {selected['ET']:.8f}, precision {selected['precision']:.8f}, recall {selected['recall']:.8f}, small ET {selected['small_ET']:.8f}, and mean {selected['Mean']:.8f}. Bootstrap 95% CI: [{bootstrap['bootstrap_CI_2.5']:.8f}, {bootstrap['bootstrap_CI_97.5']:.8f}].

| B14 weight | B9* weight | ET | Precision | Recall | Small ET |
|---:|---:|---:|---:|---:|---:|
{rows}

{test_section}
"""; (RESULT/"final_report.md").write_text(text)


def console_summary(development,test):
    selected=development["B17_selected"]; bootstrap=development["selected_bootstrap"]
    lines=f"""B17 COMPLETE

METHOD:
validation-selected scalar probability fusion

SOURCE:
BraTS-style OOF / held-out ensemble weighting

B16:
B9star_weight=0.50
B14_weight=0.50
Development_ET={B16_ET:.8f}

B17:
B9star_weight={selected['B9star_weight']:.2f}
B14_weight={selected['B14_weight']:.2f}
Development_ET={selected['ET']:.8f}
Development_precision={selected['precision']:.8f}
Development_recall={selected['recall']:.8f}
Development_small_ET={selected['small_ET']:.8f}

Bootstrap 95% CI:
[{bootstrap['bootstrap_CI_2.5']:.8f}, {bootstrap['bootstrap_CI_97.5']:.8f}]

Development_ET >= 0.900 = {'YES' if selected['ET']>=.9 else 'NO'}

FROZEN_CONFIG_SHA = {development['frozen_config_file_sha256']}

TEST OPENED = {'YES' if test else 'NO'}"""
    if test:
        lines+=f"""

Test_ET={test['ET']:.8f}
Test_TC={test['TC']:.8f}
Test_WT={test['WT']:.8f}
Test_Mean={test['Mean']:.8f}
Test_precision={test['precision']:.8f}
Test_recall={test['recall']:.8f}
Test_small_ET={test['small_ET']:.8f}
Test_surface2mm={test['SurfaceDice2mm']:.8f}
Test_hd95={test['HD95']:.6f}

Test_ET >= 0.900 = {'YES' if test['ET']>=.9 else 'NO'}

Source hashes unchanged = YES"""
    else: lines+="\n\nTest scans accessed = 0"
    lines+=f"\n\nCURRENT DEVELOPMENT CHAMPION = {'B17' if selected['ET']>B16_ET else 'B16'}"; emit(lines)
    if test and test["ET"]>=.9: emit("B17 ACHIEVED ET >= 0.900 ON THE SEALED TEST SET.")
    elif test and selected["ET"]>=.9: emit("B17 reached 0.900 on the tuned development set but did not reproduce 0.900 on the sealed test set.")


def main():
    a=args()
    if a.stage!="preflight" and not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if a.stage=="preflight": preflight()
    elif a.stage=="develop": develop(a)
    else: test_once(a)
if __name__=="__main__": main()
