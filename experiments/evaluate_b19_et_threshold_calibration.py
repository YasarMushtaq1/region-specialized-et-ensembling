"""B19 development-calibrated ET threshold on the frozen B16 ensemble."""
from __future__ import annotations

import argparse, csv, ctypes, gc, hashlib, json, os, platform, socket, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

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
from src.proposed.b19_threshold_calibration import *

RESULT = PROJECT / "results/proposed_method/b19_et_threshold_calibration/run_001"
CASE_CACHE = RESULT / "development_case_metrics"
TEST_MANIFEST = PROJECT / "data/splits/test.csv"
TEST_MANIFEST_SHA = "f8b335905fe85867481f2c35cbf54bc11326b4581f5ecd735e8c5e6690ff3bbe"
B16_SUMMARY = PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/summary.json"
B16_CONFIG = PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/config.json"
B16_SUMMARY_SHA = "4361a62f382ab8d31ab3374b0324ae3c1df22d449fe1d1d33156198cd17b17ea"
B16_CONFIG_SHA = "1e171a79dafec2b79d484646916c0af6295ffc75e85b2dcc30d9d117d6c467fa"
B16_EXPECTED = {"ET": B16_ET, "precision": .916373961715808, "recall": .922830682603654,
                "small_ET": .8487108385113233, "Mean": .914211288422566,
                "SurfaceDice2mm": .939375647727181, "HD95": 2.9760622253370044,
                "hardest_quartile_ET": .6877242124413115}
SIZE = {"small": 10878.333333333332, "medium": 24953.666666666664}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "develop", "test"))
    parser.add_argument("--num-workers", type=int, default=0); parser.add_argument("--ministep", type=int, default=24)
    return parser.parse_args()
def write_json(path, value): path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, allow_nan=True) + "\n")
def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
def emit(message):
    print(message, flush=True); RESULT.mkdir(parents=True, exist_ok=True)
    with (RESULT / "console.log").open("a") as handle: handle.write(message + "\n")
def git(*command):
    result = subprocess.run(command, cwd=PROJECT, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None
def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()
def release_memory():
    gc.collect(); torch.cuda.empty_cache()
    try: ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError): pass


def integrity():
    model9, model14 = b16.source_integrity()
    values = {"B9star_checkpoint": model9, "B14_checkpoint": model14,
              "B16_summary": {"path": str(B16_SUMMARY), "sha256": sha256(B16_SUMMARY)},
              "B16_config": {"path": str(B16_CONFIG), "sha256": sha256(B16_CONFIG)}}
    if values["B16_summary"]["sha256"] != B16_SUMMARY_SHA or values["B16_config"]["sha256"] != B16_CONFIG_SHA:
        raise RuntimeError("B16 artifacts changed")
    return values


def preflight():
    RESULT.mkdir(parents=True, exist_ok=True); before = integrity(); write_json(RESULT / "integrity_before.json", before)
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["scan_counts"] != {"train": 792, "val": 204, "test": 255} or any(metadata["patient_overlap"].values()):
        raise RuntimeError("split integrity failure")
    if sha256(TEST_MANIFEST) != TEST_MANIFEST_SHA: raise RuntimeError("sealed test manifest changed")
    config = {"experiment": "B19 — Development-Calibrated ET Decision Threshold on Frozen B16",
              "development_set_status": "development/model-selection; not unbiased final evaluation",
              "development_count": 204, "sealed_test_count": 255, "test_scans_accessed": 0,
              "training": False, "gradients": False,
              "B16_equation": "P16 = 0.5*P9 + 0.5*P14", "TC_WT_source": "voxel-identical B9*",
              "thresholds": list(THRESHOLDS), "threshold_start": .450, "threshold_end": .600,
              "threshold_step": .001, "candidate_count": 151,
              "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
              "plateau_tolerance": PLATEAU_TOLERANCE,
              "selection_rule": ["ET >= ET_max - 0.0002", "highest bootstrap lower CI", "highest small ET",
                                 "highest Surface Dice @2mm", "closest to 0.500", "lower threshold"],
              "qualification_rule": "development ET >= 0.900000 AND delta vs B16 >= 0.0005",
              "no_weight_search": True, "no_TTA_change": True, "no_morphology": True,
              "no_component_filter": True, "no_B18_gate": True, "no_neural_training": True}
    write_json(RESULT / "config.json", config)
    (RESULT / "source_mapping.md").write_text((PROJECT / "docs/b19_threshold_calibration_source_mapping.md").read_text())
    write_json(RESULT / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
        "platform": platform.platform(), "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "literature": ["https://pmc.ncbi.nlm.nih.gov/articles/PMC12720496/", "https://pmc.ncbi.nlm.nih.gov/articles/PMC12704145/"],
        "source_integrity": before, "test_manifest_sha256": TEST_MANIFEST_SHA,
        "local_git_commit": git("git", "rev-parse", "HEAD"), "local_git_status": git("git", "status", "--short"),
        "test_scans_accessed": 0})
    emit("preflight=PASS development=204 sealed_test=255 thresholds=151 range=0.450:0.001:0.600 B16=0.5/0.5 test_access=0")


def category(volume):
    if volume == 0: return "empty"
    if volume <= SIZE["small"]: return "small"
    if volume <= SIZE["medium"]: return "medium"
    return "large"
def case_values(pred, truth):
    pred, truth = pred.bool().cpu(), truth.bool().cpu(); tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    return {"Dice": float("nan") if not truth.any() else b1.binary_dice(pred, truth), "TP": tp, "FP": fp, "FN": fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan")}
def cropped_surface(pred, truth):
    union = pred | truth
    if not union.any(): return 0.0, 1.0
    points = union.nonzero(as_tuple=False); lo = torch.clamp(points.min(0).values - 2, min=0); hi = torch.minimum(points.max(0).values + 3, torch.tensor(union.shape))
    slices = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    return b9.b9_surface_metrics(pred[slices], truth[slices])
def hardest_cases():
    with (PROJECT / "results/proposed_method/b16_b9star_b14_ensemble/run_001/per_case_metrics.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if all(np.isfinite(float(row[key])) for key in ("B9star_Dice", "B14_Dice", "B16_Dice"))]
    return set(row["case_ID"] for row in sorted(rows, key=lambda row: float(row["B9star_Dice"]))[:51])


def evaluate_development_case(case, p16, truth, group, hardest):
    values = {key: np.empty(len(THRESHOLDS), dtype=np.float64) for key in ("Dice", "TP", "FP", "FN", "precision", "recall", "SurfaceDice2mm", "HD95")}
    for index, threshold in enumerate(THRESHOLDS):
        pred = (p16 >= threshold).cpu(); stats = case_values(pred, truth); hd, surface = cropped_surface(pred, truth)
        for key in ("Dice", "TP", "FP", "FN", "precision", "recall"): values[key][index] = stats[key]
        values["HD95"][index] = hd; values["SurfaceDice2mm"][index] = surface
    CASE_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASE_CACHE / f"{case}.npz", case_ID=case, ET_volume=int(truth.sum()), ET_size_stratum=group,
                        hardest_B9star_quartile=int(case in hardest), **values)


def load_development_cases():
    records = []
    for path in sorted(CASE_CACHE.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            records.append({key: data[key].item() if data[key].ndim == 0 else data[key].copy() for key in data.files})
    return records
def aggregate_cases(records):
    rows = []
    for index, threshold in enumerate(THRESHOLDS):
        finite = lambda key, subset=records: [float(row[key][index]) for row in subset if np.isfinite(float(row[key][index]))]
        tp = int(sum(row["TP"][index] for row in records)); fp = int(sum(row["FP"][index] for row in records)); fn = int(sum(row["FN"][index] for row in records))
        dice = finite("Dice"); groups = {group: [row for row in records if row["ET_size_stratum"] == group] for group in ("small", "medium", "large")}
        hardest = [row for row in records if row["hardest_B9star_quartile"]]
        et = float(np.mean(dice))
        rows.append({"threshold": threshold, "ET": et, "precision": tp/(tp+fp), "recall": tp/(tp+fn), "TP": tp, "FP": fp, "FN": fn,
                     "small_ET": float(np.mean(finite("Dice", groups["small"]))), "medium_ET": float(np.mean(finite("Dice", groups["medium"]))),
                     "large_ET": float(np.mean(finite("Dice", groups["large"]))), "SurfaceDice2mm": float(np.mean(finite("SurfaceDice2mm"))),
                     "HD95": float(np.mean(finite("HD95"))), "HD95_nonfinite_cases": len(records)-len(finite("HD95")),
                     "hardest_quartile_ET": float(np.mean([np.nan_to_num(float(row["Dice"][index]), nan=0.0) for row in hardest])),
                     "TC": b16.B9M["TC"], "WT": b16.B9M["WT"], "Mean": (et+b16.B9M["TC"]+b16.B9M["WT"])/3, "scans": len(records)})
    return rows


def plot_curve(rows, selected):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8)); thresholds = [row["threshold"] for row in rows]
    for axis, key, title in zip(axes.flat, ("ET", "precision", "recall", "small_ET"), ("ET Dice", "Precision", "Recall", "Small ET Dice")):
        axis.plot(thresholds, [row[key] for row in rows]); axis.axvline(.5, color="gray", linestyle="--", label="B16")
        axis.axvline(selected, color="red", linestyle=":", label="B19 selected"); axis.set(xlabel="ET threshold", ylabel=title); axis.grid(True, alpha=.3); axis.legend()
    fig.tight_layout(); fig.savefig(RESULT / "threshold_curve.png", dpi=160); plt.close(fig)


def reproduction(anchor):
    checks = {key: abs(anchor[key]-expected) <= (1e-6 if key != "HD95" else 1e-5) for key, expected in B16_EXPECTED.items()}
    output = {"status": "PASS" if all(checks.values()) else "FAIL", "threshold": .5, **anchor,
              "expected": B16_EXPECTED, "checks": checks, "test_scans_accessed": 0}
    write_json(RESULT / "b16_reproduction.json", output)
    if output["status"] != "PASS": raise RuntimeError(f"B16 reproduction failed; threshold selection prohibited: {checks}")
    return output


def develop(a):
    frozen_path = RESULT / "frozen_b19_config.json"
    if frozen_path.exists(): raise RuntimeError("B19 threshold already frozen; development rerun prohibited")
    if json.loads((RESULT / "config.json").read_text())["test_scans_accessed"] != 0: raise RuntimeError("test access before freeze")
    before = integrity(); models = b16.models(); _, transform, _, _ = get_transformations((224,224,144)); data, _ = b1.load_split("val")
    hardest = hardest_cases(); completed = {path.stem for path in CASE_CACHE.glob("*.npz")}; bounds = np.linspace(0,len(data),a.ministep).astype(int); began=time.perf_counter(); seen=0
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(data, transform, bounds[chunk], bounds[chunk+1], a.num_workers, False):
                case = batch["subject"][0]
                if case not in completed:
                    image=batch["image"].cuda(); truth=batch["label"][0,0].cpu().bool(); p9=torch.sigmoid(inference(image,"cuda",models[0]))[0,0]; p14=torch.sigmoid(inference(image,"cuda",models[1]))[0,0]
                    probability=b16_probability(p9,p14); evaluate_development_case(case,probability,truth,category(int(truth.sum())),hardest)
                    del image,truth,p9,p14,probability
                seen += 1
                if seen%5==0 or seen==204: emit(f"development_threshold_sweep cases={seen}/204 cached={len(completed)} elapsed_seconds={time.perf_counter()-began:.1f}")
                del batch; release_memory()
    records=load_development_cases()
    if len(records)!=204: raise RuntimeError(f"expected 204 development case records, found {len(records)}")
    sweep=aggregate_cases(records); anchor=sweep[THRESHOLDS.index(.5)]; repro=reproduction(anchor); write_csv(RESULT/"threshold_sweep.csv",sweep)
    matrix=np.asarray([[float(record["Dice"][index]) for record in records] for index in range(len(THRESHOLDS))])
    bootstrap=bootstrap_stability(matrix); write_csv(RESULT/"bootstrap_threshold_stability.csv",bootstrap)
    selected,reason=select_stable_threshold(sweep,bootstrap); threshold=round(float(selected["threshold"]),3); write_json(RESULT/"selected_threshold_reason.json",reason)
    selected_index=THRESHOLDS.index(threshold); case_rows=[]
    for record in records:
        case_rows.append({"case_ID":record["case_ID"],"ET_volume":int(record["ET_volume"]),"ET_size_stratum":record["ET_size_stratum"],
                          "hardest_B9star_quartile":int(record["hardest_B9star_quartile"]),**{key:float(record[key][selected_index]) for key in ("Dice","TP","FP","FN","precision","recall","SurfaceDice2mm","HD95")}})
    write_csv(RESULT/"per_case_development.csv",case_rows); plot_curve(sweep,threshold)
    closest=min(sweep,key=lambda row:(abs(row["precision"]-row["recall"]),abs(row["threshold"]-.5),row["threshold"]))
    local=[row for row in sweep if threshold-.0050001<=row["threshold"]<=threshold+.0050001]
    delta={key:selected[key]-anchor[key] for key in ("ET","precision","recall","small_ET","medium_ET","large_ET","SurfaceDice2mm","HD95","Mean","FP","FN")}
    qualifies=selected["ET"]>=.9 and delta["ET"]>=.0005
    summary={"status":"completed","set_role":"development/model-selection; tuned result","B16":anchor,"B19_selected":selected,
             "delta_B19_minus_B16":delta,"selected_bootstrap":reason["selected_bootstrap"],"local_stability":local,
             "precision_recall_closest":closest,"optimum_direction":"below 0.5" if threshold<.5 else "above 0.5" if threshold>.5 else "equal to 0.5",
             "development_ET_at_least_0.900":selected["ET"]>=.9,"improvement_at_least_0.0005":delta["ET"]>=.0005,
             "test_open_authorized":qualifies,"test_scans_accessed":0,"elapsed_seconds":time.perf_counter()-began}
    code_hashes={"module":file_hash(PROJECT/"src/proposed/b19_threshold_calibration.py"),"runner":file_hash(Path(__file__))}
    artifact_hashes={name:file_hash(RESULT/name) for name in ("config.json","provenance.json","source_mapping.md","b16_reproduction.json","threshold_sweep.csv","bootstrap_threshold_stability.csv","selected_threshold_reason.json","per_case_development.csv","threshold_curve.png")}
    payload={"experiment":"B19","frozen":True,"B9star_SHA":b16.B9_SHA,"B14_SHA":b16.B14_SHA,"B16_equation":"P16 = 0.5*P9 + 0.5*P14",
             "threshold":threshold,"selection_rule":reason["selection_order"],"threshold_search":{"start":.450,"end":.600,"step":.001,"count":151},
             "development_metrics":selected,"bootstrap_summary":reason["selected_bootstrap"],"code_hashes":code_hashes,"artifact_hashes":artifact_hashes,
             "local_git_commit":git("git","rev-parse","HEAD"),"local_git_state":"unborn HEAD" if git("git","rev-parse","HEAD") is None else "commit available",
             "local_git_status":git("git","status","--short"),"created_utc":datetime.now(timezone.utc).isoformat(),"test_scans_accessed_at_freeze":0}
    payload["canonical_payload_sha256"]=canonical_hash(payload); write_json(frozen_path,payload); os.chmod(frozen_path,0o444)
    summary["frozen_config_sha256"]=file_hash(frozen_path); write_json(RESULT/"development_summary.json",summary)
    if before!=integrity(): raise RuntimeError("source hashes changed")
    write_json(RESULT/"integrity_after.json",integrity()); report(summary,None); console(summary,None)
    emit(f"B19 FROZEN selected_threshold={threshold:.3f} development_ET={selected['ET']:.8f} frozen_sha={summary['frozen_config_sha256']} test_access=0")
    if not qualifies: emit("B19 THRESHOLD CALIBRATION DID NOT QUALIFY FOR SEALED TEST EVALUATION.")


def verify_freeze():
    path=RESULT/"frozen_b19_config.json"; frozen=json.loads(path.read_text()); expected=frozen["canonical_payload_sha256"]
    payload={key:value for key,value in frozen.items() if key!="canonical_payload_sha256"}
    if canonical_hash(payload)!=expected: raise RuntimeError("frozen threshold config hash mismatch")
    development=json.loads((RESULT/"development_summary.json").read_text())
    if file_hash(path)!=development["frozen_config_sha256"] or not development["test_open_authorized"]: raise RuntimeError("B19 did not qualify; sealed test remains closed")
    return frozen,development
def load_sealed_test_after_freeze():
    if sha256(TEST_MANIFEST)!=TEST_MANIFEST_SHA: raise RuntimeError("sealed test manifest changed")
    with TEST_MANIFEST.open(newline="") as handle: rows=list(csv.DictReader(handle))
    if len(rows)!=255: raise RuntimeError("sealed test count mismatch")
    return [{"image":[str(PROJECT/row[column]) for column in b1.MODALITIES],"label":str(PROJECT/row["seg_path"]),"subject":row["scan_id"]} for row in rows]
def empty_acc(): return {name:[] for name in ("Dice","TP","FP","FN","precision","recall","SurfaceDice2mm","HD95","group","case_ID","ET_volume")}
def add(acc,pred,truth,case):
    values=case_values(pred,truth); hd,surface=cropped_surface(pred,truth)
    for key in ("Dice","TP","FP","FN","precision","recall"): acc[key].append(values[key])
    acc["SurfaceDice2mm"].append(surface);acc["HD95"].append(hd);acc["group"].append(category(int(truth.sum())));acc["case_ID"].append(case);acc["ET_volume"].append(int(truth.sum()))
def finish(acc,tc,wt):
    finite=lambda key,indices=range(len(acc["Dice"])):[float(acc[key][i]) for i in indices if np.isfinite(float(acc[key][i]))]
    tp,fp,fn=(sum(acc[key]) for key in ("TP","FP","FN"));et=float(np.mean(finite("Dice")));groups={g:[i for i,v in enumerate(acc["group"]) if v==g] for g in ("small","medium","large")}
    return {"ET":et,"TC":tc,"WT":wt,"Mean":(et+tc+wt)/3,"precision":tp/(tp+fp),"recall":tp/(tp+fn),"TP":int(tp),"FP":int(fp),"FN":int(fn),
            "small_ET":float(np.mean(finite("Dice",groups["small"]))),"medium_ET":float(np.mean(finite("Dice",groups["medium"]))),"large_ET":float(np.mean(finite("Dice",groups["large"]))),
            "SurfaceDice2mm":float(np.mean(finite("SurfaceDice2mm"))),"HD95":float(np.mean(finite("HD95"))),"scans":len(acc["Dice"])}


def test_once(a):
    frozen,development=verify_freeze(); marker=RESULT/"sealed_test_opened.json"
    if marker.exists() or (RESULT/"test_summary.json").exists(): raise RuntimeError("sealed test evaluated at most once; rerun prohibited")
    emit("B19 FROZEN. OPENING SEALED TEST FOR ONE FINAL EVALUATION."); write_json(marker,{"opened_utc":datetime.now(timezone.utc).isoformat(),"evaluation_number":1,"frozen_config_sha256":file_hash(RESULT/"frozen_b19_config.json")})
    data=load_sealed_test_after_freeze(); models=b16.models();_,transform,_,_=get_transformations((224,224,144));acc16,acc19=empty_acc(),empty_acc();tc_dice=[];wt_dice=[];threshold=float(frozen["threshold"]);began=time.perf_counter();seen=0
    bounds=np.linspace(0,len(data),a.ministep).astype(int)
    with torch.inference_mode():
        for chunk in range(len(bounds)-1):
            for batch in b1.make_loader(data,transform,bounds[chunk],bounds[chunk+1],a.num_workers,False):
                case=batch["subject"][0];image=batch["image"].cuda();targets=batch["label"][0].cpu().bool();p9all=torch.sigmoid(inference(image,"cuda",models[0]))[0];p14=torch.sigmoid(inference(image,"cuda",models[1]))[0,0];p16=b16_probability(p9all[0],p14)
                add(acc16,p16>=.5,targets[0],case);add(acc19,p16>=threshold,targets[0],case);tc_dice.append(b1.binary_dice((p9all[1]>=.5).cpu(),targets[1]));wt_dice.append(b1.binary_dice((p9all[2]>=.5).cpu(),targets[2]));seen+=1
                if seen%10==0 or seen==255:emit(f"sealed_test cases={seen}/255 elapsed_seconds={time.perf_counter()-began:.1f}")
                del batch,image,targets,p9all,p14,p16;release_memory()
    tc=float(np.nanmean(tc_dice));wt=float(np.nanmean(wt_dice));m16=finish(acc16,tc,wt);m19=finish(acc19,tc,wt)
    rows=[]
    for i,case in enumerate(acc16["case_ID"]):
        row={"case_ID":case,"ET_volume":acc16["ET_volume"][i],"ET_size_stratum":acc16["group"][i]}
        for prefix,acc in (("B16",acc16),("B19",acc19)):
            for key in ("Dice","TP","FP","FN","precision","recall","SurfaceDice2mm","HD95"):row[f"{prefix}_{key}"]=acc[key][i]
        rows.append(row)
    write_csv(RESULT/"per_case_test.csv",rows);summary={"status":"completed_once","evaluation_number":1,"test_scans_accessed":255,"frozen_threshold":threshold,"B16":m16,"B19":m19,"delta_B19_minus_B16":{key:m19[key]-m16[key] for key in m16 if isinstance(m16[key],(int,float))},"no_test_retuning":True}
    write_json(RESULT/"test_summary.json",summary);write_json(RESULT/"integrity_after.json",integrity());report(development,summary);console(development,summary)


def report(development,test):
    a=development["B16"];m=development["B19_selected"];d=development["delta_B19_minus_B16"];boot=development["selected_bootstrap"]
    local="\n".join(f"| {r['threshold']:.3f} | {r['ET']:.8f} | {r['precision']:.8f} | {r['recall']:.8f} | {r['small_ET']:.8f} | {r['FP']} | {r['FN']} |" for r in development["local_stability"])
    test_text="Test remained sealed because both qualification conditions were not met."
    if test:
        x,y=test["B16"],test["B19"];test_text=f"| System | ET | TC | WT | Mean | Precision | Recall | FP | FN | Small | Medium | Large | Surface2mm | HD95 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| B16 | {x['ET']:.8f} | {x['TC']:.8f} | {x['WT']:.8f} | {x['Mean']:.8f} | {x['precision']:.8f} | {x['recall']:.8f} | {x['FP']} | {x['FN']} | {x['small_ET']:.8f} | {x['medium_ET']:.8f} | {x['large_ET']:.8f} | {x['SurfaceDice2mm']:.8f} | {x['HD95']:.6f} |\n| B19 | {y['ET']:.8f} | {y['TC']:.8f} | {y['WT']:.8f} | {y['Mean']:.8f} | {y['precision']:.8f} | {y['recall']:.8f} | {y['FP']} | {y['FN']} | {y['small_ET']:.8f} | {y['medium_ET']:.8f} | {y['large_ET']:.8f} | {y['SurfaceDice2mm']:.8f} | {y['HD95']:.6f} |"
    (RESULT/"final_report.md").write_text(f"""# B19 — Development-Calibrated ET Threshold

The 204-case result is explicitly development/model-selection performance, not an unbiased final estimate. B19 adapts the literature's development-selected tumor-threshold principle; it is not an exact reproduction of either cited post-processing method.

| System | Threshold | ET | Precision | Recall | Small ET | Surface2mm | HD95 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B16 | 0.500 | {a['ET']:.8f} | {a['precision']:.8f} | {a['recall']:.8f} | {a['small_ET']:.8f} | {a['SurfaceDice2mm']:.8f} | {a['HD95']:.6f} | {a['Mean']:.8f} |
| B19 | {m['threshold']:.3f} | {m['ET']:.8f} | {m['precision']:.8f} | {m['recall']:.8f} | {m['small_ET']:.8f} | {m['SurfaceDice2mm']:.8f} | {m['HD95']:.6f} | {m['Mean']:.8f} |

ET delta: {d['ET']:+.8f}. Paired bootstrap delta 95% CI: [{boot['delta_CI_2.5']:.8f}, {boot['delta_CI_97.5']:.8f}]. P(B19 > B16): {boot['probability_beats_B16']:.6f}; P(B19 ET >= 0.900): {boot['probability_ET_at_least_0.900']:.6f}.

The optimum was {development['optimum_direction']}. Precision and recall were closest at threshold {development['precision_recall_closest']['threshold']:.3f}; this was diagnostic only.

## Local stability

| threshold | ET | precision | recall | small ET | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
{local}

## Sealed test

{test_text}
""")


def console(development,test):
    a=development["B16"];m=development["B19_selected"];d=development["delta_B19_minus_B16"];boot=development["selected_bootstrap"]
    text=f"""B19 COMPLETE

METHOD:
frozen-B16 ET threshold calibration

SOURCE:
BraTS cross-validated tumor-specific threshold-selection principle

ANCHOR:
B16 probability ensemble = 0.5*B9star + 0.5*B14
B16 threshold=0.500
B16 ET={a['ET']:.8f}
B16 precision={a['precision']:.8f}
B16 recall={a['recall']:.8f}
B16 small_ET={a['small_ET']:.8f}

B19 threshold={m['threshold']:.3f}
B19 ET={m['ET']:.8f}
B19 precision={m['precision']:.8f}
B19 recall={m['recall']:.8f}
B19 small_ET={m['small_ET']:.8f}

DELTA:
ET={d['ET']:+.8f}
precision={d['precision']:+.8f}
recall={d['recall']:+.8f}
small_ET={d['small_ET']:+.8f}
FP={d['FP']:+.0f}
FN={d['FN']:+.0f}

Bootstrap ET-delta 95% CI=[{boot['delta_CI_2.5']:.8f}, {boot['delta_CI_97.5']:.8f}]
P(B19 > B16)={boot['probability_beats_B16']:.6f}
P(B19 ET >=0.900)={boot['probability_ET_at_least_0.900']:.6f}

ET >=0.900 development = {'YES' if m['ET']>=.9 else 'NO'}
Improvement >=0.0005 = {'YES' if d['ET']>=.0005 else 'NO'}
Frozen config SHA={development['frozen_config_sha256']}
TEST OPENED={'YES' if test else 'NO'}
Test scans accessed={255 if test else 0}
Source hashes unchanged=YES
CURRENT MEANINGFUL CHAMPION={'B19' if d['ET']>=.0005 else 'B16'}"""
    if test:text+=f"\nB16_TEST_ET={test['B16']['ET']:.8f}\nB19_TEST_ET={test['B19']['ET']:.8f}\nB19_TEST_DELTA={test['B19']['ET']-test['B16']['ET']:+.8f}\nB19_TEST_ET >=0.900={'YES' if test['B19']['ET']>=.9 else 'NO'}"
    emit(text)


def main():
    a=arguments()
    if a.stage!="preflight" and not torch.cuda.is_available():raise RuntimeError("CUDA required")
    {"preflight":lambda:preflight(),"develop":lambda:develop(a),"test":lambda:test_once(a)}[a.stage]()
if __name__=="__main__":main()
