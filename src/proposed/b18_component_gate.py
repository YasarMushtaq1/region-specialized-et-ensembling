"""B18 frozen component proposal, feature, model, and gate primitives."""
from __future__ import annotations

from math import pi
from typing import Iterable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import ndimage as ndi

SEED = 20260728
PROPOSAL_THRESHOLD = 0.25
ANCHOR_THRESHOLD = 0.50
CONNECTIVITY = 26
ACCEPT_THRESHOLD = 0.75
REJECT_THRESHOLD = 0.50
GEOMETRY_PRECISION_FLOOR = 0.50
BOOTSTRAP_SEED = 314159
BOOTSTRAP_RESAMPLES = 5000

MODEL_PARAMS = {
    "objective": "binary", "n_estimators": 160, "learning_rate": 0.03,
    "num_leaves": 15, "max_depth": 4, "min_child_samples": 20,
    "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0,
    "random_state": SEED, "n_jobs": 1, "verbosity": -1,
    "deterministic": True, "force_col_wise": True,
}

IDENTITY_COLUMNS = (
    "case_id", "patient_group_id", "fold", "component_id", "y_exist",
    "y_safe", "overlap_voxels", "component_precision", "gate_state",
    "p_exist", "p_safe",
)

FEATURE_NAMES = (
    "region_index", "bbox_z0", "bbox_z1", "bbox_y0", "bbox_y1",
    "bbox_x0", "bbox_x1", "volume_voxels", "bbox_z_extent",
    "bbox_y_extent", "bbox_x_extent", "bbox_volume", "bbox_fill_fraction",
    "surface_voxels", "compactness", "aspect_ratio", "centroid_z",
    "centroid_y", "centroid_x",
    "B9_mean", "B9_peak", "B9_p90", "B9_p95", "B9_std",
    "B9_voxels_t025", "B9_voxels_t050", "B9_fraction_t025", "B9_fraction_t050",
    "B14_mean", "B14_peak", "B14_p90", "B14_p95", "B14_std",
    "B14_voxels_t025", "B14_voxels_t050", "B14_fraction_t025", "B14_fraction_t050",
    "P16_mean", "P16_peak", "P16_p90", "P16_p95", "P16_std",
    "support1_t025_fraction", "support2_t025_fraction",
    "support1_t050_fraction", "support2_t050_fraction",
    "B9_only_t025_fraction", "B14_only_t025_fraction", "both_high_fraction",
    "B16_entropy_mean", "model_disagreement", "model_range_mean",
    "within_B9_TC_fraction", "within_B9_WT_fraction", "within_B9_ET_fraction",
    "within_B14_ET_fraction", "volume_rank", "P16_peak_rank",
    "minimum_distance_to_B16_ET", "B16_ET_distance_missing", "touches_B16_ET",
)


def grouped_folds(scan_groups: Iterable[tuple[str, str]], seed: int = SEED) -> dict[str, int]:
    """Deterministic scan-balanced five-fold assignment with intact patient groups."""
    pairs = [(str(scan), str(group)) for scan, group in scan_groups]
    group_to_scans: dict[str, list[str]] = {}
    for scan, group in pairs:
        group_to_scans.setdefault(group, []).append(scan)
    rng = np.random.default_rng(seed)
    shuffled = list(np.asarray(sorted(group_to_scans), dtype=object)[rng.permutation(len(group_to_scans))])
    shuffled.sort(key=lambda group: -len(group_to_scans[str(group)]))
    loads = [0] * 5; group_fold: dict[str, int] = {}
    for group in shuffled:
        group = str(group); minimum = min(loads)
        fold = next(index for index, value in enumerate(loads) if value == minimum)
        group_fold[group] = fold; loads[fold] += len(group_to_scans[group])
    return {scan: group_fold[group] for scan, group in pairs}


def proposal_labels(p9: np.ndarray, p14: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, int]:
    union = (np.asarray(p9) >= PROPOSAL_THRESHOLD) | (np.asarray(p14) >= PROPOSAL_THRESHOLD)
    residual = union & ~np.asarray(anchor, dtype=bool)
    labels, count = ndi.label(residual, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if np.any(labels[anchor] != 0):
        raise RuntimeError("candidate residual overlaps B16")
    return labels.astype(np.int32, copy=False), int(count)


def probability_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {f"{prefix}_mean": float(values.mean()), f"{prefix}_peak": float(values.max()),
            f"{prefix}_p90": float(np.quantile(values, .90)), f"{prefix}_p95": float(np.quantile(values, .95)),
            f"{prefix}_std": float(values.std())}


def _geometry(mask: np.ndarray, bbox: tuple[slice, slice, slice]) -> dict[str, float | int]:
    volume = int(mask.sum()); extents = np.asarray([part.stop-part.start for part in bbox], dtype=np.float64)
    bbox_volume = int(np.prod(extents)); eroded = ndi.binary_erosion(mask, np.ones((3,3,3), bool), border_value=0)
    surface = int((mask & ~eroded).sum()); starts = np.asarray([part.start for part in bbox], dtype=np.float64)
    centroid = np.asarray(ndi.center_of_mass(mask), dtype=np.float64) + starts
    return {"volume_voxels": volume, "bbox_z_extent": int(extents[0]), "bbox_y_extent": int(extents[1]),
            "bbox_x_extent": int(extents[2]), "bbox_volume": bbox_volume,
            "bbox_fill_fraction": volume / bbox_volume, "surface_voxels": surface,
            "compactness": float((36*pi*volume*volume)**(1/3)/max(surface,1)),
            "aspect_ratio": float(extents.max()/max(extents.min(),1)),
            "centroid_z": float(centroid[0]), "centroid_y": float(centroid[1]), "centroid_x": float(centroid[2])}


def extract_case_candidates(case_id: str, group_id: str, fold: int, p9: np.ndarray, p14: np.ndarray,
                            b9_tc: np.ndarray, b9_wt: np.ndarray, truth: np.ndarray | None = None):
    p9=np.asarray(p9,dtype=np.float32); p14=np.asarray(p14,dtype=np.float32); p16=(p9+p14)*.5
    anchor=p16 >= ANCHOR_THRESHOLD; labels,count=proposal_labels(p9,p14,anchor)
    distance_missing=int(not anchor.any())
    distance=np.full(anchor.shape, -1.0, dtype=np.float32) if distance_missing else ndi.distance_transform_edt(~anchor).astype(np.float32)
    touching=ndi.binary_dilation(anchor, structure=np.ones((3,3,3),bool)) & ~anchor
    objects=ndi.find_objects(labels, max_label=count); rows=[]
    for component_id,bbox in enumerate(objects,start=1):
        if bbox is None: continue
        local=labels[bbox] == component_id; v9=p9[bbox][local]; v14=p14[bbox][local]; v16=p16[bbox][local]
        row={"case_id":case_id,"patient_group_id":group_id,"fold":int(fold),"component_id":component_id,"region_index":2}
        for axis,part in zip("zyx",bbox): row[f"bbox_{axis}0"]=int(part.start); row[f"bbox_{axis}1"]=int(part.stop)
        row.update(_geometry(local,bbox)); row.update(probability_stats(v9,"B9")); row.update(probability_stats(v14,"B14")); row.update(probability_stats(v16,"P16"))
        for prefix,values in (("B9",v9),("B14",v14)):
            for threshold,suffix in ((.25,"t025"),(.5,"t050")):
                high=values>=threshold; row[f"{prefix}_voxels_{suffix}"]=int(high.sum()); row[f"{prefix}_fraction_{suffix}"]=float(high.mean())
        stack=np.stack((v9,v14)); s25=(stack>=.25).sum(0); s50=(stack>=.5).sum(0)
        row.update({"support1_t025_fraction":float((s25>=1).mean()),"support2_t025_fraction":float((s25>=2).mean()),
                    "support1_t050_fraction":float((s50>=1).mean()),"support2_t050_fraction":float((s50>=2).mean()),
                    "B9_only_t025_fraction":float(((v9>=.25)&(v14<.25)).mean()),
                    "B14_only_t025_fraction":float(((v14>=.25)&(v9<.25)).mean()),"both_high_fraction":float(((v9>=.5)&(v14>=.5)).mean())})
        clipped=np.clip(v16.astype(np.float64),1e-7,1-1e-7)
        row["B16_entropy_mean"]=float((-(clipped*np.log(clipped)+(1-clipped)*np.log(1-clipped))).mean())
        row["model_disagreement"]=float(stack.std(axis=0).mean()); row["model_range_mean"]=float(np.abs(v9-v14).mean())
        row["within_B9_TC_fraction"]=float(np.asarray(b9_tc)[bbox][local].mean()); row["within_B9_WT_fraction"]=float(np.asarray(b9_wt)[bbox][local].mean())
        row["within_B9_ET_fraction"]=float((v9>=.5).mean()); row["within_B14_ET_fraction"]=float((v14>=.5).mean())
        row["minimum_distance_to_B16_ET"]=-1.0 if distance_missing else float(distance[bbox][local].min())
        row["B16_ET_distance_missing"]=distance_missing; row["touches_B16_ET"]=int(touching[bbox][local].any())
        if truth is not None:
            local_truth=np.asarray(truth,dtype=bool)[bbox]; overlap=int((local&local_truth).sum()); precision=overlap/int(local.sum())
            row.update({"overlap_voxels":overlap,"component_precision":precision,"y_exist":int(overlap>0),
                        "y_safe":int(precision>=GEOMETRY_PRECISION_FLOOR)})
        rows.append(row)
    if rows:
        volumes=np.asarray([r["volume_voxels"] for r in rows]); peaks=np.asarray([r["P16_peak"] for r in rows])
        for values,name in ((volumes,"volume_rank"),(peaks,"P16_peak_rank")):
            order=np.argsort(-values,kind="stable"); ranks=np.empty(len(rows),dtype=int); ranks[order]=np.arange(1,len(rows)+1)
            for row,rank in zip(rows,ranks): row[name]=int(rank)
    validate_features(rows)
    return rows, labels, anchor


def validate_features(rows: list[dict]) -> None:
    forbidden={"case_id","patient_group_id","fold","y_exist","y_safe","overlap_voxels","component_precision"}
    if forbidden.intersection(FEATURE_NAMES): raise RuntimeError("leakage column in features")
    for row in rows:
        missing=set(FEATURE_NAMES)-set(row)
        if missing: raise KeyError(f"missing B18 features: {sorted(missing)}")
        if not np.isfinite([row[name] for name in FEATURE_NAMES]).all(): raise ValueError("non-finite B18 feature")


def new_classifier(seed: int = SEED) -> LGBMClassifier:
    params=dict(MODEL_PARAMS); params["random_state"]=int(seed); return LGBMClassifier(**params)


def crossfit(frame: pd.DataFrame, target: str, seed: int) -> tuple[np.ndarray,list[dict]]:
    probabilities=np.full(len(frame),np.nan); audits=[]
    for heldout in range(5):
        validation=frame.fold.eq(heldout).to_numpy(); training=~validation
        train_groups=set(frame.loc[training,"patient_group_id"]); held_groups=set(frame.loc[validation,"patient_group_id"])
        if train_groups & held_groups: raise RuntimeError("patient-group leakage")
        y=frame.loc[training,target].to_numpy(np.int8)
        if np.unique(y).size != 2: raise RuntimeError(f"{target} fold {heldout} lacks both classes")
        model=new_classifier(seed+heldout); model.fit(frame.loc[training,FEATURE_NAMES],y)
        probabilities[validation]=model.predict_proba(frame.loc[validation,FEATURE_NAMES])[:,1]
        audits.append({"heldout_fold":heldout,"training_components":int(training.sum()),"heldout_components":int(validation.sum()),
                       "training_groups":len(train_groups),"heldout_groups":len(held_groups),"patient_group_overlap":0})
    if not np.isfinite(probabilities).all(): raise RuntimeError("incomplete crossfit predictions")
    return probabilities,audits


def gate_state(p_exist: float, p_safe: float) -> str:
    minimum=min(float(p_exist),float(p_safe))
    if minimum>=ACCEPT_THRESHOLD: return "accept"
    if minimum<REJECT_THRESHOLD: return "reject"
    return "abstain"


def apply_accepted(anchor: np.ndarray, labels: np.ndarray, accepted_ids: Iterable[int]) -> np.ndarray:
    anchor=np.asarray(anchor,dtype=bool); ids=np.asarray(list(accepted_ids),dtype=int)
    lookup=np.zeros(int(labels.max())+1,dtype=bool)
    if ids.size: lookup[ids]=True
    output=anchor | lookup[labels]
    if np.any(anchor & ~output): raise RuntimeError("B18 removed B16 voxels")
    return output


def paired_bootstrap(b16: np.ndarray,b18: np.ndarray):
    rng=np.random.default_rng(BOOTSTRAP_SEED); n=len(b16); indices=rng.integers(0,n,size=(BOOTSTRAP_RESAMPLES,n))
    base=np.nanmean(b16[indices],axis=1); refined=np.nanmean(b18[indices],axis=1); delta=refined-base
    return {"resamples":BOOTSTRAP_RESAMPLES,"seed":BOOTSTRAP_SEED,"delta_mean":float(delta.mean()),
            "delta_CI_2.5":float(np.percentile(delta,2.5)),"delta_CI_97.5":float(np.percentile(delta,97.5)),
            "probability_B18_gt_B16":float((delta>0).mean()),"probability_B18_at_least_0.900":float((refined>=.9).mean())}
