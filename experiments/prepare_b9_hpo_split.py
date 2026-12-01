"""Create the deterministic patient-group inner split used only by B9-HPO."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1

SEED = 314159
ORIGINAL_SPLIT_SHA256 = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"
OUTPUT = PROJECT / "data/splits/b9_hpo_inner_split.csv"
STATS = PROJECT / "data/splits/b9_hpo_inner_split_stats.json"
TERTILES = PROJECT / "results/proposed_method/b7_decoder_finetune/run_001/train_et_volume_tertiles.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def et_category(voxels: int, thresholds: dict[str, float]) -> str:
    if voxels == 0: return "empty"
    if voxels <= thresholds["small_upper_voxels"]: return "small"
    if voxels <= thresholds["medium_upper_voxels"]: return "medium"
    return "large"


def summarize(rows: list[dict[str, str]], assignment: dict[str, str]) -> dict[str, object]:
    result = {}
    for split in ("hpo_train", "hpo_val"):
        selected = [row for row in rows if assignment[row["patient_group_id"]] == split]
        groups = {row["patient_group_id"] for row in selected}
        group_timepoint_class = {
            row["patient_group_id"]: row["patient_timepoint_class"] for row in selected
        }
        result[split] = {
            "scans": len(selected), "patient_groups": len(groups),
            "scan_ET_categories": dict(sorted(Counter(row["et_category"] for row in selected).items())),
            "single_vs_multi_groups": dict(sorted(Counter(group_timepoint_class.values()).items())),
        }
    return result


def main() -> None:
    metadata = json.loads((PROJECT / "data/splits/split_metadata.json").read_text())
    if metadata["split_mapping_sha256"] != ORIGINAL_SPLIT_SHA256:
        raise RuntimeError("Original frozen split changed")
    _, original_rows = b1.load_split("train")
    if OUTPUT.exists() or STATS.exists():
        raise RuntimeError("Refusing to overwrite an existing B9-HPO inner split")
    thresholds = json.loads(TERTILES.read_text())
    group_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    enriched = []
    for original in original_rows:
        segmentation = np.asanyarray(nib.load(b1.resolve(original["seg_path"])).dataobj)
        voxels = int(np.count_nonzero(segmentation == 3))
        row = {**original, "et_volume_voxels": str(voxels), "et_category": et_category(voxels, thresholds)}
        enriched.append(row); group_rows[row["patient_group_id"]].append(row)
    strata: dict[str, list[str]] = defaultdict(list)
    for patient in sorted(group_rows):
        rows = group_rows[patient]; timepoint_class = "multi" if len(rows) > 1 else "single"
        representative = et_category(max(int(row["et_volume_voxels"]) for row in rows), thresholds)
        stratum = f"{representative}_{timepoint_class}"
        strata[stratum].append(patient)
        for row in rows:
            row["patient_timepoint_class"] = timepoint_class
            row["stratification_category"] = representative
    rng = np.random.default_rng(SEED); assignment = {}
    for stratum in sorted(strata):
        patients = sorted(strata[stratum]); order = rng.permutation(len(patients))
        validation_count = max(1, int(round(0.20 * len(patients)))) if len(patients) > 1 else 0
        validation = {patients[int(index)] for index in order[:validation_count]}
        for patient in patients: assignment[patient] = "hpo_val" if patient in validation else "hpo_train"
    train_groups = {patient for patient, split in assignment.items() if split == "hpo_train"}
    val_groups = {patient for patient, split in assignment.items() if split == "hpo_val"}
    overlap = train_groups & val_groups
    if overlap or train_groups | val_groups != set(group_rows): raise RuntimeError("Invalid patient assignment")
    fieldnames = list(original_rows[0]) + ["et_volume_voxels", "et_category", "patient_timepoint_class",
                                            "stratification_category", "hpo_split"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames); writer.writeheader()
        for row in sorted(enriched, key=lambda item: item["scan_id"]):
            writer.writerow({**row, "hpo_split": assignment[row["patient_group_id"]]})
    counts = summarize(enriched, assignment)
    report = {
        "purpose": "B9-HPO inner split only", "seed": SEED,
        "assignment_algorithm": "sorted patient IDs; stratified by maximum per-patient ET category and single/multi timepoint; seeded permutation",
        "original_train_scans": len(original_rows), "original_train_patient_groups": len(group_rows),
        **counts, "patient_group_overlap": len(overlap), "overlapping_patient_groups": sorted(overlap),
        "all_rows_from_original_train": True, "official_validation_scans_accessed": 0,
        "official_test_manifest_read": False, "official_test_scans_accessed": 0,
        "original_split_sha256": ORIGINAL_SPLIT_SHA256,
        "manifest_sha256": sha256(OUTPUT), "frozen_train_tertiles": thresholds,
        "strata": {name: {"groups": len(patients), "hpo_val_groups": sum(assignment[p] == "hpo_val" for p in patients)}
                    for name, patients in sorted(strata.items())},
    }
    STATS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
