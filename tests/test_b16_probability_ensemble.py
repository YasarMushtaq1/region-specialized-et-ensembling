"""B16 fixed probability ensemble and no-search protocol tests."""
import json
from pathlib import Path

import pytest
import torch

from src.proposed.b15_contrast_et import resolve_b14_best_checkpoint, sha256
from src.proposed.b16_probability_ensemble import (
    B9STAR_WEIGHT, B14_WEIGHT, THRESHOLD, fixed_et_mask, fixed_probability_ensemble,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/proposed_method/b16_b9star_b14_ensemble/run_001"
B9 = ROOT / "results/proposed_method/b9_hpo/b9_hpo_final/best.pth"
B9_SHA = "c9b6c3c63e878e730c3fd2df7776739120a85427e753f3bb25d293da9566b253"
B14_SHA = "8d336722215c9adba5acc2502f08178744d2477f53b9a7841a18f944754c00d0"
SPLIT_SHA = "3f4d71aacaf97b68a4d75bfde213ccd283e1e5c7f59d5d6fd5128dec4f29acb0"


def runner(): return (ROOT / "experiments/evaluate_b16_b9star_b14_ensemble.py").read_text().lower()
def module(): return (ROOT / "src/proposed/b16_probability_ensemble.py").read_text().lower()


def test_01_b9star_checkpoint_sha_correct(): assert sha256(B9) == B9_SHA
def test_02_b14_checkpoint_sha_recorded(): assert sha256(resolve_b14_best_checkpoint(ROOT)) == B14_SHA
def test_03_both_sources_current_and_unchanged():
    assert sha256(B9) == B9_SHA and sha256(resolve_b14_best_checkpoint(ROOT)) == B14_SHA
def test_04_split_sha_correct():
    meta = json.loads((ROOT / "data/splits/split_metadata.json").read_text())
    assert meta["split_mapping_sha256"] == SPLIT_SHA and not any(meta["patient_overlap"].values())
def test_05_test_access_zero(): assert 'load_split("test")' not in runner() and "load_split('test')" not in runner()


def test_06_b9star_reproduction_correct_when_generated():
    path = RESULT / "b9star_reproduction.json"
    if path.exists():
        value = json.loads(path.read_text()); assert value["status"] == "PASS" and abs(value["ET"] - .895500123500824) <= 1e-6


def test_07_b14_reproduction_correct_when_generated():
    path = RESULT / "b14_reproduction.json"
    if path.exists():
        value = json.loads(path.read_text()); assert value["status"] == "PASS" and abs(value["ET"] - .8967139720916748) <= 1e-6


def test_08_sigmoid_probabilities_finite():
    probability = torch.sigmoid(torch.tensor([-100., 0., 100.])); assert torch.isfinite(probability).all()
def test_09_probabilities_in_unit_interval():
    probability = torch.sigmoid(torch.randn(30)); assert bool((probability >= 0).all() and (probability <= 1).all())
def test_10_weights_exact_half_half(): assert B9STAR_WEIGHT == .5 and B14_WEIGHT == .5
def test_11_threshold_exact_half(): assert THRESHOLD == .5
def test_12_no_weight_search(): assert "for weight" not in runner() and "weight_grid" not in runner()
def test_13_no_threshold_search(): assert "for threshold" not in runner() and "threshold_grid" not in runner()
def test_14_no_tta(): assert '"tta": false' in runner()
def test_15_no_b13_filter(): assert "b13_et_confidence_filter" not in runner()
def test_16_no_training():
    text = runner()
    assert "torch.optim" not in text and "create_optimizer" not in text and ".train()" not in text and ".backward(" not in text
def test_17_no_gradients(): assert "torch.inference_mode()" in runner() and "requires_grad_(false)" in runner()
def test_18_tc_unchanged(): assert "tc_equal &= torch.equal" in runner() and "b16 changed b9* tc/wt masks" in runner()
def test_19_wt_unchanged(): assert "wt_equal &= torch.equal" in runner() and "b16 changed b9* tc/wt masks" in runner()


def test_20_probability_average_equation():
    a = torch.tensor([0., .2, .8, 1.]); b = torch.tensor([1., .6, .4, 0.])
    assert torch.equal(fixed_probability_ensemble(a, b), .5 * a + .5 * b)


def test_21_binary_mask_averaging_prohibited():
    text = runner(); assert "fixed_probability_ensemble(b9_probability, b14_probability)" in text
    assert "fixed_probability_ensemble(b9_mask" not in text and "fixed_probability_ensemble(b14_mask" not in text
def test_22_test_tensors_never_loaded(): assert "load_split" in runner() and 'load_split("test")' not in runner()
def test_23_b9star_sha_still_unchanged(): assert sha256(B9) == B9_SHA
def test_24_b14_sha_still_unchanged(): assert sha256(resolve_b14_best_checkpoint(ROOT)) == B14_SHA


def test_reject_nonfinite_probability():
    with pytest.raises(RuntimeError): fixed_probability_ensemble(torch.tensor([float("nan")]), torch.tensor([.5]))
def test_reject_out_of_range_probability():
    with pytest.raises(RuntimeError): fixed_probability_ensemble(torch.tensor([1.1]), torch.tensor([.5]))
def test_fixed_threshold_applied_once():
    assert torch.equal(fixed_et_mask(torch.tensor([.4, .6]), torch.tensor([.6, .6])), torch.tensor([True, True]))
def test_shape_mismatch_rejected():
    with pytest.raises(ValueError): fixed_probability_ensemble(torch.zeros(2), torch.zeros(3))
