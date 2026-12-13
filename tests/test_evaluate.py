"""Tests for evaluation metrics, prediction dispatch and the patient-level paired bootstrap.

Purpose: check metrics against scikit-learn and a hand-worked sensitivity at 95% specificity, the paired bootstrap (identical models give 0, a worse model gives hi < 0, determinism, patient resampling, pooled over seeds) and predict on a tiny module and callable.
Inputs: fixed small vectors; a 4x4 synthetic uint8 cache.
Outputs: pass/fail.
Claims: all (evaluation and acceptance rule hi >= 0).
Spec: M7.1-M7.5
"""
import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from mu.evaluate import metrics, no_worse, paired_bootstrap, paired_bootstrap_pooled, predict

Y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
Z = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.7, 0.5, 0.9, 0.3, 0.05])


def test_metrics_equal_sklearn():
    m = metrics(Y, Z)
    assert m["auroc"] == roc_auc_score(Y, Z)
    assert m["pr_auc"] == average_precision_score(Y, Z)
    assert set(m) == {"auroc", "pr_auc", "sens_at_spec95"}


def test_sens_at_spec95_hand_worked():
    # 20 negatives scored 0..19, positives at 25, 15.5, 30: FPR<=0.05 allows one false positive (score 19)
    y = np.array([0] * 20 + [1] * 3)
    z = np.array(list(range(20)) + [25, 15.5, 30], dtype=float)
    # threshold just above 19 -> TPR 2/3 with FPR 0; threshold 19 -> FPR 1/20 = 0.05, TPR 2/3 (15.5 < 19)
    assert metrics(y, z)["sens_at_spec95"] == pytest.approx(2 / 3)
    z2 = z.copy(); z2[21] = 19.5  # now 19.5 > 19 so TPR 1 at FPR 0.05
    assert metrics(y, z2)["sens_at_spec95"] == pytest.approx(1.0)


def _data(n_pat=40, per=3, seed=0):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_pat), per)
    y = np.repeat(rng.integers(0, 2, n_pat), per)
    return y, unit, rng


def test_identical_predictions_zero():
    y, unit, rng = _data()
    p = rng.normal(size=len(y)) + y
    b = paired_bootstrap(y, p, p, n=50, unit=unit)
    assert b["diff"] == 0 and b["lo"] == 0 and b["hi"] == 0
    assert no_worse(b)


def test_worse_b_fails_no_worse():
    y, unit, rng = _data(n_pat=80)
    a = y * 2.0 + rng.normal(size=len(y)) * 0.3
    bad = rng.normal(size=len(y))
    b = paired_bootstrap(y, a, bad, n=200, unit=unit)
    assert b["diff"] < 0 and b["hi"] < 0 and not no_worse(b)
    assert no_worse({"hi": 0.0}) and not no_worse({"hi": -1e-9})


def test_deterministic_and_seed_sensitive():
    y, unit, rng = _data()
    a = rng.normal(size=len(y)) + y
    c = rng.normal(size=len(y)) + y
    r1 = paired_bootstrap(y, a, c, n=100, seed=3, unit=unit)
    assert r1 == paired_bootstrap(y, a, c, n=100, seed=3, unit=unit)
    assert r1 != paired_bootstrap(y, a, c, n=100, seed=4, unit=unit)


def test_resamples_patients_not_images():
    # 10 patients x 10 images with patient-constant scores: patient-level draws give a wider interval than image-level
    rng = np.random.default_rng(1)
    unit = np.repeat(np.arange(10), 10)
    y = np.repeat(np.array([0, 1] * 5), 10)
    a = np.repeat(rng.normal(size=10), 10) + y  # scores constant within a patient
    c = np.repeat(rng.normal(size=10), 10) + y
    pat = paired_bootstrap(y, a, c, n=300, unit=unit)
    img = paired_bootstrap(y, a, c, n=300, unit=None)
    assert pat["hi"] - pat["lo"] > img["hi"] - img["lo"]


def test_single_class_redraw_recorded():
    y = np.array([1, 0, 0, 0]); unit = np.arange(4)
    a = np.array([3.0, 0, 1, 2]); c = np.array([2.0, 3, 1, 0])
    b = paired_bootstrap(y, a, c, n=20, unit=unit)
    assert b["redraws"] > 0  # P(no positive) = (3/4)^4 per draw


def test_pooled_single_seed_equals_plain_and_two_seeds_run():
    y, unit, rng = _data()
    a = rng.normal(size=len(y)) + y
    c = rng.normal(size=len(y)) + y
    plain = paired_bootstrap(y, a, c, n=60, unit=unit)
    pooled = paired_bootstrap_pooled({0: (y, a, c, unit)}, n=60)
    assert plain == pooled
    two = paired_bootstrap_pooled({1: (y, a, c, unit), 0: (y, c, a, unit)}, n=60)
    assert two["diff"] == pytest.approx(0.0)  # per-seed diffs are negatives of each other


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(3)
        self.fc = torch.nn.Linear(3, 1)

    def forward(self, x):
        return self.fc(self.bn(x).mean((2, 3)))


def test_predict_module_callable_and_eval_mode():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(6, 4, 4, 3), dtype=np.uint8)
    cache = (arr, {f"i{k}": k for k in range(6)})
    names = ["i4", "i1", "i5"]
    torch.manual_seed(0)
    m = _Tiny()
    m.train()
    p = predict(m, names, cache, device="cpu", batch=2)
    assert p.shape == (3,) and p.dtype == np.float64
    assert not m.bn.training  # predict leaves eval mode
    assert m.bn.num_batches_tracked == 0  # no running-stat updates
    # equals manual normalised forward
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (torch.from_numpy(arr[[4, 1, 5]]).permute(0, 3, 1, 2).float() / 255 - mean) / std
    with torch.no_grad():
        ref = m(x).squeeze(1).numpy()
    assert np.allclose(p, ref, atol=1e-6)
    # callable head: receives the normalised batch
    q = predict(lambda xb: xb.mean((1, 2, 3)), names, cache, device="cpu", batch=2)
    assert np.allclose(q, x.mean((1, 2, 3)).numpy(), atol=1e-6)
    with pytest.raises(TypeError):
        predict(np.zeros(1281), names, cache, device="cpu")
