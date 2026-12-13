"""Tests for recipe B: frozen-backbone features and the certified convex head.

Purpose: check that the Newton solver reaches gradient norm < 1e-10 (also on a shard with no positive), that the certificate of the honest retrain after removing 3 rows is >= 1,000x smaller than that of the not-unlearned head and that bound >= ||theta - theta*|| for both, that the solver gives identical bytes on repeated runs at 1 thread and restores the caller's thread count, that revoke_head refuses val/test/unknown patients without changing anything and keeps a cumulative exclude, that the closed-form re-merge matches a from-scratch merge, that lambda selection breaks ties to the smaller value, and that feature extraction equals the backbone's pooled output and resumes to identical bytes.
Inputs: synthetic float32 features (200 x 1280, seeded), a hand-made two-shard manifest, a 6-image 64 px synthetic cache.
Outputs: pass/fail.
Claims: all (recipe B: certified withdrawal by a checkable certificate).
Spec: M8.1-M8.7 (uses M6.1, M6.2, M6.3, M5.2, M5.3)
"""
import numpy as np
import pytest
import torch

from mu.head import (certificate, fit_shard, merge_heads, revoke_head, scores, select_lambda, train_head)
from mu.merge import running_sum
from mu.revoke import NotInTrainPool, remerge

LAM = 1e-2


def _data(n=200, d=1280, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d) / np.sqrt(d)
    y = ((F @ w + 0.5 * rng.normal(size=n)) > 0.8).astype(np.int64)  # imbalanced, not separable by construction
    return F, y


def _grad_norm(theta, F, y, lam):
    return certificate(theta, F, y, lam)["grad_norm"]


def test_train_head_converges():
    F, y = _data()
    theta = train_head(F, y, LAM)
    assert theta.dtype == np.float64 and theta.shape == (1281,)
    assert _grad_norm(theta, F, y, LAM) < 1e-10


def test_train_head_no_positive_converges():
    F, _ = _data(n=50)
    theta = train_head(F, np.zeros(50, dtype=np.int64), LAM)
    assert _grad_norm(theta, F, np.zeros(50, dtype=np.int64), LAM) < 1e-10
    assert theta[-1] < 0  # bias pushed negative


def test_certificate_separates_unlearned_from_not():
    F, y = _data()
    full = train_head(F, y, LAM)
    keep = np.setdiff1d(np.arange(len(y)), [3, 50, 120])
    Fr, yr = F[keep], y[keep]
    honest = train_head(Fr, yr, LAM)
    c_honest, c_stale = certificate(honest, Fr, yr, LAM), certificate(full, Fr, yr, LAM)
    assert c_honest["grad_norm"] < 1e-10
    assert c_honest["bound"] == c_honest["grad_norm"] / LAM
    assert c_stale["bound"] >= 1000 * c_honest["bound"]
    assert c_honest["bound"] >= np.linalg.norm(honest - honest)
    assert c_stale["bound"] >= np.linalg.norm(full - honest)


def test_same_bytes_at_one_thread_and_caller_threads_restored():
    F, y = _data()
    torch.set_num_threads(1)
    a = train_head(F, y, LAM)
    b = train_head(F, y, LAM)
    assert a.tobytes() == b.tobytes()
    torch.set_num_threads(3)
    try:
        train_head(F[:40], y[:40], LAM)
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(1)


def test_unweighted_differs_and_converges():
    F, y = _data()
    a, b = train_head(F, y, LAM), train_head(F, y, LAM, class_weighted=False)
    assert not np.array_equal(a, b)
    assert certificate(b, F, y, LAM, class_weighted=False)["grad_norm"] < 1e-10


# --- shards, merges, revocation ---------------------------------------------------------------------------------
PATIENTS = {p: [f"{p}{i:02d}" for i in range(10)] for p in "ABCDEFGHIJ"}
PATIENTS["V"] = ["V00"]
PATIENTS["T"] = ["T00"]
UNITS = {f"u{p}": {"patients": [p], "images": PATIENTS[p], "n_pos": 0} for p in PATIENTS}
S0 = {"id": "H0_S0", "hospital": "H0", "slices": [PATIENTS["A"] + PATIENTS["B"], PATIENTS["C"] + PATIENTS["D"],
                                                   PATIENTS["E"]]}
S1 = {"id": "H1_S0", "hospital": "H1", "slices": [PATIENTS["F"] + PATIENTS["G"], PATIENTS["H"] + PATIENTS["I"],
                                                   PATIENTS["J"]]}
MANIFEST = {"units": UNITS, "shards": [S0, S1],
            "splits": {"train_pool": sorted(u for u in UNITS if u not in ("uV", "uT")), "val": ["uV"], "test": ["uT"]}}
NAMES = sorted(n for v in PATIENTS.values() for n in v)


@pytest.fixture(scope="module")
def feats():
    F, y = _data(n=len(NAMES), seed=1)
    return (F, {n: i for i, n in enumerate(NAMES)}), {n: int(y[i]) for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module")
def base(feats):
    fs, labels = feats
    return {s["id"]: fit_shard(s, fs, labels, LAM) for s in (S0, S1)}


def _rev(patients, ings, feats):
    fs, labels = feats
    return revoke_head(MANIFEST, patients, ings, fs, labels, LAM, patient_images=PATIENTS)


def test_fit_shard_ingredient(base):
    ing = base["H0_S0"]
    assert ing["n"] == 50 and ing["tau"].dtype == torch.float64 and ing["tau"].shape == (1281,)
    assert ing["fisher"].shape == (1281,) and ing["certificate"]["grad_norm"] < 1e-10


def test_revoke_head_refits_and_records_both_certificates(base, feats):
    fs, labels = feats
    r = _rev("C", base, feats)
    assert r["shards"] == ["H0_S0"] and set(r["new_ingredients"]) == {"H0_S0"}
    new = r["new_ingredients"]["H0_S0"]
    assert new["exclude"] == frozenset(PATIENTS["C"]) and new["version"] == 1 and new["n"] == 40
    ref = fit_shard(S0, fs, labels, LAM, exclude=frozenset(PATIENTS["C"]))
    assert torch.equal(new["tau"], ref["tau"]) and torch.equal(new["fisher"], ref["fisher"])
    cert = r["certificates"]["H0_S0"]
    assert cert["new"]["grad_norm"] < 1e-10
    assert cert["previous"]["bound"] >= 1000 * cert["new"]["bound"]


def test_revoke_head_cumulative_exclude(base, feats):
    fs, labels = feats
    first = _rev("C", base, feats)
    second = _rev("A", {**base, **first["new_ingredients"]}, feats)
    new = second["new_ingredients"]["H0_S0"]
    assert new["exclude"] == frozenset(PATIENTS["A"] + PATIENTS["C"]) and new["version"] == 2 and new["n"] == 30
    ref = fit_shard(S0, fs, labels, LAM, exclude=frozenset(PATIENTS["A"] + PATIENTS["C"]))
    assert torch.equal(new["tau"], ref["tau"])
    with pytest.raises(ValueError, match="already withdrawn"):
        _rev("C", {**base, **second["new_ingredients"]}, feats)


@pytest.mark.parametrize("pid", ["V", "T", "nobody"])
def test_revoke_head_refuses_outside_train_pool(base, feats, pid):
    snapshot = {k: (v["tau"].clone(), v.get("version", 0)) for k, v in base.items()}
    with pytest.raises(NotInTrainPool):
        _rev(pid, base, feats)
    assert all(torch.equal(base[k]["tau"], t) and base[k].get("version", 0) == v for k, (t, v) in snapshot.items())


def test_revoke_head_empties_shard(base, feats):
    r = _rev(list("ABCDE"), base, feats)
    new = r["new_ingredients"]["H0_S0"]
    assert new["n"] == 0 and torch.equal(new["tau"], torch.zeros(1281, dtype=torch.float64))
    assert torch.equal(new["fisher"], torch.zeros(1281, dtype=torch.float64))
    assert r["certificates"]["H0_S0"]["new"] == {"grad_norm": 0.0, "bound": 0.0}
    prev = r["certificates"]["H0_S0"]["previous"]["bound"]
    assert np.isclose(prev, float(torch.linalg.vector_norm(base["H0_S0"]["tau"])), rtol=1e-12)
    after = [new, base["H1_S0"]]
    for method in ["uniform", "weighted", "fisher"]:
        rs = remerge(running_sum([base["H0_S0"], base["H1_S0"]], method), base, r["new_ingredients"], method)
        scratch = merge_heads(after, method)
        assert torch.isfinite(scratch).all() and torch.allclose(rs.delta(), scratch, rtol=0, atol=1e-12)
    assert torch.allclose(merge_heads(after, "weighted"), base["H1_S0"]["tau"], rtol=0, atol=1e-12)
    assert torch.isfinite(merge_heads(after, "ties")).all()


def test_remerge_closed_form_matches_scratch(base, feats):
    r = _rev("C", base, feats)
    after = {**base, **r["new_ingredients"]}
    for method in ["uniform", "weighted", "fisher"]:
        rs = remerge(running_sum([base["H0_S0"], base["H1_S0"]], method), base, r["new_ingredients"], method)
        scratch = merge_heads([after["H0_S0"], after["H1_S0"]], method)
        assert torch.allclose(rs.delta(), scratch, rtol=0, atol=1e-12)
    assert merge_heads([after["H0_S0"], after["H1_S0"]], "ties").shape == (1281,)


def test_scores_are_affine():
    F, y = _data(n=10)
    theta = np.arange(1281, dtype=np.float64) / 1281
    assert np.allclose(scores(theta, F), F.astype(np.float64) @ theta[:-1] + theta[-1], rtol=0, atol=1e-12)


def test_select_lambda_ties_to_smaller(feats, monkeypatch):
    fs, labels = feats
    import mu.head
    monkeypatch.setattr(mu.head, "metrics", lambda y, p: {"auroc": 0.75})
    out = select_lambda([S0, S1], fs, labels, ["A00", "F00", "B00", "G05"], grid=(1e-1, 1e-3, 1e-2))
    assert out["lam"] == 1e-3 and set(out["val_auroc"]) == {1e-1, 1e-3, 1e-2}


# --- features --------------------------------------------------------------------------------------------------
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FNAMES = [f"img{i}" for i in range(6)]


@pytest.fixture(scope="module")
def tiny_cache():
    arr = np.random.default_rng(0).integers(0, 256, (6, 64, 64, 3), dtype=np.uint8)
    return arr, {n: i for i, n in enumerate(FNAMES)}


def test_features_equal_pooled_backbone(tiny_cache):
    from mu.features import backbone, extract_features
    from mu.train import _images, _normalise
    F = extract_features(tiny_cache, FNAMES, DEV, batch=4)
    assert F.dtype == np.float32 and F.shape == (6, 1280)
    m = backbone().to(DEV)
    assert not m.training and all(not mod.training for mod in m.modules())
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False  # extract_features computes in true float32 (M8.1)
    try:
        with torch.no_grad():
            x = _normalise(_images(tiny_cache, FNAMES).to(DEV))
            ref = torch.flatten(m.avgpool(m.features(x)), 1).cpu().numpy()
    finally:
        torch.backends.cudnn.allow_tf32 = old
    assert torch.backends.cudnn.allow_tf32 == old  # extract_features restored the caller's flag
    assert np.allclose(F, ref, rtol=1e-4, atol=1e-5)


def test_features_resume_identical(tiny_cache, tmp_path):
    from mu.features import extract_features
    full = extract_features(tiny_cache, FNAMES, DEV, out=tmp_path / "a", batch=2)
    part = extract_features(tiny_cache, FNAMES, DEV, out=tmp_path / "b", batch=2, stop_after_batches=1)
    assert part is None and not (tmp_path / "b" / "COMPLETE").exists()
    resumed = extract_features(tiny_cache, FNAMES, DEV, out=tmp_path / "b", batch=2)
    assert full.tobytes() == resumed.tobytes()
    assert (tmp_path / "b" / "COMPLETE").exists()
    with pytest.raises(ValueError, match="ascending"):
        extract_features(tiny_cache, FNAMES[::-1], DEV, out=tmp_path / "c", batch=2)
