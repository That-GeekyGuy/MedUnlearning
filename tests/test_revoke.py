"""Tests for recipe A revocation (cheap path) against the gold standard.

Purpose: check that revoke equals gold bit for bit (shard artifact and every merge), that sequential revocations of one shard (an earlier slice, the same slice) equal gold under the union exclude, that withdrawing a patient glued with another retrains the unit's shard and keeps the partner's images (Review Focus 4), and that a val/test/unknown patient raises NotInTrainPool and changes nothing (Review Focus 2).
Inputs: a hand-made manifest with two shards of 3 slices x 4 images (64 px synthetic), theta0 from build_model(0); 1 epoch per slice, batch 4, CPU, 1 thread.
Outputs: pass/fail.
Claims: all (exact revocation: the cheap path reproduces the retrain-one-shard gold model).
Spec: M6.1-M6.4, M5.2, M5.3
"""
import copy

import numpy as np
import pytest
import torch

import mu.revoke
from mu.merge import full_state, merge, running_sum
from mu.model import build_model, from_state
from mu.revoke import NotInTrainPool, gold, remerge, revoke
from mu.train import train_shard

# patient -> images; A and Q are glued into one placement unit (same slice of H0_S0)
PATIENT_IMAGES = {p: [f"{p}{i}" for i in range(2)] for p in "ABCDEFGHIQXY"}
PATIENT_IMAGES["V"] = ["V0", "V1"]  # val
PATIENT_IMAGES["T"] = ["T0"]  # test
UNITS = {f"u{p}": {"patients": [p], "images": PATIENT_IMAGES[p], "n_pos": 0} for p in "BCDEFGHIXYVT"}
UNITS["uAQ"] = {"patients": ["A", "Q"], "images": PATIENT_IMAGES["A"] + PATIENT_IMAGES["Q"], "n_pos": 0}
S0 = {"id": "H0_S0", "hospital": "H0",
      "slices": [["B0", "B1", "X0", "X1"], ["A0", "A1", "Q0", "Q1"], ["C0", "C1", "Y0", "Y1"]]}
S1 = {"id": "H1_S0", "hospital": "H1",
      "slices": [["D0", "D1", "E0", "E1"], ["F0", "F1", "G0", "G1"], ["H0", "H1", "I0", "I1"]]}
MANIFEST = {"units": UNITS, "shards": [S0, S1],
            "splits": {"train_pool": sorted(u for u in UNITS if u not in ("uV", "uT")), "val": ["uV"], "test": ["uT"]}}
NAMES = sorted(n for v in PATIENT_IMAGES.values() for n in v)
LABELS = {n: int(i % 3 == 0) for i, n in enumerate(NAMES)}
KW = dict(epochs=1, batch_size=4)
LINEAR = ["uniform", "weighted", "fisher"]


@pytest.fixture(scope="module")
def theta0():
    torch.set_num_threads(1)
    return build_model(0).state_dict()


@pytest.fixture(scope="module")
def cache():
    arr = np.random.default_rng(0).integers(0, 256, (len(NAMES), 64, 64, 3), dtype=np.uint8)
    return arr, {n: i for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module")
def base(theta0, cache):
    return {s["id"]: train_shard(s, cache, LABELS, 0, "cpu", theta0=theta0, **KW) for s in (S0, S1)}


def _run(fn, patients, ings, theta0, cache):
    return fn(MANIFEST, patients, ings, cache, LABELS, 0, "cpu", theta0=theta0, patient_images=PATIENT_IMAGES, **KW)


@pytest.fixture(scope="module")
def after_a(base, theta0, cache):
    return _run(revoke, "A", base, theta0, cache)


def _apply(ings, result):
    return {**ings, **result["new_ingredients"]}


def _same(a, b):
    assert a["sha256"] == b["sha256"] and a["n"] == b["n"] and a["exclude"] == b["exclude"]
    assert all(torch.equal(a["weights"][k], b["weights"][k]) for k in a["weights"])
    assert torch.equal(a["tau"], b["tau"]) and torch.equal(a["fisher"], b["fisher"])


def _ordered(ings):
    return [ings[s["id"]] for s in MANIFEST["shards"]]


def _check_equals_gold(cheap, ref, before, theta0):
    """M6.5: identical shard artifacts; merges bit-identical from scratch; closed-form linear re-merge within round-off."""
    assert cheap["shards"] == ref["shards"]
    for sid in cheap["shards"]:
        _same(cheap["new_ingredients"][sid], ref["new_ingredients"][sid])
    mine, theirs = _apply(before, cheap), _apply(before, ref)
    for method in LINEAR + ["ties"]:
        a, b = merge(_ordered(mine), theta0, method), merge(_ordered(theirs), theta0, method)
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a), method
    for method in LINEAR:
        upd = remerge(running_sum(_ordered(before), method), before, cheap["new_ingredients"], method)
        want = running_sum(_ordered(theirs), method).delta()
        assert torch.allclose(upd.delta(), want, rtol=1e-9, atol=1e-12), method


def test_revoke_equals_gold_bit_for_bit(base, after_a, theta0, cache):
    ref = _run(gold, "A", base, theta0, cache)
    assert after_a["patients"] == ["A"] and after_a["shards"] == ["H0_S0"] and after_a["k"] == {"H0_S0": 1}
    assert after_a["seconds"] > 0
    new = after_a["new_ingredients"]["H0_S0"]
    assert new["exclude"] == frozenset({"A0", "A1"}) and new["n"] == 10 and new["version"] == 1
    assert "H1_S0" not in after_a["new_ingredients"]  # every other shard untouched
    # checkpoint 0 is carried from the current version, not retrained
    assert all(torch.equal(new["checkpoints"][0]["weights"][k], base["H0_S0"]["checkpoints"][0]["weights"][k])
               for k in new["weights"])
    _check_equals_gold(after_a, ref, base, theta0)
    model = from_state(full_state(theta0, merge(_ordered(_apply(base, after_a)), theta0, "uniform")))
    assert sum(p.numel() for p in model.parameters()) > 0  # trainable params + theta0's frozen ones and buffers load


def test_glued_partner_withdrawn_retrains_unit_shard_same_slice_after_earlier(base, after_a, theta0, cache):
    """Review Focus 4 + carried finding 1: Q shares A's unit and slice; revoked after A, from A's version."""
    cur = _apply(base, after_a)
    cheap = _run(revoke, "Q", cur, theta0, cache)
    ref = _run(gold, "Q", cur, theta0, cache)
    assert cheap["shards"] == ["H0_S0"] and cheap["k"] == {"H0_S0": 1}
    new = cheap["new_ingredients"]["H0_S0"]
    assert new["exclude"] == frozenset({"A0", "A1", "Q0", "Q1"}) and new["n"] == 8 and new["version"] == 2
    _check_equals_gold(cheap, ref, cur, theta0)


def test_sequential_revocation_in_an_earlier_slice_equals_gold_union(base, after_a, theta0, cache):
    cur = _apply(base, after_a)
    cheap = _run(revoke, "B", cur, theta0, cache)
    ref = _run(gold, "B", cur, theta0, cache)
    assert cheap["k"] == {"H0_S0": 0}
    assert cheap["new_ingredients"]["H0_S0"]["exclude"] == frozenset({"A0", "A1", "B0", "B1"})
    _check_equals_gold(cheap, ref, cur, theta0)


def test_withdrawing_glued_patient_keeps_partner_images(base, after_a):
    new = after_a["new_ingredients"]["H0_S0"]
    assert not {"Q0", "Q1"} & new["exclude"] and new["n"] == base["H0_S0"]["n"] - 2


def test_base_ingredients_never_mutated(base, after_a):
    assert "exclude" not in base["H0_S0"] and len(base["H0_S0"]["checkpoints"]) == 3
    assert after_a["new_ingredients"]["H0_S0"] is not base["H0_S0"]


# ---- refusals and planning: no training (train_shard replaced) ----

def _fake(sid, exclude=()):
    return {"shard": sid, "sha256": sid, "tau": torch.zeros(1, dtype=torch.float64), "exclude": frozenset(exclude)}


def _no_training(*a, **k):
    raise AssertionError("train_shard must not be called")


@pytest.mark.parametrize("fn", [revoke, gold])
@pytest.mark.parametrize("patients", ["V", "T", "nobody", ["B", "V"], ["T", "B"]])
def test_not_in_train_pool_raises_and_changes_nothing(fn, patients, monkeypatch):
    monkeypatch.setattr(mu.revoke, "train_shard", _no_training)
    ings = {"H0_S0": _fake("H0_S0"), "H1_S0": _fake("H1_S0")}
    snap = copy.deepcopy(ings)
    with pytest.raises(NotInTrainPool):
        fn(MANIFEST, patients, ings, None, LABELS, 0, "cpu", theta0={}, patient_images=PATIENT_IMAGES)
    assert ings.keys() == snap.keys() and all(ings[k]["sha256"] == snap[k]["sha256"] and
                                              ings[k]["exclude"] == snap[k]["exclude"] for k in ings)


def test_already_withdrawn_patient_refused(monkeypatch):
    monkeypatch.setattr(mu.revoke, "train_shard", _no_training)
    ings = {"H0_S0": _fake("H0_S0", {"A0", "A1"}), "H1_S0": _fake("H1_S0")}
    with pytest.raises(ValueError, match="already withdrawn"):
        revoke(MANIFEST, "A", ings, None, LABELS, 0, "cpu", theta0={}, patient_images=PATIENT_IMAGES)


def test_missing_patient_images_refused(monkeypatch):
    monkeypatch.setattr(mu.revoke, "train_shard", _no_training)
    ings = {"H0_S0": _fake("H0_S0"), "H1_S0": _fake("H1_S0")}
    with pytest.raises(ValueError):
        revoke(MANIFEST, "A", ings, None, LABELS, 0, "cpu", theta0={}, patient_images={"A": ["Z9"]})


def test_batch_plans_each_shard_with_cumulative_exclude_and_current_version(monkeypatch):
    calls = []

    def record(shard, cache, labels, seed, device, **kw):
        calls.append((shard["id"], kw))
        return {"shard": shard["id"], "sha256": "new", "tau": torch.zeros(1, dtype=torch.float64)}

    monkeypatch.setattr(mu.revoke, "train_shard", record)
    ings = {"H0_S0": _fake("H0_S0", {"A0", "A1"}), "H1_S0": _fake("H1_S0")}
    out = revoke(MANIFEST, ["C", "Q", "A", "F"], ings, None, LABELS, 0, "cpu", theta0={},
                 patient_images=PATIENT_IMAGES)
    assert out["shards"] == ["H0_S0", "H1_S0"] and out["k"] == {"H0_S0": 1, "H1_S0": 1}
    (s0, kw0), (s1, kw1) = calls
    assert s0 == "H0_S0" and kw0["start_slice"] == 1 and kw0["previous"] is ings["H0_S0"]
    assert kw0["exclude"] == frozenset({"A0", "A1", "C0", "C1", "Q0", "Q1"})
    assert s1 == "H1_S0" and kw1["exclude"] == frozenset({"F0", "F1"})
    assert out["new_ingredients"]["H0_S0"]["version"] == 1
    assert out["new_ingredients"]["H1_S0"]["exclude"] == frozenset({"F0", "F1"})
    assert ings["H1_S0"]["exclude"] == frozenset()  # inputs untouched
    g = gold(MANIFEST, ["C", "Q", "A", "F"], ings, None, LABELS, 0, "cpu", theta0={}, patient_images=PATIENT_IMAGES)
    assert g["shards"] == out["shards"] and all(kw["start_slice"] == 0 and kw.get("previous") is None
                                                for _, kw in calls[2:])
    assert calls[2][1]["exclude"] == kw0["exclude"]


def test_remerge_leaves_the_old_sum_unchanged_and_refuses_unknown_shard():
    old = {"s0": {"shard": "s0", "tau": torch.tensor([1.0, 2.0], dtype=torch.float64), "n": 2},
           "s1": {"shard": "s1", "tau": torch.tensor([3.0, 4.0], dtype=torch.float64), "n": 2}}
    rs = running_sum(list(old.values()), "uniform")
    n0 = rs.N.clone()
    new = {"s1": {"shard": "s1", "tau": torch.tensor([5.0, 6.0], dtype=torch.float64), "n": 1}}
    upd = remerge(rs, old, new, "uniform")
    assert torch.equal(rs.N, n0) and torch.equal(upd.delta(), torch.tensor([3.0, 4.0], dtype=torch.float64))
    with pytest.raises(KeyError):
        remerge(rs, old, {"s9": new["s1"]}, "uniform")
