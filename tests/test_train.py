"""Tests for recipe A shard training: frozen parameters, determinism, exact resume, emptied slices.

Purpose: check that only the trainable set moves, BatchNorm statistics never change, two runs are bit-identical, resuming from a checkpoint equals the full run, and an exclude that empties a slice still checkpoints it and equals training without those images (Review Focus 3).
Inputs: a tiny synthetic shard (2 slices x 8 images of 64 px), theta0 from build_model(0); 1 epoch per slice, batch 4, CPU, 1 thread (plus the same on GPU when present).
Outputs: pass/fail.
Claims: all (exact revocation rests on deterministic, resumable shard training).
Spec: M3.4, M4.2-M4.9, M6.2
"""
import copy

import numpy as np
import pytest
import torch

import mu.train
from mu.model import build_model, trainable_names
from mu.train import train_shard

NAMES = [f"ISIC_{i:07d}" for i in range(16)]
SHARD = {"id": "H0_S0", "hospital": "H0", "slices": [NAMES[:8], NAMES[8:]]}
LABELS = {n: int(i % 3 == 0) for i, n in enumerate(NAMES)}
KW = dict(epochs=1, batch_size=4)


@pytest.fixture(scope="module")
def theta0():
    torch.set_num_threads(1)
    return build_model(0).state_dict()


@pytest.fixture(scope="module")
def cache():
    arr = np.random.default_rng(0).integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
    return arr, {n: i for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module")
def full(theta0, cache):
    return train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, **KW)


def _same(a, b):
    assert a["sha256"] == b["sha256"]
    assert all(torch.equal(a["weights"][k], b["weights"][k]) for k in a["weights"])
    assert torch.equal(a["tau"], b["tau"]) and torch.equal(a["fisher"], b["fisher"]) and a["n"] == b["n"]


def test_ingredient_fields(full, theta0):
    names = trainable_names(build_model(0))
    assert list(full["weights"]) == names and full["shard"] == "H0_S0" and full["n"] == 16
    assert full["tau"].dtype == torch.float64 and full["tau"].shape == (1_130_673,)
    assert full["fisher"].dtype == torch.float64 and full["fisher"].shape == (1_130_673,)
    assert (full["fisher"] >= 0).all() and full["fisher"].sum() > 0
    flat0 = torch.cat([theta0[n].double().flatten() for n in names])
    flat = torch.cat([full["weights"][n].double().flatten() for n in names])
    assert torch.equal(full["tau"], flat - flat0) and full["tau"].abs().sum() > 0
    assert [c["k"] for c in full["checkpoints"]] == [0, 1]


def test_only_trainable_change_and_bn_stats_frozen(theta0, cache, monkeypatch):
    built = []
    real = mu.train.from_state
    monkeypatch.setattr(mu.train, "from_state", lambda sd: built.append(real(sd)) or built[-1])
    ing = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, **KW)
    sd = built[-1].state_dict()
    trainable = set(ing["weights"])
    frozen = [k for k in sd if k not in trainable]
    assert any("running_mean" in k for k in frozen) and any("num_batches_tracked" in k for k in frozen)
    assert all(torch.equal(sd[k], theta0[k]) for k in frozen)
    assert all(torch.equal(sd[k], ing["weights"][k]) for k in trainable)
    assert sum(not torch.equal(sd[k], theta0[k]) for k in trainable) > len(trainable) // 2


def test_two_runs_bit_identical(full, theta0, cache):
    _same(full, train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, **KW))


def test_resume_from_slice_equals_full_run(full, theta0, cache):
    stored = copy.deepcopy(full["checkpoints"][0])
    seen = []
    resumed = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, start_slice=1, previous=full,
                          on_checkpoint=seen.append, **KW)
    _same(full, resumed)
    assert [c["k"] for c in seen] == [1] and [c["k"] for c in resumed["checkpoints"]] == [0, 1]
    # loading checkpoint 0 deep-copies it: the stored one is unchanged (AdamW step counts included)
    after = full["checkpoints"][0]["optimizer"]["state"]
    assert all(torch.equal(stored["optimizer"]["state"][i]["step"], after[i]["step"]) for i in after)
    assert all(torch.equal(stored["weights"][k], full["checkpoints"][0]["weights"][k]) for k in stored["weights"])


def test_resume_needs_previous(theta0, cache):
    with pytest.raises(ValueError):
        train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, start_slice=1, **KW)


def test_exclude_emptying_a_slice_checkpoints_it_and_equals_training_without(theta0, cache):
    seen = []
    ing = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, exclude=set(NAMES[:8]),
                      on_checkpoint=seen.append, **KW)
    assert [c["k"] for c in seen] == [0, 1] and len(ing["checkpoints"]) == 2 and ing["n"] == 8
    c0 = ing["checkpoints"][0]
    assert all(torch.equal(c0["weights"][k], theta0[k]) for k in c0["weights"])
    without = {**SHARD, "slices": [[], NAMES[8:]]}
    _same(ing, train_shard(without, cache, LABELS, 0, "cpu", theta0=theta0, **KW))


def test_cheap_path_emptied_last_slice_equals_gold(full, theta0, cache):
    """M6.2: resume from the current version's checkpoint 0 with slice 1 withdrawn == gold retrain from theta0."""
    gone = set(NAMES[8:])
    cheap = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, start_slice=1, previous=full, exclude=gone,
                        **KW)
    gold = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, exclude=gone, **KW)
    _same(cheap, gold)
    c0, c1 = cheap["checkpoints"]
    assert all(torch.equal(c0["weights"][k], c1["weights"][k]) for k in c0["weights"])  # slice 1 was a no-op
    assert cheap["n"] == 8


def test_partial_exclude_equals_training_without(theta0, cache):
    gone = {NAMES[1], NAMES[9], NAMES[12]}
    ing = train_shard(SHARD, cache, LABELS, 0, "cpu", theta0=theta0, exclude=gone, **KW)
    without = {**SHARD, "slices": [[n for n in s if n not in gone] for s in SHARD["slices"]]}
    _same(ing, train_shard(without, cache, LABELS, 0, "cpu", theta0=theta0, **KW))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_two_runs_and_resume_bit_identical(theta0, cache):
    a = train_shard(SHARD, cache, LABELS, 0, "cuda", theta0=theta0, **KW)
    _same(a, train_shard(SHARD, cache, LABELS, 0, "cuda", theta0=theta0, **KW))
    _same(a, train_shard(SHARD, cache, LABELS, 0, "cuda", theta0=theta0, start_slice=1, previous=a, **KW))
    assert a["checkpoints"][0]["scaler"]  # mixed precision: the GradScaler state is stored
