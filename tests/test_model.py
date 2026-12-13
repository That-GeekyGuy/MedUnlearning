"""Tests for the recipe A model, theta0 storage, the trainable set, module modes, augmentation and tensor hashing.

Purpose: check the M3 architecture (one-logit head, seeded theta0), the trainable count, frozen BatchNorm in training mode, the M4.5 symmetry draw and the M1.1 tensor hash.
Inputs: the ImageNet EfficientNet-B0 weights (downloaded once into data/torch on the server); synthetic tensors.
Outputs: pass/fail.
Claims: all (every shard starts from the same theta0 and trains the same parameter set).
Spec: M1.1, M3.1-M3.4, M4.5
"""
import hashlib

import pytest
import torch
from torch import nn

from mu.augment import augment
from mu.hashing import tensor_sha256
from mu.model import build_model, freeze, from_state, load_theta0, save_theta0, set_train_mode, trainable_names
from mu.seeding import derive_seed


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return build_model(0)


def test_trainable_count_and_order(model):
    names = trainable_names(model)
    assert names == [n for n, _ in model.named_parameters() if n.startswith(("features.7.", "features.8.", "classifier."))]
    params = dict(model.named_parameters())
    count = lambda pre: sum(params[n].numel() for n in names if n.startswith(pre))
    assert count("") == 1_130_673
    assert (count("features.7."), count("features.8."), count("classifier.")) == (717_232, 412_160, 1_281)


def test_head_is_one_logit_with_dropout(model):
    assert isinstance(model.classifier[0], nn.Dropout) and model.classifier[0].p == 0.2
    assert isinstance(model.classifier[1], nn.Linear) and model.classifier[1].out_features == 1


def test_freeze_sets_requires_grad_exactly_on_trainable(model):
    freeze(model)
    names = set(trainable_names(model))
    assert {n for n, p in model.named_parameters() if p.requires_grad} == names


def test_theta0_head_seeded(model):
    again = build_model(0)
    other = build_model(1)
    assert torch.equal(again.classifier[1].weight, model.classifier[1].weight)
    assert not torch.equal(other.classifier[1].weight, model.classifier[1].weight)
    torch.manual_seed(derive_seed(0, "theta0"))
    ref = nn.Linear(1280, 1)
    assert torch.equal(ref.weight, model.classifier[1].weight) and torch.equal(ref.bias, model.classifier[1].bias)


def test_theta0_save_load_checks_hash(model, tmp_path):
    sha = save_theta0(model, tmp_path / "theta0.pt")
    assert sha == tensor_sha256(model.state_dict())
    sd = load_theta0(tmp_path / "theta0.pt", sha)
    rebuilt = from_state(sd)
    assert tensor_sha256(rebuilt.state_dict()) == sha
    with pytest.raises(ValueError):
        load_theta0(tmp_path / "theta0.pt", "0" * 64)


def test_train_mode_keeps_batchnorm_in_eval(model):
    set_train_mode(model)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns)
    assert model.classifier[0].training
    before = {k: v.clone() for k, v in model.state_dict().items() if "running" in k or "num_batches" in k}
    with torch.no_grad():
        model(torch.rand(2, 3, 32, 32))
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_augment_is_the_keyed_symmetry():
    x = torch.arange(3 * 5 * 5, dtype=torch.uint8).reshape(3, 5, 5)
    seen = set()
    for name in ["ISIC_0000001", "ISIC_0000002", "ISIC_0000003", "ISIC_0000004"]:
        for epoch in range(8):
            g = derive_seed(7, "augment", name, epoch)
            k, flip = g % 4, (g // 4) % 2
            ref = torch.rot90(x.flip(2) if flip else x, k, dims=(1, 2))
            out = augment(x, name, 7, epoch)
            assert out.dtype == torch.uint8 and torch.equal(out, ref)
            seen.add((k, flip))
    assert len(seen) > 4
    assert torch.equal(x, torch.arange(3 * 5 * 5, dtype=torch.uint8).reshape(3, 5, 5))


def test_tensor_sha256_matches_m11_definition():
    d = {"b": torch.tensor([1.0, 2.0], dtype=torch.float32), "a": torch.arange(6, dtype=torch.int64).reshape(2, 3)}
    h = hashlib.sha256()
    for name in ["a", "b"]:
        t = d[name]
        h.update(name.encode() + b"\0" + str(t.dtype).removeprefix("torch.").encode() + b"\0"
                 + ",".join(map(str, t.shape)).encode() + b"\0" + t.contiguous().numpy().tobytes())
    assert tensor_sha256(d) == h.hexdigest()
    assert tensor_sha256({"a": d["a"].T}) == tensor_sha256({"a": d["a"].T.contiguous()})
