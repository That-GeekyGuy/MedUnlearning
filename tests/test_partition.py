"""Tests for splits, hospitals, shards, slices and the manifest.

Purpose: check that whole units are never split, fractions/rates/caps hold, seeds reproduce, non-IID differs from IID.
Inputs: synthetic frames generated in the tests (no real patient rows).
Outputs: pass/fail.
Claims: all (a unit never straddles splits, hospitals, shards or slices).
Spec: M2.1-M2.7
"""
import json

import numpy as np
import pandas as pd
import pytest

from mu.data.partition import (age_band, assign_hospitals, assign_hospitals_with_attempt, build_manifest, pack_shards,
                               pack_shards_with_overflow, partition, split_units, subsample_units, unit_table,
                               write_manifest)
from mu.provenance import collect
from mu.seeding import derive_seed

SITES = ["torso", "head/neck", "lower extremity", "upper extremity", np.nan]


def _frame(n_units=6000, seed=7):
    """Units of 1-6 images; every 8th unit glues 2-3 patients; ~6% of units hold a malignant image."""
    rng = np.random.default_rng(seed)
    rows, unit_of = [], {}
    for u in range(n_units):
        uid = f"U{u:05d}"
        n_pat = 1 + (u % 8 == 0) + (u % 24 == 0)
        mal = rng.random() < 0.06
        site, age = SITES[rng.integers(5)], [20, 40, 55, 70, np.nan][rng.integers(5)]
        for i in range(int(rng.integers(1, 7))):
            name = f"I{u:05d}_{i}"
            rows.append(dict(image_name=name, patient_id=f"P{u:05d}_{i % n_pat}", target=int(mal and i == 0),
                             anatom_site_general_challenge=site, age_approx=age))
            unit_of[name] = uid
    df = pd.DataFrame(rows)
    return df, pd.Series(unit_of, name="unit_id")


@pytest.fixture(scope="module")
def world():
    df, unit_of = _frame()
    return df, unit_of, unit_table(df, unit_of)


def _flat(d):
    return [u for v in d.values() for u in v]


def test_derive_seed_is_stable_and_label_sensitive():
    assert derive_seed(0, "split") == derive_seed(0, "split")
    assert derive_seed(0, "split") != derive_seed(1, "split")
    assert derive_seed(0, "a", "b") != derive_seed(0, "ab")
    assert 0 <= derive_seed(0, "x") < 2**63


def test_age_band_edges():
    assert [age_band(a) for a in (0, 34, 35, 49, 50, 64, 65, 90, np.nan)] == \
        ["00-34", "00-34", "35-49", "35-49", "50-64", "50-64", "65+", "65+", "unknown"]


def test_unit_table(world):
    df, unit_of, units = world
    assert units["n_images"].sum() == len(df)
    assert units["n_pos"].sum() == df["target"].sum()
    assert (units["has_malignant"] == (units["n_pos"] > 0)).all()
    assert any(len(p) > 1 for p in units["patients"])


def test_split_partitions_units_with_image_and_malignant_image_balance(world):
    _, _, units = world
    s = split_units(units, seed=0)
    assert sorted(_flat(s)) == sorted(units.index)  # every unit in exactly one split
    total = units["n_images"].sum()
    for name, frac in zip(["train_pool", "val", "test"], (0.7, 0.1, 0.2)):
        assert abs(units.loc[s[name], "n_images"].sum() / total - frac) < 0.01
    for name, frac in zip(["train_pool", "val", "test"], (0.7, 0.1, 0.2)):  # Ruling 9
        assert abs(units.loc[s[name], "n_pos"].sum() / units["n_pos"].sum() - frac) < 0.01
    assert split_units(units, seed=0) == s
    assert split_units(units, seed=1) != s


def test_hospitals_cover_train_pool_once(world):
    _, _, units = world
    tp = units.loc[split_units(units, 0)["train_pool"]]
    for mode in ("iid", "non_iid"):
        h = assign_hospitals(tp, mode=mode, seed=0)
        assert list(h) == [f"H{i}" for i in range(6)]
        assert sorted(_flat(h)) == sorted(tp.index)
        assert all(units.loc[v, "n_images"].sum() >= 1000 for v in h.values())
    iid, non = assign_hospitals(tp, "iid", seed=0), assign_hospitals(tp, "non_iid", seed=0)
    assert iid != non
    sizes = lambda h: [units.loc[v, "n_images"].sum() for v in h.values()]
    assert np.std(sizes(non)) > np.std(sizes(iid))  # non-IID is visibly lumpier
    with pytest.raises(ValueError):
        assign_hospitals(tp, "bogus", seed=0)


def test_non_iid_retries_and_errors():
    units = pd.DataFrame({"n_images": [1] * 12, "has_malignant": False, "stratum": "a|b"},
                         index=[f"U{i}" for i in range(12)])
    with pytest.raises(RuntimeError):
        assign_hospitals_with_attempt(units, "non_iid", seed=0, min_images=1000, max_attempts=3)
    _, t = assign_hospitals_with_attempt(units, "non_iid", seed=0, min_images=1)
    assert isinstance(t, int)


@pytest.mark.parametrize("mode", ["iid", "non_iid"])
def test_shards_caps_and_unit_integrity(world, mode):
    df, unit_of, units = world
    p = partition(units, seed=0, mode=mode)
    shards = p["shards"]
    assert p["overflow"] == []
    assert all(sum(map(len, s["slices"])) <= 1020 for s in shards)
    assert all(len(s["slices"]) == 5 for s in shards)
    # every train_pool image sits in exactly one slice of exactly one shard; val/test images are never sharded
    placed = [i for s in shards for sl in s["slices"] for i in sl]
    assert len(placed) == len(set(placed))
    tp_images = {i for u in p["splits"]["train_pool"] for i in units.at[u, "images"]}
    assert set(placed) == tp_images
    assert all(sl == sorted(sl) for s in shards for sl in s["slices"])
    # Review Focus 4: patients and glued units are wholly in one split, hospital, shard and slice
    where = {}
    for s in shards:
        for k, sl in enumerate(s["slices"]):
            for i in sl:
                where[i] = (s["hospital"], s["id"], k)
    split_of = {i: name for name, us in p["splits"].items() for u in us for i in units.at[u, "images"]}
    for u, row in units.iterrows():
        assert len({split_of[i] for i in row["images"]}) == 1
        if split_of[row["images"][0]] == "train_pool":
            assert len({where[i] for i in row["images"]}) == 1
    pat = df.groupby("patient_id")["image_name"].apply(list)
    for imgs in pat:
        if imgs[0] in where:
            assert len({where[i] for i in imgs}) == 1
    glued = [u for u, r in units.iterrows() if len(r["patients"]) > 1 and split_of[r["images"][0]] == "train_pool"]
    assert glued


def test_pack_balances_positives_and_overflow_is_recorded():
    units = pd.DataFrame({"n_images": [60, 60, 60, 10, 10], "n_pos": [1, 1, 0, 0, 0],
                          "images": [[f"{u}_{i}" for i in range(n)] for u, n in zip("abcde", [60, 60, 60, 10, 10])]},
                         index=list("abcde"))
    shards = pack_shards(units, {"H0": list("abcde")}, seed=0, size=100)  # 200 images -> 2 shards, cap 102
    pos = [sum(1 for sl in s["slices"] for i in sl if i[0] in "ab") for s in shards]
    assert len(shards) == 2 and sorted(pos) == [60, 60]
    _, over = pack_shards_with_overflow(units.loc[["a", "b", "c"]], {"H0": ["a", "b", "c"]}, seed=0, size=90)
    assert len(over) == 1 and over[0]["cap"] == 91  # 180 images, 2 shards of cap 91: the third 60-image unit has no room


def test_slices_balance_positives_within_shard():
    units = pd.DataFrame({"n_images": [5] * 10, "n_pos": [1] * 5 + [0] * 5,
                          "images": [[f"u{u}_{i}" for i in range(5)] for u in range(10)]},
                         index=[f"u{u}" for u in range(10)])
    (shard,) = pack_shards(units, {"H0": list(units.index)}, seed=0, size=1000)
    assert [sum(1 for i in sl if int(i[1:].split("_")[0]) < 5) for sl in shard["slices"]] == [5] * 5
    assert [len(sl) for sl in shard["slices"]] == [10] * 5


def test_same_seed_same_manifest_and_modes_differ(world):
    _, _, units = world
    a = build_manifest(**partition(units, 0, "iid"))
    b = build_manifest(**partition(units, 0, "iid"))
    c = build_manifest(**partition(units, 0, "non_iid"))
    d = build_manifest(**partition(units, 1, "iid"))
    assert a["partition_sha256"] == b["partition_sha256"]
    assert len({a["partition_sha256"], c["partition_sha256"], d["partition_sha256"]}) == 3
    assert c["non_iid_attempt"] is not None and a["non_iid_attempt"] is None


def test_subsample_keeps_whole_units(world):
    _, _, units = world
    sub = subsample_units(units, 500, seed=0)
    n = sub["n_images"].sum()
    assert n >= 500 and n - sub["n_images"].min() < 500 + 6
    assert set(sub.index) <= set(units.index)
    assert subsample_units(units, 500, seed=0).index.equals(sub.index)


def test_write_manifest_goes_through_write_result(world, tmp_path):
    _, _, units = world
    p = partition(units, 0, "iid")
    prov = collect(["B1"], {"a": 1}, "d" * 64, [0], "cmd")
    out = write_manifest(tmp_path / "m.json", provenance=prov, **p)
    m = json.loads(out.read_text())
    assert m["provenance"]["claims"] == ["B1"]
    body = {k: v for k, v in m.items() if k not in ("partition_sha256", "provenance")}
    import hashlib
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canon.encode()).hexdigest() == m["partition_sha256"]
    with pytest.raises(ValueError):
        write_manifest(tmp_path / "bad.json", provenance={"commit": "x"}, **p)
    assert not (tmp_path / "bad.json").exists()


def test_split_balances_malignant_images_with_heavy_units():
    """Few units, some with many positive images: share of malignant images still near target."""
    rng = np.random.default_rng(3)
    n_pos = [int(x) for x in rng.integers(1, 12, 150)] + [0] * 1500
    n_img = [k + int(rng.integers(1, 8)) for k in n_pos[:150]] + [int(x) for x in rng.integers(1, 8, 1500)]
    units = pd.DataFrame({"n_images": n_img, "n_pos": n_pos, "has_malignant": [k > 0 for k in n_pos]},
                         index=[f"U{i:04d}" for i in range(1650)])
    s = split_units(units, seed=0)
    for name, frac in zip(["train_pool", "val", "test"], (0.7, 0.1, 0.2)):
        assert abs(units.loc[s[name], "n_pos"].sum() / units["n_pos"].sum() - frac) < 0.01
        assert abs(units.loc[s[name], "n_images"].sum() / units["n_images"].sum() - frac) < 0.01
