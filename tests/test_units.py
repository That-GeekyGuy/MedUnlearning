"""Tests for fingerprints, exact-duplicate removal and placement units.

Purpose: check sha256/pHash fingerprinting, first-name-wins dedup, and NCC-confirmed patient gluing on synthetic images.
Inputs: images generated in the tests with numpy/PIL (no real data).
Outputs: pass/fail.
Claims: all (data hygiene).
Spec: M1.5, M1.6
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mu.data.fingerprint import fingerprint, ncc, pixels64
from mu.data.units import build_units, candidate_pairs, drop_exact_duplicates, exact_duplicate_glue, placement_units


def _img(seed, size=(120, 90)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize(size, Image.Resampling.BICUBIC)


def test_fingerprint_and_exact_duplicates(tmp_path):
    im = _img(1)
    for n in ["ISIC_b", "ISIC_a"]:
        im.save(tmp_path / f"{n}.jpg", quality=95)
    _img(2).save(tmp_path / "ISIC_c.jpg", quality=95)
    paths = [tmp_path / f"ISIC_{n}.jpg" for n in "bac"]
    fp = fingerprint(paths, workers=2)
    assert list(fp["image_name"]) == ["ISIC_b", "ISIC_a", "ISIC_c"]
    assert fp["sha256"][0] == fp["sha256"][1] != fp["sha256"][2]
    assert fp["phash"].str.len().eq(16).all()
    kept = drop_exact_duplicates(fp)
    assert list(kept["image_name"]) == ["ISIC_a", "ISIC_c"]


def test_exact_duplicate_conflicting_target_raises():
    df = pd.DataFrame({"image_name": ["a", "b"], "sha256": ["x", "x"], "patient_id": ["p", "q"], "target": [0, 1]})
    with pytest.raises(ValueError):
        drop_exact_duplicates(df)


def test_exact_duplicate_across_patients_glues():
    df = pd.DataFrame({"image_name": ["a", "b", "c"], "sha256": ["x", "x", "y"], "patient_id": ["P2", "P1", "P3"],
                       "target": [0, 0, 0], "phash": ["0" * 16, "0" * 16, "f" * 16]})
    glue = exact_duplicate_glue(df)
    units = placement_units(drop_exact_duplicates(df), lambda n: np.zeros((64, 64)), glue=glue)
    assert units["a"] == "P1" or "a" not in units  # 'a' kept (first name), patient P2 glued to P1
    assert units["a"] == "P1" and units["c"] == "P3"


def _frame(rows):
    return pd.DataFrame(rows, columns=["image_name", "patient_id", "phash"])


def _px(ncc_target):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(64, 64))
    noise = rng.normal(size=(64, 64))
    # corr(base, base + k*noise) = 1/sqrt(1+k^2)
    k = np.sqrt(1 / ncc_target**2 - 1)
    return base, base + k * noise


def test_units_glue_whole_patients_when_ncc_confirms():
    a, b = _px(0.99)
    assert 0.985 < ncc(a, b) < 0.995
    pix = {"i1": a, "i2": b, "i3": np.random.default_rng(5).normal(size=(64, 64)),
           "i4": np.random.default_rng(6).normal(size=(64, 64)), "i5": np.random.default_rng(7).normal(size=(64, 64))}
    df = _frame([("i1", "PB", "0" * 16), ("i2", "PA", "0" * 16),   # near-duplicate across patients
                 ("i3", "PA", "f" * 16), ("i4", "PB", "ff00" + "0" * 12), ("i5", "PC", "0f0f" + "0" * 12)])
    u = placement_units(df, pix.__getitem__)
    assert u["i1"] == u["i2"] == u["i3"] == u["i4"] == "PA"
    assert u["i5"] == "PC"


def test_units_not_glued_when_ncc_low():
    a, b = _px(0.90)
    df = _frame([("i1", "PB", "0" * 16), ("i2", "PA", "0" * 16)])
    u = placement_units(df, {"i1": a, "i2": b}.__getitem__)
    assert u["i1"] == "PB" and u["i2"] == "PA"
    pairs = candidate_pairs(df, {"i1": a, "i2": b}.__getitem__)
    assert len(pairs) == 1 and not pairs["confirmed"].iloc[0] and pairs["hamming"].iloc[0] == 0


def test_same_patient_pairs_make_no_links_and_no_ncc_calls():
    df = _frame([("i1", "PA", "0" * 16), ("i2", "PA", "0" * 16), ("i3", "PB", "f" * 16)])
    calls = []
    u = placement_units(df, lambda n: calls.append(n) or np.zeros((64, 64)))
    assert calls == [] and dict(u) == {"i1": "PA", "i2": "PA", "i3": "PB"}


def test_hamming_boundary():
    a, _ = _px(0.99)
    df = _frame([("i1", "PA", "0" * 16), ("i2", "PB", "1f" + "0" * 14), ("i3", "PC", "f" * 16)])  # d=5, far
    pairs = candidate_pairs(df, lambda n: a)
    assert len(pairs) == 0
    df = _frame([("i1", "PA", "0" * 16), ("i2", "PB", "0f" + "0" * 14)])  # d=4
    assert len(candidate_pairs(df, lambda n: a)) == 1


def test_deterministic_and_order_independent():
    a, b = _px(0.99)
    pix = {"i1": a, "i2": b, "i3": a}
    rows = [("i1", "PB", "0" * 16), ("i2", "PA", "0" * 16), ("i3", "PC", "0" * 16)]
    u1 = placement_units(_frame(rows), pix.__getitem__)
    u2 = placement_units(_frame(rows[::-1]), pix.__getitem__)
    assert u1.equals(u2) and set(u1) == {"PA"}


def test_pixels64_shape(tmp_path):
    _img(3, (200, 100)).save(tmp_path / "x.jpg")
    p = pixels64(tmp_path / "x.jpg")
    assert p.shape == (64, 64) and p.dtype == np.float64


def _noisy(base, ncc_target, seed):
    k = np.sqrt(1 / ncc_target**2 - 1)
    return base + k * np.random.default_rng(seed).normal(size=base.shape)


def test_chain_across_three_patients_shuffled_is_one_unit():
    base = np.random.default_rng(0).normal(size=(64, 64))
    # A~B and B~C near-copies, A vs C below threshold
    a = base
    b = _noisy(base, 0.985, 11)
    c = _noisy(b, 0.985, 12)
    assert ncc(a, b) >= 0.98 and ncc(b, c) >= 0.98 and ncc(a, c) < 0.98
    pix = {"i1": a, "i2": b, "i3": c}
    rows = [("i1", "P3", "0" * 16), ("i2", "P1", "0" * 16), ("i3", "P2", "0" * 16)]
    for order in (rows, rows[::-1], [rows[1], rows[2], rows[0]]):
        u = placement_units(_frame(order), pix.__getitem__)
        assert set(u) == {"P1"} and len(u) == 3


def test_build_units_exact_glue_chained_with_ncc_link():
    base = np.random.default_rng(0).normal(size=(64, 64))
    near = _noisy(base, 0.99, 3)
    rnd = lambda s: np.random.default_rng(s).normal(size=(64, 64))
    px = {"a": base, "b": base, "c": near, "d": rnd(9), "e": rnd(10)}
    # a (P3) and b (P2) are byte-identical, a is kept and b dropped; c (P1) is a near-duplicate of a.
    # e is P2's only remaining image: it joins the unit only through the exact-duplicate glue.
    raw = pd.DataFrame({"image_name": ["a", "b", "c", "d", "e"], "patient_id": ["P3", "P2", "P1", "P4", "P2"],
                        "sha256": ["x", "x", "y", "z", "w"], "target": [0] * 5,
                        "phash": ["0" * 16, "0" * 16, "0" * 16, "f" * 16, "0f0f" + "0" * 12]})
    kept, units, pairs = build_units(raw, px.__getitem__)
    assert list(kept["image_name"]) == ["a", "c", "d", "e"]
    assert units["a"] == units["c"] == units["e"] == "P1" and units["d"] == "P4"
    assert len(pairs) == 1 and bool(pairs["linked"].iloc[0])


def test_ncc_threshold_inclusive_and_zero_variance():
    a, b = _px(0.99)
    n = ncc(a, b)
    df = _frame([("i1", "PA", "0" * 16), ("i2", "PB", "0" * 16)])
    assert placement_units(df, {"i1": a, "i2": b}.__getitem__, ncc_threshold=n).nunique() == 1
    assert placement_units(df, {"i1": a, "i2": b}.__getitem__, ncc_threshold=np.nextafter(n, 2)).nunique() == 2
    z = np.full((64, 64), 7.0)
    assert ncc(z, z.copy()) == 1.0
    assert ncc(z, np.full((64, 64), 8.0)) == 0.0


def test_pixels64_uses_centre_square_only(tmp_path):
    rng = np.random.default_rng(4)
    arr = rng.integers(0, 256, (100, 200, 3), dtype=np.uint8)  # H=100, W=200 -> centre square x in [50,150)
    outside = arr.copy(); outside[:, :40] = 0; outside[:, 160:] = 255
    inside = arr.copy(); inside[40:60, 90:110] = 0
    for n, x in [("arr", arr), ("out", outside), ("in", inside)]:
        Image.fromarray(x).save(tmp_path / f"{n}.png")
    p0 = pixels64(tmp_path / "arr.png")
    assert np.array_equal(p0, pixels64(tmp_path / "out.png"))
    assert not np.array_equal(p0, pixels64(tmp_path / "in.png"))
