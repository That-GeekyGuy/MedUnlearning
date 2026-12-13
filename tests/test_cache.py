"""Tests for the 256 px image cache.

Purpose: check cache shape/dtype, agreement with a fresh M1.4 decode, resumable builds, and the CLI's dedup selection.
Inputs: synthetic JPEGs generated in the tests (no real data).
Outputs: pass/fail.
Claims: all (every training and evaluation path reads this cache).
Spec: M1.4, M1.7
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mu.data.cache import build_cache, cache_sha256, decode_square, kept_paths, open_cache, verify_cache


def _make(tmp_path, n=10, size=64):
    paths = []
    for i in range(n):
        rng = np.random.default_rng(i)
        w, h = (90 + 7 * i, 70 + 3 * i)  # non-square, varied
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(tmp_path / f"ISIC_{9 - i:02d}.jpg", quality=95)
        paths.append(tmp_path / f"ISIC_{9 - i:02d}.jpg")
    return paths


def test_shape_dtype_index_sorted(tmp_path):
    paths = _make(tmp_path)
    build_cache(paths, tmp_path / "c", size=32, workers=2, chunk=3)
    arr, idx = open_cache(tmp_path / "c", size=32, verify=False)
    assert arr.shape == (10, 32, 32, 3) and arr.dtype == np.uint8
    assert list(idx) == sorted(p.stem for p in paths) and list(idx.values()) == list(range(10))


def test_row_equals_fresh_decode(tmp_path):
    paths = _make(tmp_path)
    build_cache(paths, tmp_path / "c", size=32, workers=2, chunk=4)
    arr, idx = open_cache(tmp_path / "c", size=32, verify=False)
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        ref = np.asarray(im.crop((l, t, l + s, t + s)).resize((32, 32), Image.Resampling.LANCZOS, reducing_gap=None))
        assert np.array_equal(arr[idx[p.stem]], ref)
        assert np.array_equal(arr[idx[p.stem]], decode_square(p, 32))


def test_interrupted_build_resumes_to_same_bytes(tmp_path):
    paths = _make(tmp_path)
    build_cache(paths, tmp_path / "full", size=32, workers=2, chunk=2)
    build_cache(paths, tmp_path / "half", size=32, workers=2, chunk=2, stop_after_chunks=2)
    assert not (tmp_path / "half" / "COMPLETE_32").exists()
    build_cache(paths, tmp_path / "half", size=32, workers=2, chunk=2)
    assert (tmp_path / "half" / "COMPLETE_32").exists()
    assert cache_sha256(tmp_path / "half", 32) == cache_sha256(tmp_path / "full", 32)
    a, _ = open_cache(tmp_path / "half", size=32, verify=False)
    b, _ = open_cache(tmp_path / "full", size=32, verify=False)
    assert np.array_equal(a, b)


def test_open_incomplete_cache_refused(tmp_path):
    build_cache(_make(tmp_path), tmp_path / "c", size=32, workers=1, chunk=2, stop_after_chunks=1)
    with pytest.raises(ValueError):
        open_cache(tmp_path / "c", size=32, verify=False)


def test_kept_paths_drops_exact_duplicates_first_name_wins(tmp_path):
    im = Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8))
    for n in ["ISIC_b", "ISIC_a"]:
        im.save(tmp_path / f"{n}.jpg", quality=95)
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (40, 50, 3), dtype=np.uint8)).save(tmp_path / "ISIC_c.jpg")
    names = pd.DataFrame({"image_name": ["ISIC_c", "ISIC_b", "ISIC_a"]})
    kept = kept_paths(names, tmp_path, workers=2)
    assert [p.stem for p in kept] == ["ISIC_a", "ISIC_c"]


def test_other_size_does_not_reuse_markers(tmp_path):
    paths = _make(tmp_path)
    build_cache(paths, tmp_path / "c", size=32, workers=1, chunk=4)
    build_cache(paths, tmp_path / "c", size=16, workers=1, chunk=4)
    a, _ = open_cache(tmp_path / "c", size=16, verify=False)
    assert a.shape == (10, 16, 16, 3) and a.any()


def test_truncated_or_empty_array_is_recreated(tmp_path):
    paths = _make(tmp_path)
    build_cache(paths, tmp_path / "c", size=32, workers=1, chunk=4, stop_after_chunks=1)
    (tmp_path / "c" / "images_32.u8").write_bytes(b"")
    build_cache(paths, tmp_path / "c", size=32, workers=1, chunk=4)
    ref = build_cache(paths, tmp_path / "ref", size=32, workers=1, chunk=4)
    assert cache_sha256(tmp_path / "c", 32) == cache_sha256(tmp_path / "ref", 32)


def test_verify_cache_detects_corruption(tmp_path):
    build_cache(_make(tmp_path), tmp_path / "c", size=32, workers=1, chunk=4)
    man = tmp_path / "MANIFEST.sha256"
    man.write_text(f"{cache_sha256(tmp_path / 'c', 32)}  images_32.u8\n")
    verify_cache(tmp_path / "c", man, 32)
    open_cache(tmp_path / "c", size=32, manifest=man)
    f = tmp_path / "c" / "images_32.u8"
    b = bytearray(f.read_bytes())
    b[100] ^= 1
    f.write_bytes(bytes(b))
    with pytest.raises(ValueError):
        verify_cache(tmp_path / "c", man, 32)
    with pytest.raises(ValueError):
        open_cache(tmp_path / "c", size=32, manifest=man)
