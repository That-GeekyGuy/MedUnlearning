"""Image fingerprints: file sha256, 64-bit pHash, 64x64 grayscale pixels, NCC.

Purpose: fingerprint JPEGs in parallel for exact-duplicate removal and near-duplicate detection.
Inputs: JPEG paths (stem = image_name); worker count.
Outputs: DataFrame (image_name, sha256 hex, phash 16-char hex); 64x64 float64 pixels; NCC of two pixel arrays.
Claims: all (duplicate removal and leakage-safe placement units feed every claim).
Spec: M1.4, M1.5, M1.6
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image


def _decode(path: Path) -> Image.Image:
    """M1.4 step 1: open with Pillow, no draft mode, RGB, EXIF orientation not applied."""
    return Image.open(path).convert("RGB")


def _one(path: Path) -> tuple[str, str, str]:
    path = Path(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    ph = imagehash.phash(_decode(path), hash_size=8, highfreq_factor=4)  # M1.6 step 1, whole image
    return path.stem, sha, str(ph)


def fingerprint(paths: list[Path], workers: int) -> pd.DataFrame:
    paths = list(paths)
    if workers <= 1:
        rows = [_one(p) for p in paths]
    else:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_one, paths, chunksize=16))
    return pd.DataFrame(rows, columns=["image_name", "sha256", "phash"])


def pixels64(path: Path) -> np.ndarray:
    """M1.6 step 3 pixels: M1.4 steps 1-2 (centre square), Lanczos to 64x64, luma, float64."""
    im = _decode(path)
    w, h = im.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    im = im.resize((64, 64), Image.Resampling.LANCZOS, reducing_gap=None).convert("L")
    return np.asarray(im, dtype=np.float64)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    da, db = a - a.mean(), b - b.mean()
    sa, sb = float((da * da).sum()), float((db * db).sum())
    if sa == 0.0 or sb == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float((da * db).sum() / np.sqrt(sa * sb))
