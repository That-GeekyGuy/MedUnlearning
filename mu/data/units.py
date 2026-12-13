"""Exact-duplicate removal and placement units (patients glued by confirmed cross-patient near duplicates).

Purpose: drop byte-identical images and group patients into indivisible placement units.
Inputs: fingerprint frame joined with patient_id (and target); a name -> 64x64 pixels callable.
Outputs: the de-duplicated frame; candidate pairs with Hamming and NCC; unit_id per image_name.
Claims: all (units keep near-duplicate images from straddling splits).
Spec: M1.5, M1.6
"""
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from mu.data.fingerprint import ncc


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Low-level; prefer build_units. Keep the lexicographically first image_name per sha256 (M1.5). Conflicting targets in a group raise."""
    df = df.sort_values("image_name", kind="stable")
    if "target" in df.columns:
        bad = df.groupby("sha256")["target"].nunique()
        if (bad > 1).any():
            raise ValueError(f"exact duplicates with conflicting targets: {list(bad[bad > 1].index[:5])}")
    return df.drop_duplicates("sha256", keep="first").reset_index(drop=True)


def exact_duplicate_glue(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Patient pairs to glue because one sha256 group spans several patients (M1.5). Low-level; prefer build_units. Must be computed BEFORE dropping."""
    pairs = []
    for _, g in df.groupby("sha256"):
        pats = sorted(g["patient_id"].unique())
        pairs += [(pats[0], p) for p in pats[1:]]
    return pairs


def candidate_pairs(df: pd.DataFrame, pixels: Callable[[str], np.ndarray], max_hamming: int = 4,
                    ncc_threshold: float = 0.98) -> pd.DataFrame:
    """Low-level; prefer build_units. All cross-patient pairs with pHash Hamming <= max_hamming, with NCC and a `confirmed` flag (M1.6)."""
    df = df.sort_values("image_name", kind="stable").reset_index(drop=True)
    names = df["image_name"].to_numpy()
    pats = df["patient_id"].to_numpy()
    hashes = np.array([int(h, 16) for h in df["phash"]], dtype=np.uint64)
    cache: dict[str, np.ndarray] = {}
    rows = []
    for i in range(len(df) - 1):
        d = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        for j in (np.nonzero((d <= max_hamming) & (pats[i + 1:] != pats[i]))[0] + i + 1):
            a, b = names[i], names[j]
            pa = cache.setdefault(a, pixels(a))
            pb = cache.setdefault(b, pixels(b))
            n = ncc(pa, pb)
            rows.append((a, b, int(d[j - i - 1]), n, n >= ncc_threshold))
    return pd.DataFrame(rows, columns=["image_a", "image_b", "hamming", "ncc", "confirmed"])


def _units(df: pd.DataFrame, pairs: pd.DataFrame, glue: Iterable[tuple[str, str]]) -> pd.Series:
    patient_of = dict(zip(df["image_name"], df["patient_id"]))
    parent = {p: p for p in df["patient_id"].unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ok = pairs.loc[pairs["confirmed"].astype(bool)]
    links = [(patient_of[a], patient_of[b]) for a, b in zip(ok["image_a"], ok["image_b"])]
    for p, q in list(links) + list(glue):
        parent.setdefault(p, p)  # a glued patient may have lost all its images to dedup
        parent.setdefault(q, q)
        rp, rq = find(p), find(q)
        if rp != rq:
            parent[max(rp, rq)] = min(rp, rq)  # root is always the smallest patient_id
    out = df.sort_values("image_name", kind="stable")
    return pd.Series([find(p) for p in out["patient_id"]], index=pd.Index(out["image_name"], name="image_name"),
                     name="unit_id")


def placement_units(df: pd.DataFrame, pixels: Callable[[str], np.ndarray], max_hamming: int = 4,
                    ncc_threshold: float = 0.98, glue: Iterable[tuple[str, str]] = ()) -> pd.Series:
    """Low-level; prefer build_units. unit_id per image_name; `glue` = exact-duplicate patient pairs, which the
    caller must compute from the frame before dedup (build_units does this in the right order)."""
    return _units(df, candidate_pairs(df, pixels, max_hamming, ncc_threshold), glue)


def build_units(df_raw: pd.DataFrame, pixels: Callable[[str], np.ndarray], max_hamming: int = 4,
                ncc_threshold: float = 0.98) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Whole M1.5-M1.6 sequence on the raw fingerprint frame (image_name, patient_id, sha256, phash[, target]).
    Returns (deduplicated frame, unit_id per kept image_name, candidate pairs with hamming, ncc, linked)."""
    glue = exact_duplicate_glue(df_raw)  # before any drop, so cross-patient evidence is never lost
    kept = drop_exact_duplicates(df_raw)
    pairs = candidate_pairs(kept, pixels, max_hamming, ncc_threshold)
    units = _units(kept, pairs, glue)
    pairs = pairs.assign(linked=pairs["confirmed"])
    return kept, units, pairs
