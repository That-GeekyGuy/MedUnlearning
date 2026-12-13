"""Splits, hospitals, shards, slices and the partition manifest.

Purpose: place whole placement units into train_pool/val/test, 6 hospitals (IID or Dirichlet non-IID), shards and 5 slices.
Inputs: a per-unit table from `unit_table` (index unit_id; columns patients, images, n_images, n_pos, has_malignant, stratum), a base seed.
Outputs: dicts of unit ids per split/hospital, a list of shards (image names per slice), and the manifest JSON with partition_sha256.
Claims: all (a unit never straddles splits, hospitals, shards or slices, so revocation is exact).
Spec: M2.1-M2.7
"""
import hashlib
import json
import math
from collections import Counter

import numpy as np
import pandas as pd

from mu.results import write_result
from mu.seeding import derive_seed

SPLIT = (0.7, 0.1, 0.2)
SPLIT_NAMES = ("train_pool", "val", "test")
AGE_EDGES = ((35, "00-34"), (50, "35-49"), (65, "50-64"))


def age_band(age) -> str:
    if pd.isna(age):
        return "unknown"
    for edge, name in AGE_EDGES:
        if age < edge:
            return name
    return "65+"


def unit_table(images: pd.DataFrame, unit_of: pd.Series) -> pd.DataFrame:
    """Per-unit table. `images` has image_name, patient_id, target, anatom_site_general_challenge, age_approx
    (as load_labels gives it); `unit_of` maps image_name -> unit_id (build_units). Stratum = most frequent
    "site|band" over the unit's images, ties to the pair that sorts first (M2.4)."""
    df = images.assign(unit_id=images["image_name"].map(unit_of))
    if df["unit_id"].isna().any():
        raise ValueError("images without a unit_id")
    site = df["anatom_site_general_challenge"].fillna("unknown").astype(str)
    df["_key"] = site + "|" + df["age_approx"].map(age_band)
    rows = {}
    for uid, g in df.groupby("unit_id"):
        counts = Counter(g["_key"])
        best = min(counts, key=lambda k: (-counts[k], k))
        n_pos = int((g["target"] == 1).sum())
        rows[uid] = dict(patients=sorted(g["patient_id"].unique()), images=sorted(g["image_name"]),
                         n_images=len(g), n_pos=n_pos, has_malignant=n_pos > 0, stratum=best)
    return pd.DataFrame.from_dict(rows, orient="index").sort_index().rename_axis("unit_id")


def _perm(ids, rng):
    ids = sorted(ids)
    return [ids[i] for i in rng.permutation(len(ids))]


def _deficit(order, n_images, p):
    """M2.1: whole units into bins by largest image deficit. Returns list of bin indices."""
    a = [0.0] * len(p)
    total = 0
    out = []
    for u in order:
        n = int(n_images[u])
        d = [p[b] * (total + n) - a[b] for b in range(len(p))]
        b = int(np.argmax(d))  # first max = lowest index
        a[b] += n
        total += n
        out.append(b)
    return out


def subsample_units(units: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """M2.2 (debug runs only): whole units in seeded order until the image count first reaches n."""
    order = _perm(units.index, np.random.default_rng(derive_seed(seed, "subsample")))
    keep, got = [], 0
    for u in order:
        if got >= n:
            break
        keep.append(u)
        got += int(units.at[u, "n_images"])
    return units.loc[sorted(keep)]


def split_units(units: pd.DataFrame, seed: int, fractions=SPLIT) -> dict[str, list[str]]:
    """M2.3 (amended by controller Ruling 9): balance images AND malignant images per split, whole units.
    Malignant-containing units first, ordered by (-n_pos, seeded rank), each to the split with the largest malignant-image
    deficit; then the other units in seeded order, each to the split with the largest image deficit. The image
    counts of the malignant units already count toward the image state. Ties: lowest index."""
    rng = np.random.default_rng(derive_seed(seed, "split"))
    p = list(fractions)
    out = {k: [] for k in SPLIT_NAMES}
    a, tot, pos, tot_pos = [0] * len(p), 0, [0] * len(p), 0
    for flag in (True, False):
        ids = _perm(units.index[units["has_malignant"] == flag], rng)
        if flag:
            rank = {u: i for i, u in enumerate(ids)}
            ids = sorted(ids, key=lambda u: (-int(units.at[u, "n_pos"]), rank[u]))
        for u in ids:
            n, k = int(units.at[u, "n_images"]), int(units.at[u, "n_pos"])
            if flag:
                d = [p[b] * (tot_pos + k) - pos[b] for b in range(len(p))]
            else:
                d = [p[b] * (tot + n) - a[b] for b in range(len(p))]
            b = int(np.argmax(d))
            a[b] += n
            tot += n
            pos[b] += k
            tot_pos += k
            out[SPLIT_NAMES[b]].append(u)
    return {k: sorted(v) for k, v in out.items()}


def assign_hospitals_with_attempt(units: pd.DataFrame, mode: str, seed: int, n: int = 6, alpha: float = 0.5,
                                  min_images: int = 1000, max_attempts: int = 100):
    """M2.4. `units` are the train_pool units only. Returns (hospitals, accepted attempt t or None for iid)."""
    names = [f"H{h}" for h in range(n)]
    if mode == "iid":
        rng = np.random.default_rng(derive_seed(seed, "hospitals", "iid"))
        out = {h: [] for h in names}
        for flag in (False, True):
            order = _perm(units.index[units["has_malignant"] == flag], rng)
            for u, b in zip(order, _deficit(order, units["n_images"], [1 / n] * n)):
                out[names[b]].append(u)
        return {h: sorted(v) for h, v in out.items()}, None
    if mode != "non_iid":
        raise ValueError(f"mode must be 'iid' or 'non_iid', got {mode!r}")
    for t in range(max_attempts):
        rng = np.random.default_rng(derive_seed(seed, "hospitals", "non_iid", t))
        out = {h: [] for h in names}
        for key in sorted(units["stratum"].unique()):
            p = rng.dirichlet([alpha] * n)
            order = _perm(units.index[units["stratum"] == key], rng)
            for u, b in zip(order, _deficit(order, units["n_images"], p)):
                out[names[b]].append(u)
        if all(units.loc[v, "n_images"].sum() >= min_images for v in out.values()):
            return {h: sorted(v) for h, v in out.items()}, t
    raise RuntimeError(f"non-IID hospitals: {max_attempts} attempts left a hospital under {min_images} images")


def assign_hospitals(units: pd.DataFrame, mode: str, seed: int, n: int = 6, alpha: float = 0.5,
                     min_images: int = 1000) -> dict[str, list[str]]:
    return assign_hospitals_with_attempt(units, mode, seed, n, alpha, min_images)[0]


def pack_shards_with_overflow(units: pd.DataFrame, hospitals: dict[str, list[str]], seed: int, size: int = 1000,
                              slack: float = 1.02, n_slices: int = 5):
    """M2.5-M2.6. Returns (shards in shard order, overflow records). Shard = {"id", "hospital", "slices"}."""
    shards, overflow = [], []
    for h, name in enumerate(sorted(hospitals, key=lambda s: int(s[1:]))):
        ids = list(hospitals[name])
        n_h = int(units.loc[ids, "n_images"].sum()) if ids else 0
        if n_h == 0:
            continue
        k = math.ceil(n_h / size)
        cap = math.floor(slack * n_h / k)
        rng = np.random.default_rng(derive_seed(seed, "pack", name))
        rank = {u: i for i, u in enumerate(_perm(ids, rng))}
        order = sorted(ids, key=lambda u: (-int(units.at[u, "n_pos"]), -int(units.at[u, "n_images"]), rank[u]))
        n_img, n_pos, members = [0] * k, [0] * k, [[] for _ in range(k)]
        for u in order:
            ni, npos = int(units.at[u, "n_images"]), int(units.at[u, "n_pos"])
            room = [s for s in range(k) if n_img[s] + ni <= cap]
            if room:
                s = min(room, key=lambda s: (n_pos[s], n_img[s], s))
            else:
                s = min(range(k), key=lambda s: (n_img[s], s))
                overflow.append({"unit": u, "shard": f"{name}_S{s}", "cap": cap, "images": n_img[s] + ni})
            n_img[s] += ni
            n_pos[s] += npos
            members[s].append(u)
        for s in range(k):
            sl_img, sl_pos, sl = [0] * n_slices, [0] * n_slices, [[] for _ in range(n_slices)]
            for u in members[s]:  # members are already in the M2.5 unit order
                ni, npos = int(units.at[u, "n_images"]), int(units.at[u, "n_pos"])
                key = (lambda i: (sl_pos[i], sl_img[i], i)) if npos > 0 else (lambda i: (sl_img[i], sl_pos[i], i))
                i = min(range(n_slices), key=key)
                sl_img[i] += ni
                sl_pos[i] += npos
                sl[i].extend(units.at[u, "images"])
            shards.append({"id": f"{name}_S{s}", "hospital": name, "slices": [sorted(x) for x in sl]})
    return shards, overflow


def pack_shards(units: pd.DataFrame, hospitals: dict[str, list[str]], seed: int, size: int = 1000,
                slack: float = 1.02, n_slices: int = 5) -> list[dict]:
    return pack_shards_with_overflow(units, hospitals, seed, size, slack, n_slices)[0]


def partition(units: pd.DataFrame, seed: int, mode: str, min_images: int = 1000, size: int = 1000,
              subsample: int | None = None) -> dict:
    """Whole M2 chain. Returns the kwargs `write_manifest`/`build_manifest` need."""
    if subsample is not None:
        units = subsample_units(units, subsample, seed)
    splits = split_units(units, seed)
    hospitals, attempt = assign_hospitals_with_attempt(units.loc[splits["train_pool"]], mode, seed,
                                                       min_images=min_images)
    shards, overflow = pack_shards_with_overflow(units, hospitals, seed, size=size)
    return dict(units=units, splits=splits, hospitals=hospitals, shards=shards, overflow=overflow, seed=seed,
                mode=mode, attempt=attempt, subsample=subsample, size=size)


def build_manifest(units, splits, hospitals, shards, *, seed, mode, attempt=None, subsample=None, overflow=(),
                   size=1000) -> dict:
    """M2.7 manifest without `provenance`, with partition_sha256 over the canonical JSON of everything else."""
    used = sorted(u for v in splits.values() for u in v)
    m = {
        "seed": seed, "mode": mode, "non_iid_attempt": attempt, "subsample": subsample,
        "config": {"split": list(SPLIT), "n_hospitals": len(hospitals), "dirichlet_alpha": 0.5,
                   "shard_size": size, "capacity_slack": 1.02,
                   "n_slices": len(shards[0]["slices"]) if shards else 5},
        "units": {u: {"patients": list(units.at[u, "patients"]), "images": list(units.at[u, "images"]),
                      "n_pos": int(units.at[u, "n_pos"])} for u in used},
        "splits": {k: sorted(v) for k, v in splits.items()},
        "hospitals": {h: sorted(v) for h, v in hospitals.items()},
        "shards": shards,
        "overflow": list(overflow),
    }
    canon = json.dumps(m, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    m["partition_sha256"] = hashlib.sha256(canon.encode("ascii")).hexdigest()
    return m


def write_manifest(path, units, splits, hospitals, shards, provenance, **kw):
    """Atomic write through write_result (refuses incomplete provenance)."""
    return write_result(path, build_manifest(units, splits, hospitals, shards, **kw), provenance)
