"""Pipeline CLI: the stages that turn raw ISIC 2020 files into recipe A and recipe B results and the A-vs-B decision.

Purpose: run each stage (fetch-check, fingerprint, partition, cache, features, train, merge, revoke, evaluate, compare) resumably, checking free space before writing, and write every result via write_result.
Inputs: `python -m mu.cli <stage> --config configs/foundations.yaml [--recipe A|B] [--seed N] [--mode iid|non_iid] [--sample N]`; the config (JSON-subset YAML) names the labels csv, JPEG folder, MANIFEST.sha256, cache, features, runs and results folders.
Outputs: result JSONs under paths.results (data/*.json, seed{s}_{mode}/partition.json, seed{s}_{mode}/{A,B}/{train,merge,evaluate,revoke}.json, compare.json); large artifacts (units, manifests, ingredients, merged models, test scores) under paths.runs.
Claims: B1 (A-vs-B decision), S1 and C1 (recipe A revocation against gold, cost); every result of project 1.
Spec: M1.2-M1.7, M2, M4, M5, M6.1-M6.5, M7, M8 (chains them; adds no method)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mu.data.cache import build_cache, cache_sha256, open_cache
from mu.data.fingerprint import fingerprint, pixels64
from mu.data.partition import partition, unit_table, write_manifest
from mu.data.raw import image_path, load_labels
from mu.data.units import build_units, exact_duplicate_glue
from mu.evaluate import metrics, no_worse, paired_bootstrap_pooled, predict
from mu.features import FILE as FEATURE_FILE, extract_features, file_sha256, open_features
from mu.hashing import tensor_sha256
from mu.head import merge_heads, revoke_head, scores, select_lambda
from mu.merge import apply_delta, full_state, merge, running_sum
from mu.model import build_model, from_state
from mu.provenance import _commit, collect
from mu.results import write_result
from mu.revoke import gold, remerge, revoke
from mu.seeding import derive_seed
from mu.train import train_shard

STAGES = ("fetch-check", "fingerprint", "partition", "cache", "features", "train", "merge", "revoke", "evaluate",
          "compare", "pairs-summary")
LINEAR = ("uniform", "weighted", "fisher")
CLAIMS_A = ["B1"]
CLAIMS_REVOKE_A = ["S1", "C1", "B1"]


class Ctx:
    def __init__(self, cfg_path, argv):
        self.cfg = json.loads(Path(cfg_path).read_text())  # the config is written in the JSON subset of YAML
        p = self.cfg["paths"]
        self.runs, self.res = Path(p["runs"]), Path(p["results"])
        self.command = " ".join(["python -m mu.cli"] + list(argv))
        self._cache = self._features = None

    def prov(self, claims, data_sha, seeds):
        return collect(claims, self.cfg, data_sha, seeds, self.command)

    def done(self, path, patient=None):
        """True when `path` exists and was written by this commit and config; stop with an error if it was not."""
        path = Path(path)
        if not path.exists():
            return False
        have = _load_json(path).get("provenance", {})
        want = {"commit": _commit(), "config_sha256": hashlib.sha256(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest()}
        for k in ("commit", "config_sha256"):
            if have.get(k) != want[k]:
                raise SystemExit(f"{path}: written under {k} {have.get(k)}, this run has {want[k]}; "
                                 "use fresh paths.results and paths.runs (or delete the stale files)")
        if patient is not None and _load_json(path).get("patient") != patient:
            raise SystemExit(f"{path}: holds patient {_load_json(path).get('patient')}, this run expects {patient}")
        return True

    def need(self, stage, gb=None):
        """Review Focus 5: refuse to start writing unless the disk holds this stage's estimate plus the reserve."""
        gb = self.cfg["disk_gb"][stage] if gb is None else gb
        want = (gb + self.cfg["disk_gb"].get("reserve", 0)) * 1e9
        free = shutil.disk_usage(self.cfg["paths"]["disk"]).free
        if free < want:
            raise SystemExit(f"{stage}: {free / 1e9:.2f} GB free on {self.cfg['paths']['disk']}, need {want / 1e9:.2f} GB;"
                             " nothing written")

    def manifest_line(self, name):
        lines = Path(self.cfg["paths"]["manifest"]).read_text().splitlines()
        hits = [ln.split()[0] for ln in lines if ln.split()[-1:] == [name]]
        if len(hits) > 1:
            raise SystemExit(f"{name} has {len(hits)} lines in the manifest")
        return hits[0] if hits else None

    def labels(self):
        return load_labels(Path(self.cfg["paths"]["labels"]))

    def cache(self):
        if self._cache is None:
            self._cache = open_cache(Path(self.cfg["paths"]["cache"]), self.cfg["data"]["image_size"], verify=True,
                                     manifest=Path(self.cfg["paths"]["manifest"]))
        return self._cache

    def features(self):
        if self._features is None:
            self._features = open_features(Path(self.cfg["paths"]["features"]), verify=True,
                                           manifest=Path(self.cfg["paths"]["manifest"]))
        return self._features

    def cell(self, seed, mode):
        return f"seed{seed}_{mode}"


# ---------- small helpers ----------

def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def _atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_torch(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_json(path):
    return json.loads(Path(path).read_text())


def _sync(device):
    return torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)


def _manifest(ctx, seed, mode):
    path = ctx.runs / ctx.cell(seed, mode) / "manifest.json"
    if not path.exists():
        raise SystemExit(f"no manifest for {ctx.cell(seed, mode)}: run the partition stage first")
    return _load_json(path)


def _split_images(m, split):
    return sorted(n for u in m["splits"][split] for n in m["units"][u]["images"])


def _kept_names(ctx):
    path = ctx.runs / "units" / "units.csv"
    if not path.exists():
        raise SystemExit("no units.csv: run the fingerprint stage first")
    return pd.read_csv(path)


def _theta0(seed):
    sd = build_model(seed).state_dict()
    return {k: v.detach().cpu() for k, v in sd.items()}, tensor_sha256(sd)


def _ordered(m, ings):
    return [ings[s["id"]] for s in m["shards"]]


def _flat(trainable):
    return torch.cat([v.flatten() for v in trainable.values()])


# ---------- data stages ----------

def stage_fetch_check(ctx, a):
    """M1.2: labels csv equals its MANIFEST line; the JPEG folder holds exactly the csv's image names."""
    ctx.need("fetch-check")
    prov = ctx.prov(["B1"], None, [])
    p = ctx.cfg["paths"]
    sha = _sha_file(p["labels"])
    want = ctx.manifest_line("gt_v2.csv")
    if sha != want:
        raise SystemExit(f"labels sha256 {sha} differs from the manifest {want}")
    df = ctx.labels()
    stems = {q.stem for q in Path(p["jpeg"]).glob("*.jpg")}
    if len(df) != ctx.cfg["data"]["n_images"] or stems != set(df["image_name"]):
        raise SystemExit(f"{len(df)} csv rows, {len(stems)} JPEGs; expected {ctx.cfg['data']['n_images']} matching")
    write_result(ctx.res / "data" / "fetch_check.json",
                 {"labels_sha256": sha, "n_rows": len(df), "n_jpeg": len(stems),
                  "n_patients": int(df["patient_id"].nunique()), "n_malignant": int(df["target"].sum())},
                 {**prov, "data_sha256": sha})


def _pixels_parallel(names, jpeg, workers):
    paths = [image_path(jpeg, n) for n in names]
    if workers <= 1:
        return dict(zip(names, map(pixels64, paths)))
    with ProcessPoolExecutor(workers) as ex:
        return dict(zip(names, ex.map(pixels64, paths, chunksize=8)))


def stage_fingerprint(ctx, a):
    """M1.4-M1.6 on the raw fingerprint frame (build_units: glue before dedup), with counts."""
    out = ctx.res / "data" / "units.json"
    if ctx.done(out):
        return
    ctx.need("fingerprint")
    prov = ctx.prov(["B1"], ctx.manifest_line("gt_v2.csv"), [])
    d, p = ctx.cfg["data"], ctx.cfg["paths"]
    udir = ctx.runs / "units"
    labels = ctx.labels()
    fp_csv = udir / "fingerprints.csv"
    t = time.perf_counter()
    if not fp_csv.exists():
        _atomic_csv(fingerprint([image_path(p["jpeg"], n) for n in sorted(labels["image_name"])], d["workers"]), fp_csv)
    t_fp = time.perf_counter() - t
    raw = pd.read_csv(fp_csv).merge(labels[["image_name", "patient_id", "target"]], on="image_name", how="left")
    if raw["patient_id"].isna().any():
        raise SystemExit("fingerprinted images missing from the labels")
    t = time.perf_counter()
    # pass 1 only collects which images need NCC pixels (same candidate rule), so pass 2 can read them precomputed
    needed = set()
    build_units(raw, lambda n: (needed.add(n), np.zeros((64, 64)))[1], d["max_hamming"], d["ncc_threshold"])
    px = _pixels_parallel(sorted(needed), p["jpeg"], d["workers"])
    kept, units, pairs = build_units(raw, px.__getitem__, d["max_hamming"], d["ncc_threshold"])
    t_units = time.perf_counter() - t
    _atomic_csv(pairs, udir / "pairs.csv")
    _atomic_csv(units.reset_index(), udir / "units.csv")
    groups = raw.groupby("sha256")["image_name"].size()
    per_unit = kept.assign(unit_id=kept["image_name"].map(units)).groupby("unit_id")["patient_id"].nunique()
    payload = {
        "n_raw": len(raw), "n_kept": len(kept), "exact_duplicate_groups": int((groups > 1).sum()),
        "exact_duplicate_images_dropped": len(raw) - len(kept),
        "cross_patient_exact_duplicate_glue_pairs": len(exact_duplicate_glue(raw)),
        "candidate_pairs": len(pairs), "linked_pairs": int(pairs["linked"].sum()),
        "images_needing_ncc_pixels": len(needed), "n_patients": int(kept["patient_id"].nunique()),
        "n_units": int(units.nunique()), "glued_units": int((per_unit > 1).sum()),
        "patients_in_glued_units": int(per_unit[per_unit > 1].sum()),
        "files": {n: _sha_file(udir / n) for n in ("fingerprints.csv", "pairs.csv", "units.csv")},
        "seconds": {"fingerprint": t_fp, "units": t_units},
    }
    write_result(out, payload, prov)


def stage_pairs_summary(ctx, a):
    """Figures of the candidate pairs (n, max NCC, NaN NCC, Hamming 0), read from the server's pairs.csv after its
    sha256 is checked against data/units.json."""
    out = ctx.res / "data" / "pairs_summary.json"
    if ctx.done(out):
        return
    prov = ctx.prov(["B1"], ctx.manifest_line("gt_v2.csv"), [])
    csv = ctx.runs / "units" / "pairs.csv"
    sha, want = _sha_file(csv), _load_json(ctx.res / "data" / "units.json")["files"]["pairs.csv"]
    if sha != want:
        raise SystemExit(f"{csv} sha256 {sha} differs from data/units.json {want}")
    df = pd.read_csv(csv)
    write_result(out, {"pairs_csv_sha256": sha, "n_pairs": len(df),
                       "max_ncc": float(df["ncc"].max()), "n_nan_ncc": int(df["ncc"].isna().sum()),
                       "n_hamming_0": int((df["hamming"] == 0).sum()), "n_confirmed": int(df["confirmed"].sum())}, prov)


def _record_line(ctx, name, sha):
    """First build records the sha256 in the manifest (like the fetch script); later builds must equal it."""
    want = ctx.manifest_line(name)
    if want is None:
        with open(ctx.cfg["paths"]["manifest"], "a") as fh:
            fh.write(f"{sha}  {name}\n")
    elif want != sha:
        raise SystemExit(f"{name} sha256 {sha} differs from the manifest {want}")


def stage_cache(ctx, a):
    """M1.7: the S px cache of the kept images (built or resumed), checked against units.csv and the manifest."""
    d, p = ctx.cfg["data"], ctx.cfg["paths"]
    S, out = d["image_size"], Path(p["cache"])
    prov = ctx.prov(["B1"], None, [])
    names = sorted(_kept_names(ctx)["image_name"])
    t = time.perf_counter()
    if not (out / f"COMPLETE_{S}").exists():
        ctx.need("cache", len(names) * S * S * 3 / 1e9)
        build_cache([image_path(p["jpeg"], n) for n in names], out, S, d["workers"])
    if pd.read_csv(out / "index.csv")["image_name"].tolist() != names:
        raise SystemExit("cache index differs from the kept images of units.csv")
    sha = cache_sha256(out, S)
    _record_line(ctx, f"images_{S}.u8", sha)
    write_result(ctx.res / "data" / "cache.json",
                 {"n": len(names), "size": S, "sha256": sha, "seconds": time.perf_counter() - t},
                 {**prov, "data_sha256": sha})


def stage_features(ctx, a):
    """M8.1: frozen-backbone features of every cached image (built or resumed), checked against the manifest."""
    out = Path(ctx.cfg["paths"]["features"])
    prov = ctx.prov(["B1"], None, [])
    t = time.perf_counter()
    if not (out / "COMPLETE").exists():
        arr, idx = open_cache(Path(ctx.cfg["paths"]["cache"]), ctx.cfg["data"]["image_size"], verify=True,
                              manifest=Path(ctx.cfg["paths"]["manifest"]))
        ctx.need("features", len(idx) * 1280 * 4 / 1e9)
        extract_features((arr, idx), sorted(idx), ctx.cfg["train"]["device"], out=out)
    sha = file_sha256(out)
    _record_line(ctx, FEATURE_FILE, sha)
    F, idx = ctx.features()
    write_result(ctx.res / "data" / "features.json",
                 {"n": len(idx), "dim": int(F.shape[1]), "sha256": sha, "seconds": time.perf_counter() - t},
                 {**prov, "data_sha256": sha})


def stage_partition(ctx, a):
    """M2 for each (seed, mode): manifest under runs/, summary under results/."""
    pc = ctx.cfg["partition"]
    labels = ctx.labels()
    units_csv = _kept_names(ctx)
    unit_of = units_csv.set_index("image_name")["unit_id"]
    images = labels[labels["image_name"].isin(unit_of.index)]
    table = None
    for seed, mode in _cells(ctx, a):
        out = ctx.res / ctx.cell(seed, mode) / "partition.json"
        if ctx.done(out):
            continue
        ctx.need("partition")
        table = unit_table(images, unit_of) if table is None else table
        parts = partition(table, seed, mode, min_images=pc["min_images"], size=pc["shard_size"],
                          subsample=pc["subsample"])
        prov = ctx.prov(["B1"], ctx.manifest_line("gt_v2.csv"), [seed])  # unit start
        mpath = ctx.runs / ctx.cell(seed, mode) / "manifest.json"
        write_manifest(mpath, provenance=prov, **parts)
        m = _load_json(mpath)
        y = dict(zip(labels["image_name"], labels["target"]))

        def count(names):
            return {"images": len(names), "malignant": int(sum(y[n] for n in names))}

        payload = {
            "partition_sha256": m["partition_sha256"], "manifest_file_sha256": _sha_file(mpath), "path": str(mpath),
            "non_iid_attempt": m["non_iid_attempt"], "overflow": len(m["overflow"]), "n_shards": len(m["shards"]),
            "splits": {k: {**count(_split_images(m, k)), "units": len(v),
                           "patients": len({q for u in v for q in m["units"][u]["patients"]})}
                       for k, v in m["splits"].items()},
            "hospitals": {h: {**count(sorted(n for u in v for n in m["units"][u]["images"])),
                              "shards": sum(s["hospital"] == h for s in m["shards"])} for h, v in m["hospitals"].items()},
            "shard_images": {s["id"]: sum(map(len, s["slices"])) for s in m["shards"]},
        }
        write_result(out, payload, prov)


# ---------- recipe stages ----------

def _cells(ctx, a):
    pc = ctx.cfg["partition"]
    seeds = [a.seed] if a.seed is not None else pc["seeds"]
    modes = [a.mode] if a.mode is not None else pc["modes"]
    return [(s, m) for s in seeds for m in modes]


def _recipes(a):
    return [a.recipe] if a.recipe else ["A", "B"]


def _ing_dir(ctx, seed, mode):
    return ctx.runs / ctx.cell(seed, mode) / "A" / "ingredients"


def _save_ing(ing, path):
    _atomic_torch({**ing, "exclude": sorted(ing.get("exclude", ()))}, path)


def _load_ings(ctx, m, seed, mode, checkpoints=True):
    out = {}
    for s in m["shards"]:
        ing = torch.load(_ing_dir(ctx, seed, mode) / f"{s['id']}.pt", map_location="cpu", weights_only=True)
        ing["exclude"] = frozenset(ing["exclude"])
        if not checkpoints:
            ing.pop("checkpoints", None)
        out[s["id"]] = ing
    return out


def _train_a(ctx, seed, mode):
    out = ctx.res / ctx.cell(seed, mode) / "A" / "train.json"
    if ctx.done(out):
        return
    prov_cell = ctx.prov(CLAIMS_A, ctx.manifest_line(f"images_{ctx.cfg['data']['image_size']}.u8"), [seed])
    m, tc = _manifest(ctx, seed, mode), ctx.cfg["train"]
    cache, labels = ctx.cache(), _labels_dict(ctx)
    theta0, t0sha = _theta0(seed)
    dev, sync = tc["device"], _sync(tc["device"])
    data_sha = ctx.manifest_line(f"images_{ctx.cfg['data']['image_size']}.u8")
    for s in m["shards"]:
        side = _ing_dir(ctx, seed, mode) / f"{s['id']}.json"
        if ctx.done(side):  # resume unit: one shard (ingredient saved before its record)
            continue
        ctx.need("train")
        prov = ctx.prov(CLAIMS_A, data_sha, [seed])
        marks = []
        sync()
        t = time.perf_counter()
        ing = train_shard(s, cache, labels, seed, dev, theta0=theta0, epochs=tc["epochs"], batch_size=tc["batch_size"],
                          on_checkpoint=lambda ck: (sync(), marks.append(time.perf_counter())))
        sync()
        t_end = time.perf_counter()
        _save_ing({**ing, "exclude": frozenset(), "version": 0}, side.with_suffix(".pt"))
        write_result(side, {"shard": s["id"], "sha256": ing["sha256"], "n": ing["n"],
                            "seconds": {"total": t_end - t, "slices": marks[-1] - t, "fisher": t_end - marks[-1]}},
                     prov)
    shards = [_load_json(_ing_dir(ctx, seed, mode) / f"{s['id']}.json") for s in m["shards"]]
    for r in shards:
        r.pop("provenance")
    write_result(out, {"theta0_tensor_sha256": t0sha, "partition_sha256": m["partition_sha256"], "shards": shards,
                       "seconds": {"total": sum(r["seconds"]["total"] for r in shards)}},
                 prov_cell)


def _labels_dict(ctx):
    df = ctx.labels()
    return dict(zip(df["image_name"], df["target"].astype(int)))


def _heads_path(ctx, seed, mode):
    return ctx.runs / ctx.cell(seed, mode) / "B" / "heads.pt"


def _load_heads(ctx, seed, mode):
    d = torch.load(_heads_path(ctx, seed, mode), map_location="cpu", weights_only=True)
    for h in d["heads"]:
        h["exclude"] = frozenset(h["exclude"])
    return d["lam"], d["heads"]


def _train_b(ctx, seed, mode):
    out = ctx.res / ctx.cell(seed, mode) / "B" / "train.json"
    if ctx.done(out):
        return
    ctx.need("train")
    prov = ctx.prov(["B1"], ctx.manifest_line(FEATURE_FILE), [seed])
    m, feats, labels = _manifest(ctx, seed, mode), ctx.features(), _labels_dict(ctx)
    t = time.perf_counter()
    sel = select_lambda(m["shards"], feats, labels, _split_images(m, "val"), grid=tuple(ctx.cfg["head"]["grid"]))
    secs = time.perf_counter() - t
    _atomic_torch({"lam": sel["lam"], "heads": [{**h, "exclude": sorted(h["exclude"])} for h in sel["heads"]]},
                  _heads_path(ctx, seed, mode))
    write_result(out, {"lam": sel["lam"], "val_auroc": {repr(k): v for k, v in sel["val_auroc"].items()},
                       "partition_sha256": m["partition_sha256"],
                       "shards": [{"shard": h["shard"], "n": h["n"], "sha256": h["sha256"],
                                   "certificate": h["certificate"]} for h in sel["heads"]],
                       "seconds": {"select_lambda_total": secs}},
                 prov)


def stage_train(ctx, a):
    for seed, mode in _cells(ctx, a):
        for r in _recipes(a):
            (_train_a if r == "A" else _train_b)(ctx, seed, mode)


def _merged_path(ctx, seed, mode, r, method):
    return ctx.runs / ctx.cell(seed, mode) / r / "merged" / f"{method}.pt"


def stage_merge(ctx, a):
    for seed, mode in _cells(ctx, a):
        for r in _recipes(a):
            out = ctx.res / ctx.cell(seed, mode) / r / "merge.json"
            if ctx.done(out):
                continue
            ctx.need("merge")
            data = ctx.manifest_line(f"images_{ctx.cfg['data']['image_size']}.u8" if r == "A" else FEATURE_FILE)
            prov = ctx.prov(CLAIMS_A, data, [seed])
            m = _manifest(ctx, seed, mode)
            if r == "A":
                theta0, _ = _theta0(seed)
                ings = _ordered(m, _load_ings(ctx, m, seed, mode, checkpoints=False))
            else:
                _, ings = _load_heads(ctx, seed, mode)
            rows = {}
            for method in ctx.cfg["merges"]:
                t = time.perf_counter()
                merged = merge(ings, theta0, method) if r == "A" else {"theta": merge_heads(ings, method)}
                secs = time.perf_counter() - t
                _atomic_torch(merged, _merged_path(ctx, seed, mode, r, method))
                rows[method] = {"tensor_sha256": tensor_sha256(merged), "seconds": secs}
            write_result(out, {"merges": rows}, prov)


def _scorer(ctx, r, theta0, test):
    """Test logits of a merged model: A = full network on the cache (M7.1), B = head on the stored features."""
    if r == "A":
        dev = ctx.cfg["train"]["device"]
        return lambda merged: predict(from_state(full_state(theta0, merged)), test, ctx.cache(), dev)
    F, idx = ctx.features()
    Ft = np.asarray(F[np.array([idx[n] for n in test], dtype=np.int64)])
    return lambda theta: scores(theta.numpy(), Ft)


def stage_evaluate(ctx, a):
    labels = ctx.labels()
    y_of, pat_of = dict(zip(labels["image_name"], labels["target"])), dict(zip(labels["image_name"], labels["patient_id"]))
    for seed, mode in _cells(ctx, a):
        for r in _recipes(a):
            out = ctx.res / ctx.cell(seed, mode) / r / "evaluate.json"
            if ctx.done(out):
                continue
            ctx.need("evaluate")
            data = ctx.manifest_line(f"images_{ctx.cfg['data']['image_size']}.u8" if r == "A" else FEATURE_FILE)
            prov = ctx.prov(CLAIMS_A, data, [seed])
            m = _manifest(ctx, seed, mode)
            test = _split_images(m, "test")
            y = np.array([y_of[n] for n in test])
            theta0 = _theta0(seed)[0] if r == "A" else None
            score = _scorer(ctx, r, theta0, test)
            z, rows = {}, {}
            for method in ctx.cfg["merges"]:
                merged = torch.load(_merged_path(ctx, seed, mode, r, method), map_location="cpu", weights_only=True)
                t = time.perf_counter()
                z[method] = score(merged if r == "A" else merged["theta"])
                rows[method] = {**metrics(y, z[method]), "seconds": time.perf_counter() - t}
            spath = ctx.runs / ctx.cell(seed, mode) / r / "test_scores.npz"
            np.savez(spath.with_name("tmp_" + spath.name), names=np.array(test), patients=np.array([pat_of[n] for n in test]),
                     y=y, **{f"z_{k}": v for k, v in z.items()})
            os.replace(spath.with_name("tmp_" + spath.name), spath)
            write_result(out, {"n_test": len(test), "n_test_malignant": int(y.sum()),
                               "n_test_patients": len({pat_of[n] for n in test}), "metrics": rows,
                               "scores_tensor_sha256": tensor_sha256({"y": y, **{f"z_{k}": v for k, v in z.items()}})},
                         prov)


# ---------- revocation ----------

def _sample_patients(m, seed, mode, k):
    """The k withdrawn patients of a cell: a seeded draw without replacement from the sorted train_pool patients;
    the same draw for A and B (the label has no recipe), so the timings are paired."""
    pats = sorted({q for u in m["splits"]["train_pool"] for q in m["units"][u]["patients"]})
    rng = np.random.default_rng(derive_seed(seed, "withdraw", mode))
    return [pats[i] for i in rng.choice(len(pats), size=min(k, len(pats)), replace=False)]


def _patient_images(ctx):
    names = set(_kept_names(ctx)["image_name"])
    df = ctx.labels()
    df = df[df["image_name"].isin(names)]
    return {p: sorted(g["image_name"]) for p, g in df.groupby("patient_id")}


def _compare(cheap, ref, score, y):
    """M6.5 per merge: torch.equal of the flat merged vectors, L2 distance, logit-sign agreement on test, AUROC diff."""
    a, b = (_flat(cheap), _flat(ref)) if isinstance(cheap, dict) else (cheap, ref)
    za, zb = score(cheap), score(ref)
    return {"equal": bool(torch.equal(a, b)), "l2": float(torch.linalg.vector_norm((a - b).double())),
            "agreement": float(np.mean((za > 0) == (zb > 0))),
            "auroc_diff": metrics(y, za)["auroc"] - metrics(y, zb)["auroc"]}


def _remerge_all(ctx, base_rs, old, new, ordered_new, apply):
    merged, secs = {}, {}
    for method in ctx.cfg["merges"]:
        t = time.perf_counter()
        if method == "ties":
            merged[method] = apply(None, ordered_new)
        else:
            merged[method] = apply(remerge(base_rs[method], old, new, method).delta(), None)
        secs[method] = time.perf_counter() - t
    return merged, secs


def _withdraw_a(ctx, i, p, m, ings, base_rs, theta0, names, score, y, seed):
    tc = ctx.cfg["train"]
    dev, sync = tc["device"], _sync(tc["device"])
    kw = dict(theta0=theta0, patient_images=ctx._pi, epochs=tc["epochs"], batch_size=tc["batch_size"])
    cache, labels = ctx.cache(), ctx._labels

    def timed(fn):
        marks = []
        sync()
        t = time.perf_counter()
        res = fn(m, p, ings, cache, labels, seed, dev, on_checkpoint=lambda ck: (sync(), marks.append(time.perf_counter())), **kw)
        sync()
        t_end = time.perf_counter()
        return res, t_end - t, t_end - marks[-1]

    cheap, s_cheap, f_cheap = timed(revoke)
    sid = cheap["shards"][0]
    if len(cheap["shards"]) != 1:
        raise RuntimeError(f"a single patient touched shards {cheap['shards']}")
    new = cheap["new_ingredients"][sid]
    shard = next(s for s in m["shards"] if s["id"] == sid)
    k = cheap["k"][sid]
    retained = [len(set(sl) - new["exclude"]) for sl in shard["slices"]]
    upd = {**ings, sid: new}

    def apply(delta, ordered):
        return merge(ordered, theta0, "ties") if delta is None else apply_delta(delta, theta0, names)

    merged, s_merge = _remerge_all(ctx, base_rs, {sid: ings[sid]}, {sid: new}, _ordered(m, upd), apply)
    ref, s_gold, f_gold = timed(gold)
    g = ref["new_ingredients"][sid]  # compared, never stored as a shard version
    gold_ordered = _ordered(m, {**ings, sid: g})
    return {
        "index": i, "patient": p, "shard": sid, "k": k, "images_withdrawn": len(new["exclude"]),
        "fraction_retrained": sum(retained[k:]) / sum(len(set(sl) - ings[sid]["exclude"]) for sl in shard["slices"]),
        "shard_sha256_equal": new["sha256"] == g["sha256"], "cheap_sha256": new["sha256"], "gold_sha256": g["sha256"],
        "merges": {mt: _compare(merged[mt], merge(gold_ordered, theta0, mt), score, y) for mt in ctx.cfg["merges"]},
        "seconds": {"cheap_total": s_cheap, "fisher_cheap": f_cheap, "gold_total": s_gold, "fisher_gold": f_gold,
                    "remerge": s_merge, "withdrawal": s_cheap + sum(s_merge.values())},
    }


def _withdraw_b(ctx, i, p, m, ings, base_rs, lam, score, y):
    r = revoke_head(m, p, ings, ctx.features(), ctx._labels, lam, patient_images=ctx._pi)
    sid = r["shards"][0]
    new = r["new_ingredients"][sid]
    upd = {**ings, sid: new}

    def apply(delta, ordered):
        return merge_heads(ordered, "ties") if delta is None else delta

    merged, s_merge = _remerge_all(ctx, base_rs, {sid: ings[sid]}, {sid: new}, _ordered(m, upd), apply)
    return {
        "index": i, "patient": p, "shard": sid, "images_withdrawn": len(new["exclude"]), "fraction_retrained": 1.0,
        "certificate": r["certificates"][sid], "new_sha256": new["sha256"],
        "merges": {mt: _compare(merged[mt], merge_heads(_ordered(m, upd), mt), score, y) for mt in ctx.cfg["merges"]},
        "seconds": {"refit_total": r["seconds"], "remerge": s_merge, "withdrawal": r["seconds"] + sum(s_merge.values())},
    }


def stage_revoke(ctx, a):
    k = a.sample if a.sample is not None else ctx.cfg["revoke"]["sample"]
    labels = ctx.labels()
    ctx._labels, ctx._pi = _labels_dict(ctx), _patient_images(ctx)
    y_of = dict(zip(labels["image_name"], labels["target"]))
    for seed, mode in _cells(ctx, a):
        for r in _recipes(a):
            out = ctx.res / ctx.cell(seed, mode) / r / "revoke.json"
            if ctx.done(out):
                continue
            m = _manifest(ctx, seed, mode)
            test = _split_images(m, "test")
            y = np.array([y_of[n] for n in test])
            wdir = ctx.runs / ctx.cell(seed, mode) / r / "revoke"
            patients = _sample_patients(m, seed, mode, k)
            if r == "A":
                theta0, _ = _theta0(seed)
                ings = _load_ings(ctx, m, seed, mode)
                names = list(next(iter(ings.values()))["weights"])
                data = ctx.manifest_line(f"images_{ctx.cfg['data']['image_size']}.u8")
            else:
                theta0 = None
                lam, heads = _load_heads(ctx, seed, mode)
                ings = {h["shard"]: h for h in heads}
                data = ctx.manifest_line(FEATURE_FILE)
            prov_cell = ctx.prov(CLAIMS_REVOKE_A if r == "A" else ["B1"], data, [seed])
            base_rs = {mt: running_sum(_ordered(m, ings), mt) for mt in ctx.cfg["merges"] if mt in LINEAR}
            score = _scorer(ctx, r, theta0, test)
            for i, p in enumerate(patients):
                side = wdir / f"{i:02d}.json"
                if ctx.done(side, patient=p):  # resume unit: one withdrawal (each starts from the base version)
                    continue
                ctx.need("revoke")
                prov = ctx.prov(CLAIMS_REVOKE_A if r == "A" else ["B1"], data, [seed])
                row = (_withdraw_a(ctx, i, p, m, ings, base_rs, theta0, names, score, y, seed) if r == "A"
                       else _withdraw_b(ctx, i, p, m, ings, base_rs, lam, score, y))
                write_result(side, row, prov)
            rows = []
            for i in range(len(patients)):
                row = _load_json(wdir / f"{i:02d}.json")
                row.pop("provenance")
                rows.append(row)
            write_result(out, {"patients": patients, "withdrawals": rows, "summary": _summary(rows, r)},
                         prov_cell)


def _summary(rows, r):
    merges = rows[0]["merges"] if rows else {}
    s = {"n": len(rows),
         "per_merge": {mt: {"equal": sum(w["merges"][mt]["equal"] for w in rows),
                            "max_l2": max(w["merges"][mt]["l2"] for w in rows),
                            "min_agreement": min(w["merges"][mt]["agreement"] for w in rows),
                            "max_abs_auroc_diff": max(abs(w["merges"][mt]["auroc_diff"]) for w in rows)} for mt in merges},
         "median_withdrawal_seconds": float(np.median([w["seconds"]["withdrawal"] for w in rows])) if rows else None}
    if r == "A":
        s["shard_sha256_equal"] = sum(w["shard_sha256_equal"] for w in rows)
        s["median_fraction_retrained"] = float(np.median([w["fraction_retrained"] for w in rows])) if rows else None
    else:
        s["certified"] = sum(w["certificate"]["new"]["grad_norm"] < 1e-10
                             and w["certificate"]["previous"]["grad_norm"] > w["certificate"]["new"]["grad_norm"]
                             for w in rows)
    return s


# ---------- compare ----------

def decide(auroc, secs_a, secs_b, certified, missing):
    """M7.5 and the pre-registered measures (experiments/001-convex-head/README.md): keep B only if every (mode, merge)
    bootstrap is no worse, B's median withdrawal seconds over the paired withdrawals is lower than A's, every B
    withdrawal is certified, and no cell is missing."""
    n = len(secs_a)
    med_a = float(np.median(secs_a)) if n else None
    med_b = float(np.median(secs_b)) if n else None
    faster = sum(b < a_ for a_, b in zip(secs_a, secs_b))
    seconds_better = n > 0 and med_b < med_a
    cert_all = n > 0 and certified == n
    all_no_worse = bool(auroc) and all(v["no_worse"] for d in auroc.values() for v in d.values())
    decided = not missing
    decision = {
        "decided": decided, "missing_cells": list(missing),
        "auroc_no_worse_everywhere": all_no_worse,
        "withdrawal_seconds": {"n_paired": n, "median_A": med_a, "median_B": med_b, "B_faster_in": faster,
                               "better": seconds_better},
        "certificate": {"B_certified": certified, "n": n, "A_has_certificate": False,
                        "better": cert_all},
        "other_measure_better": seconds_better and cert_all,
    }
    decision["keep_b"] = decided and all_no_worse and decision["other_measure_better"]
    return decision


def stage_compare(ctx, a):
    """M7.4-M7.5: paired bootstrap of AUROC(B) - AUROC(A) per mode and merge, pooled over seeds; the named measures."""
    ctx.need("compare")
    prov = ctx.prov(["B1"], ctx.manifest_line(FEATURE_FILE), ctx.cfg["partition"]["seeds"])
    pc, bc = ctx.cfg["partition"], ctx.cfg["bootstrap"]
    missing, auroc, secs, cells, certified = [], {}, {"A": [], "B": []}, {}, 0
    for mode in pc["modes"]:
        per = {mt: {} for mt in ctx.cfg["merges"]}
        for seed in pc["seeds"]:
            c = ctx.cell(seed, mode)
            need = [ctx.res / c / r / f"{s}.json" for r in "AB" for s in ("evaluate", "revoke")]
            if not all(p.exists() for p in need):
                missing.append(c)
                continue
            z = {}
            for r in "AB":
                ev = _load_json(ctx.res / c / r / "evaluate.json")
                d = np.load(ctx.runs / c / r / "test_scores.npz")
                z[r] = d
                got = tensor_sha256({"y": d["y"], **{f"z_{mt}": d[f"z_{mt}"] for mt in ctx.cfg["merges"]}})
                if got != ev["scores_tensor_sha256"]:
                    raise SystemExit(f"{c}/{r} test scores differ from evaluate.json")
                cells.setdefault(c, {})[r] = ev["metrics"]
            if not (z["A"]["names"] == z["B"]["names"]).all():
                raise SystemExit(f"{c}: A and B were scored on different test images")
            for mt in ctx.cfg["merges"]:
                per[mt][seed] = (z["A"]["y"], z["A"][f"z_{mt}"], z["B"][f"z_{mt}"], z["A"]["patients"])
            ra, rb = (_load_json(ctx.res / c / r / "revoke.json")["withdrawals"] for r in "AB")
            if [w["patient"] for w in ra] != [w["patient"] for w in rb]:
                raise SystemExit(f"{c}: A and B withdrew different patients")
            secs["A"] += [w["seconds"]["withdrawal"] for w in ra]
            secs["B"] += [w["seconds"]["withdrawal"] for w in rb]
            certified += _summary(rb, "B")["certified"]
        auroc[mode] = {}
        for mt in ctx.cfg["merges"]:
            if per[mt]:
                boot = paired_bootstrap_pooled(per[mt], n=bc["n"], seed=bc["seed"])
                auroc[mode][mt] = {**boot, "no_worse": no_worse(boot), "seeds": sorted(per[mt])}
    decision = decide(auroc, secs["A"], secs["B"], certified, missing)
    write_result(ctx.res / "compare.json", {"auroc": auroc, "cells": cells, "decision": decision},
                 prov)


# ---------- entry point ----------

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="python -m mu.cli", description="MedUnlearning v2 pipeline stages")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", required=True)
    ap.add_argument("--recipe", choices=("A", "B"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--mode", choices=("iid", "non_iid"))
    ap.add_argument("--sample", type=int, help="withdrawals per cell (revoke)")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    ctx = Ctx(a.config, argv)
    if ctx.cfg["train"]["device"].startswith("cuda"):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    globals()["stage_" + a.stage.replace("-", "_")](ctx, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
