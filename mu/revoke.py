"""Recipe A revocation (the cheap path), its gold standard, and the closed-form re-merge.

Purpose: withdraw train_pool patients: retrain only the shard(s) holding their images, resuming from the slice before the first newly withdrawn image (revoke), or from theta0 through every slice (gold); update a linear merge in closed form.
Inputs: partition manifest (M2.7: units, splits, shards), patient id(s), patient_images {patient_id: [image_name]} (from the labels table), the current ingredient version per shard id (may carry "exclude" and "version"), cache, labels, base seed, device, theta0.
Outputs: {"patients", "shards", "k", "new_ingredients", "seconds"}; each new ingredient is a new version carrying its cumulative "exclude" (frozenset) and "version"; inputs are never mutated. remerge returns a new RunningSum.
Claims: all (exact revocation: the cheap path reproduces the retrain-one-shard gold model bit for bit).
Spec: M6.1, M6.2, M6.3, M6.4 (uses M4.2, M4.7, M5.2, M5.3)
"""
import time

import torch

from mu.merge import RunningSum, weight
from mu.train import train_shard


class NotInTrainPool(LookupError):
    """M6.1: the patient has no images in train_pool (in val or test, or unknown). Nothing is retrained."""


def _plan(manifest, patient_ids, patient_images, ingredients):
    """Validate every patient before any training (M6.1). Returns (patients, {shard id: (k, cumulative exclude)})
    in shard order, k = lowest slice holding an image withdrawn now (M6.2)."""
    patients = [patient_ids] if isinstance(patient_ids, str) else list(patient_ids)
    if not patients:
        raise ValueError("no patient given")
    units = manifest["units"]
    train = manifest["splits"]["train_pool"]
    now = set()
    for p in patients:
        held = {n for u in train if p in units[u]["patients"] for n in units[u]["images"]}
        if not held:
            raise NotInTrainPool(f"patient {p!r} has no images in train_pool (val, test or unknown); nothing retrained")
        mine = held & set(patient_images.get(p, ()))  # glued partners' images stay (M6.1)
        if not mine:
            raise ValueError(f"patient_images gives no image of {p!r} inside its train_pool unit")
        now |= mine
    plan = {}
    for sh in manifest["shards"]:
        sid = sh["id"]
        hit = [k for k, s in enumerate(sh["slices"]) if now & set(s)]
        if not hit:
            continue
        cur = ingredients.get(sid)
        if cur is None or cur["shard"] != sid:
            raise ValueError(f"no current ingredient for shard {sid}")
        prev = frozenset(cur.get("exclude", ()))
        new = (now & {n for s in sh["slices"] for n in s}) - prev
        if new:
            plan[sid] = (min(k for k in hit if new & set(sh["slices"][k])), prev | new)
    if not plan:
        raise ValueError(f"every image of {patients} is already withdrawn")
    return patients, plan


def _run(manifest, patient_ids, ingredients, cache, labels, seed, device, *, theta0, patient_images, cheap,
         **train_kw):
    patients, plan = _plan(manifest, patient_ids, patient_images, ingredients)
    shards = {s["id"]: s for s in manifest["shards"]}
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    sync()
    t = time.perf_counter()
    new = {}
    for sid, (k, exclude) in plan.items():
        cur = ingredients[sid]
        start = k if cheap else 0
        ing = train_shard(shards[sid], cache, labels, seed, device, theta0=theta0, start_slice=start,
                          previous=cur if start else None, exclude=exclude, **train_kw)
        new[sid] = {**ing, "exclude": exclude, "version": cur.get("version", 0) + 1}
    sync()
    return {"patients": patients, "shards": list(plan), "k": {sid: (k if cheap else 0) for sid, (k, _) in plan.items()},
            "new_ingredients": new, "seconds": time.perf_counter() - t}


def revoke(manifest, patient_ids, ingredients, cache, labels, seed, device, *, theta0, patient_images, **train_kw):
    """M6.2 cheap path. `ingredients` maps shard id -> its current version; untouched shards are not returned.
    `patient_ids`: one id or a batch. Raises NotInTrainPool before any training (M6.1)."""
    return _run(manifest, patient_ids, ingredients, cache, labels, seed, device, theta0=theta0,
                patient_images=patient_images, cheap=True, **train_kw)


def gold(manifest, patient_ids, ingredients, cache, labels, seed, device, *, theta0, patient_images, **train_kw):
    """M6.4: the affected shards retrained from theta0 through every slice with the same cumulative exclude."""
    return _run(manifest, patient_ids, ingredients, cache, labels, seed, device, theta0=theta0,
                patient_images=patient_images, cheap=False, **train_kw)


def remerge(rs: RunningSum, old: dict, new: dict, method: str) -> RunningSum:
    """M6.3 linear re-merge: N - w_r tau_r + w_r' tau_r', D - w_r + w_r', from the stored old version of each changed
    shard. Returns a new RunningSum; `rs` is unchanged. TIES is recomputed from all current task vectors (mu.merge)."""
    out = RunningSum()
    out.N, out.D, out.keys = rs.N, rs.D, set(rs.keys)
    for sid, ing in new.items():
        out.remove(sid, old[sid]["tau"], weight(old[sid], method))
        out.add(sid, ing["tau"], weight(ing, method))
    return out
