"""Recipe B head: per-shard L2-regularised logistic regression on frozen features, its certificate and revocation.

Purpose: fit each shard's convex head by Newton's method in float64, certify any posted head against the retained data (||theta - theta*|| <= ||g|| / lambda), withdraw patients by refitting the shard's head from zero on the current retained set, merge heads, choose lambda on val.
Inputs: features (float32 (N,1280) array, {image_name: row}) from mu.features; labels {image_name: target}; lambda; manifest, patient ids and patient_images for revocation (as mu.revoke).
Outputs: theta float64 (1281,) (bias last); certificate {"grad_norm", "bound"}; ingredient {"shard", "tau", "fisher", "n", "lam", "certificate", "exclude", "sha256"} (tau = theta, float64 torch); revoke_head result {"patients", "shards", "new_ingredients", "certificates", "seconds"}.
Claims: all (recipe B: a withdrawal is checked by a certificate on any hardware instead of a bit-exact replay).
Spec: M8.2-M8.7 (uses M4.4, M5.2, M5.3, M6.1-M6.3)
"""
import time
from contextlib import contextmanager

import numpy as np
import torch

from mu.evaluate import metrics
from mu.hashing import tensor_sha256
from mu.merge import DENSITY, running_sum, ties_delta
from mu.revoke import _plan

GRID = (1e-4, 1e-3, 1e-2, 1e-1)  # M8.5
TOL = 1e-10  # M8.3
F64 = torch.float64


@contextmanager
def _one_thread():
    """M8.3: the solver runs at one thread; the caller's setting is restored."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def _problem(F, y, class_weighted):
    """X~ = (x, 1) in float64, labels, class weights c (M4.4 over these rows), n as a tensor."""
    F = np.asarray(F)
    if F.ndim != 2 or len(F) == 0:
        raise ValueError("need a non-empty (n, d) feature matrix")
    X = torch.cat([torch.from_numpy(F.astype(np.float64)), torch.ones(len(F), 1, dtype=F64)], 1)
    yt = torch.as_tensor(np.asarray(y), dtype=F64)
    if yt.shape != (len(F),) or not bool(((yt == 0) | (yt == 1)).all()):
        raise ValueError("labels must be one 0/1 value per row")
    n_pos = int(yt.sum())
    n_neg = len(F) - n_pos
    w_pos = n_neg / n_pos if class_weighted and n_pos and n_neg else 1.0
    c = torch.where(yt == 1, torch.tensor(w_pos, dtype=F64), torch.tensor(1.0, dtype=F64))
    return X, yt, c, torch.tensor(float(len(F)), dtype=F64)


def _f(theta, X, y, c, n, lam):
    z = X @ theta
    return (c * (torch.logaddexp(torch.zeros_like(z), z) - y * z)).sum() / n + lam / 2 * (theta @ theta)


def _g(theta, X, y, c, n, lam):
    return X.T @ (c * (torch.sigmoid(X @ theta) - y)) / n + lam * theta


def train_head(F: np.ndarray, y: np.ndarray, lam: float, class_weighted: bool = True) -> np.ndarray:
    """M8.3: Newton from theta = 0 to ||g|| < 1e-10 (Cholesky, Armijo c = 1e-4, full steps below ||g|| 1e-6),
    at most 100 iterations; raises instead of returning an unconverged head."""
    with _one_thread():
        X, yt, c, n = _problem(F, y, class_weighted)
        theta = torch.zeros(X.shape[1], dtype=F64)
        eye = torch.eye(X.shape[1], dtype=F64)
        for _ in range(100):
            g = _g(theta, X, yt, c, n, lam)
            gn = float(torch.linalg.vector_norm(g))
            if gn < TOL:
                return theta.numpy()
            p = torch.sigmoid(X @ theta)
            H = (X * (c * p * (1 - p))[:, None]).T @ X / n + lam * eye
            d = torch.cholesky_solve(g[:, None], torch.linalg.cholesky(H))[:, 0]
            t = 1.0
            if gn >= 1e-6:
                f0, slope = _f(theta, X, yt, c, n, lam), g @ d
                for _ in range(50):
                    if _f(theta - t * d, X, yt, c, n, lam) <= f0 - 1e-4 * t * slope:
                        break
                    t /= 2
                else:
                    raise RuntimeError(f"line search failed at ||g|| = {gn:.3e}")
            theta = theta - t * d
        raise RuntimeError(f"Newton did not reach ||g|| < {TOL} in 100 iterations (last {gn:.3e})")


def certificate(theta, F: np.ndarray, y: np.ndarray, lam: float, class_weighted: bool = True) -> dict:
    """M8.4: grad_norm = ||g(theta)|| on (F, y); bound = grad_norm / lambda >= ||theta - theta*|| (M8's certificate).
    On an empty retained set only the regulariser remains: g = lambda * theta, theta* = 0 (M8.7, Ruling 14)."""
    if len(F) == 0:
        gn = float(torch.linalg.vector_norm(lam * torch.as_tensor(np.asarray(theta), dtype=F64)))
        return {"grad_norm": gn, "bound": gn / lam}
    with _one_thread():
        X, yt, c, n = _problem(F, y, class_weighted)
        g = _g(torch.as_tensor(np.asarray(theta), dtype=F64), X, yt, c, n, lam)
        gn = float(torch.linalg.vector_norm(g))
    return {"grad_norm": gn, "bound": gn / lam}


def fisher(theta, F: np.ndarray) -> torch.Tensor:
    """M8.6: (1/n) sum_j p_j (1 - p_j) x~_j^2, unweighted, float64."""
    with _one_thread():
        X, _, _, n = _problem(F, np.zeros(len(F)), False)
        p = torch.sigmoid(X @ torch.as_tensor(np.asarray(theta), dtype=F64))
        return (p * (1 - p)) @ (X * X) / n


def _retained(shard, features, labels, exclude):
    arr, idx = features
    names = sorted({n for s in shard["slices"] for n in s} - set(exclude))
    return names, arr[np.array([idx[n] for n in names], dtype=np.int64)], np.array([labels[n] for n in names])


def fit_shard(shard: dict, features, labels: dict, lam: float, exclude=frozenset(), class_weighted: bool = True) -> dict:
    """The shard's head on its retained images (sorted by name) and its ingredient (M8.3, M8.6). An emptied shard's
    exact minimiser is theta = 0 with n = 0 and a zero Fisher (the M5 floor applies at merge) (M8.7, Ruling 14)."""
    names, F, y = _retained(shard, features, labels, exclude)
    if names:
        theta = train_head(F, y, lam, class_weighted)
        tau, fis = torch.from_numpy(theta), fisher(theta, F)
    else:
        theta = np.zeros(F.shape[1] + 1)
        tau, fis = torch.from_numpy(theta), torch.zeros(F.shape[1] + 1, dtype=F64)
    return {"shard": shard["id"], "tau": tau, "fisher": fis, "n": len(names), "lam": lam,
            "certificate": certificate(theta, F, y, lam, class_weighted), "exclude": frozenset(exclude),
            "sha256": tensor_sha256({"tau": tau, "fisher": fis})}


def revoke_head(manifest, patient_ids, ingredients: dict, features, labels: dict, lam: float, *, patient_images,
                class_weighted: bool = True) -> dict:
    """M8.7: refusals and cumulative exclude as mu.revoke (M6.1, M6.2); each affected shard's head is refit from 0 on
    its current retained set; the certificate of the new head and of the previous version on that set are recorded.
    Inputs are never mutated; untouched shards are not returned."""
    patients, plan = _plan(manifest, patient_ids, patient_images, ingredients)
    for sid in plan:
        if ingredients[sid].get("lam", lam) != lam:
            raise ValueError(f"shard {sid} was fitted with lambda {ingredients[sid]['lam']}, not the run's {lam}")
    shards = {s["id"]: s for s in manifest["shards"]}
    t = time.perf_counter()
    new, certs = {}, {}
    for sid, (_, exclude) in plan.items():
        cur = ingredients[sid]
        ing = fit_shard(shards[sid], features, labels, lam, exclude, class_weighted)
        new[sid] = {**ing, "version": cur.get("version", 0) + 1}
        _, F, y = _retained(shards[sid], features, labels, exclude)
        certs[sid] = {"new": ing["certificate"], "previous": certificate(cur["tau"], F, y, lam, class_weighted)}
    return {"patients": patients, "shards": list(plan), "new_ingredients": new, "certificates": certs,
            "seconds": time.perf_counter() - t}


def merge_heads(ingredients: list[dict], method: str, density: float = DENSITY) -> torch.Tensor:
    """M8.6: M5 on the head vectors (theta0 = 0, so the merged head is Delta itself); ingredients in shard order."""
    if not ingredients:
        raise ValueError("empty merge: no ingredients")
    if method == "ties":
        return ties_delta([i["tau"] for i in ingredients], density)
    return running_sum(ingredients, method).delta()


def scores(theta, F: np.ndarray) -> np.ndarray:
    """Logits w . f + b in float64 (the frozen backbone's features in, M8.1)."""
    theta = np.asarray(theta, dtype=np.float64)
    return np.asarray(F, dtype=np.float64) @ theta[:-1] + theta[-1]


def select_lambda(shards: list[dict], features, labels: dict, val_names: list[str], grid=GRID,
                  class_weighted: bool = True) -> dict:
    """M8.5: per lambda fit every shard head, TIES-merge, AUROC on val; highest wins, ties to the smaller lambda.
    Returns {"lam", "val_auroc": {lam: auroc}, "heads": the chosen lambda's ingredients in shard order}."""
    arr, idx = features
    Fv, yv = arr[np.array([idx[n] for n in val_names])], [labels[n] for n in val_names]
    auc, heads = {}, {}
    for lam in grid:
        heads[lam] = [fit_shard(s, features, labels, lam, class_weighted=class_weighted) for s in shards]
        auc[lam] = metrics(yv, scores(merge_heads(heads[lam], "ties"), Fv))["auroc"]
    best = min(grid, key=lambda lam: (-auc[lam], lam))
    return {"lam": best, "val_auroc": auc, "heads": heads[best]}
