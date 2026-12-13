"""Evaluation: scores, the three metrics, and the patient-level paired bootstrap with the acceptance half hi >= 0.

Purpose: score a model on named images (eval mode, float32, no augmentation), compute AUROC / PR-AUC / sensitivity at 95% specificity, and compare two score vectors by a paired patient-level bootstrap.
Inputs: a model (nn.Module) or a callable on a normalised float batch, image names, cache (uint8 array (N,S,S,3), {name: row}); labels, scores, per-image unit (patient) ids, n resamples, seed.
Outputs: float64 logits; {"auroc","pr_auc","sens_at_spec95"}; {"diff","lo","hi","redraws"}; bool.
Claims: all (evaluation and acceptance rule: keep B only if hi >= 0 and B better elsewhere).
Spec: M7.1-M7.5
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch import nn

from mu.seeding import derive_seed
from mu.train import _images, _normalise


def predict(model_or_head, split_images, cache, device: str = "cuda", batch: int = 256) -> np.ndarray:
    """Logits (float64) of the images in the given order (M7.1). An nn.Module is run in eval() with no_grad;
    a callable (recipe B head) receives the normalised float batch on `device` and returns one logit per row."""
    if isinstance(model_or_head, nn.Module):
        fn = model_or_head.to(device).eval()
    elif callable(model_or_head):
        fn = model_or_head
    else:
        raise TypeError("predict needs an nn.Module or a callable on a normalised batch")
    out = []
    with torch.no_grad():
        for i in range(0, len(split_images), batch):
            x = _normalise(_images(cache, split_images[i:i + batch]).to(device))
            out.append(fn(x).reshape(len(x), -1)[:, 0].double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    return {"auroc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "sens_at_spec95": float(tpr[fpr <= 0.05].max())}


def paired_bootstrap_pooled(per_seed: dict, n: int = 1000, seed: int = 0) -> dict:
    """per_seed {run_seed: (y, p_a, p_b, unit)}; statistic = mean over seeds of AUROC(B) - AUROC(A) (M7.4).
    One generator serves everything; seeds ascending; a single-class draw redraws that seed only."""
    rng = np.random.default_rng(derive_seed(seed, "bootstrap"))
    groups = []
    for s in sorted(per_seed):
        y, a, b, unit = per_seed[s]
        y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
        unit = np.arange(len(y)) if unit is None else np.asarray(unit)
        ids = np.unique(unit)  # ascending
        groups.append((y, a, b, [np.flatnonzero(unit == u) for u in ids]))
    diff = float(np.mean([roc_auc_score(y, b) - roc_auc_score(y, a) for y, a, b, _ in groups]))
    vals, redraws = np.empty(n), 0
    for r in range(n):
        ds = []
        for y, a, b, rows in groups:
            while True:
                idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), size=len(rows))])
                yy = y[idx]
                if 0 < yy.sum() < len(yy):
                    break
                redraws += 1
            ds.append(roc_auc_score(yy, b[idx]) - roc_auc_score(yy, a[idx]))
        vals[r] = np.mean(ds)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"diff": diff, "lo": float(lo), "hi": float(hi), "redraws": redraws}


def paired_bootstrap(y, p_a, p_b, n: int = 1000, seed: int = 0, unit: np.ndarray | None = None) -> dict:
    """Paired AUROC(B) - AUROC(A) bootstrap on one test set, resampling `unit` (patient) ids (M7.3, M7.4)."""
    return paired_bootstrap_pooled({0: (y, p_a, p_b, unit)}, n, seed)


def no_worse(boot: dict) -> bool:
    """AUROC half of the acceptance rule (M7.5): the upper end of the interval is not below 0."""
    return boot["hi"] >= 0
