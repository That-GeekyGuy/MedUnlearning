"""Merges in weight space: uniform, sample-weighted, Fisher (one running-sum formula) and TIES (density 0.2).

Purpose: combine shard ingredients into one model, and update a linear merge in closed form when one ingredient changes.
Inputs: ingredients {"shard", "weights", "tau", "fisher", "n"} (mu.train), theta0 state dict, method name.
Outputs: dict name -> float32 tensor of the merged trainable parameters (theta0 trainable + Delta, computed in float64).
Claims: all (every reported model is a merge).
Spec: M5.1, M5.2, M5.3, M5.4, M6.3
"""
import math

import torch

DENSITY = 0.2
FISHER_FLOOR = 1e-12  # M5.2


def task_vector(ing: dict, theta0: dict) -> torch.Tensor:
    """Flat float64 weights - theta0 over the ingredient's trainable names, in their stored order (M3.3)."""
    return torch.cat([ing["weights"][n].double().flatten() - theta0[n].double().flatten() for n in ing["weights"]])


class RunningSum:
    """N = sum w_i tau_i, D = sum w_i in float64; Delta = N / D with tensor division (M5.2)."""

    def __init__(self):
        self.N, self.D, self.keys = 0.0, 0.0, set()

    def add(self, key, tau: torch.Tensor, w: torch.Tensor):
        self.N, self.D = self.N + w * tau, self.D + w
        self.keys.add(key)

    def remove(self, key, tau: torch.Tensor, w: torch.Tensor):
        """tau and w must be the exact values stored for this key (M6.3)."""
        self.keys.remove(key)
        self.N, self.D = self.N - w * tau, self.D - w

    def delta(self) -> torch.Tensor:
        return self.N / self.D  # both tensors: no Python-scalar division


def weight(ing: dict, method: str) -> torch.Tensor:
    if method == "uniform":
        return torch.tensor(1.0, dtype=torch.float64)
    if method == "weighted":
        return torch.tensor(float(ing["n"]), dtype=torch.float64)
    if method == "fisher":
        return ing["fisher"].double().clamp(min=FISHER_FLOOR)
    raise ValueError(f"not a linear merge: {method}")


def running_sum(ingredients: list[dict], method: str) -> RunningSum:
    rs = RunningSum()
    for ing in ingredients:
        rs.add(ing["shard"], ing["tau"], weight(ing, method))
    return rs


def ties_delta(taus: list[torch.Tensor], density: float = DENSITY) -> torch.Tensor:
    """M5.3: trim to the k largest |tau| (ties to the lower index), elect sign, disjoint mean."""
    k = math.ceil(density * taus[0].numel())
    trimmed = []
    for t in taus:
        keep = torch.sort(t.abs(), descending=True, stable=True).indices[:k]
        m = torch.zeros_like(t, dtype=torch.bool)
        m[keep] = True
        trimmed.append(torch.where(m, t, torch.zeros_like(t)))
    t = torch.stack(trimmed)
    s = torch.sign(t.sum(0))
    agree = (t != 0) & (torch.sign(t) == s)
    count = agree.sum(0).to(t.dtype)
    num = torch.where(agree, t, torch.zeros_like(t)).sum(0)
    return torch.where(count > 0, num / count.clamp(min=1), torch.zeros_like(num))


def merge(ingredients: list[dict], theta0: dict, method: str, **kw) -> dict[str, torch.Tensor]:
    """Merged trainable parameters; ingredients in shard order. kw: density (ties)."""
    if method == "ties":
        delta = ties_delta([i["tau"] for i in ingredients], kw.get("density", DENSITY))
    else:
        delta = running_sum(ingredients, method).delta()
    out, o = {}, 0
    for n, w in ingredients[0]["weights"].items():
        out[n] = (theta0[n].double() + delta[o:o + w.numel()].reshape(w.shape)).float()
        o += w.numel()
    return out
