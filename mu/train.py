"""Recipe A shard training: slices in order, a checkpoint after each slice, Fisher diagonal, the ingredient.

Purpose: train one shard from theta0 (or resume from a slice checkpoint of its current ingredient version) and return its ingredient.
Inputs: shard {"id", "slices"}, cache (uint8 array (N,S,S,3), {image_name: row}), {image_name: target}, base seed, device, theta0 state dict; optional start_slice + previous ingredient (M6.2), exclude set, on_checkpoint callback.
Outputs: ingredient {"shard", "weights", "tau", "fisher", "n", "checkpoints", "sha256"}.
Claims: all (shard artifacts are bit-identical for the same theta0, shard, seed, exclude, hardware class and threads; resume equals a full run).
Spec: M4.1-M4.9, M6.2
"""
import copy
import os

import numpy as np
import torch
from torch import nn

from mu.augment import augment
from mu.hashing import tensor_sha256
from mu.model import MEAN, STD, from_state, set_train_mode, trainable_names
from mu.seeding import derive_seed

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # M1.1; read when cuBLAS starts


def _normalise(x: torch.Tensor) -> torch.Tensor:
    """uint8 (B,3,S,S) -> float, x / 255, ImageNet mean/std (M3.1)."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std


def _images(cache, names) -> torch.Tensor:
    arr, idx = cache
    return torch.from_numpy(np.ascontiguousarray(arr[np.array([idx[n] for n in names])])).permute(0, 3, 1, 2)


def _checkpoint(k, params, names, opt, scaler, device) -> dict:
    """M4.7, every tensor copied to CPU so later steps never change it."""
    osd = opt.state_dict()
    return {
        "k": k,
        "weights": {n: params[n].detach().to("cpu", copy=True) for n in names},
        "optimizer": {"state": {i: {key: v.detach().to("cpu", copy=True) for key, v in s.items()}
                                for i, s in osd["state"].items()},
                      "param_groups": copy.deepcopy(osd["param_groups"])},
        "scaler": scaler.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
    }


def _fisher(model, names, cache, images, device) -> torch.Tensor:
    """M4.8: (1/n) sum_j p_j (1 - p_j) (dz_j/dtheta)^2, batch of one, float32 forward, float64 accumulation."""
    model.eval()
    params = dict(model.named_parameters())
    ps = [params[n] for n in names]
    f = torch.zeros(sum(p.numel() for p in ps), dtype=torch.float64, device=device)
    for name in images:
        z = model(_normalise(_images(cache, [name]).to(device)))[0, 0]
        g = torch.cat([t.flatten() for t in torch.autograd.grad(z, ps)]).double()
        p = torch.sigmoid(z.detach().double())
        f += p * (1 - p) * g * g
    if images:
        f = f / torch.tensor(len(images), dtype=torch.float64, device=device)
    return f.cpu()


def train_shard(shard: dict, cache, labels: dict[str, int], seed: int, device: str, *, theta0: dict,
                start_slice: int = 0, previous: dict | None = None, exclude=frozenset(), on_checkpoint=None,
                epochs: int = 4, batch_size: int = 64) -> dict:
    """M4.2. start_slice > 0 resumes from checkpoint start_slice - 1 of `previous` (the shard's current ingredient
    version, deep-copied, never mutated) and keeps its checkpoints before start_slice. `exclude` is the cumulative
    withdrawn set (M6.2). `on_checkpoint(ckpt)` is called after each slice trained here."""
    sid, slices, exclude = shard["id"], shard["slices"], set(exclude)
    if not 0 <= start_slice < len(slices):
        raise ValueError(f"start_slice {start_slice} outside 0..{len(slices) - 1}")
    if start_slice > 0 and (previous is None or previous["shard"] != sid):
        raise ValueError("resuming needs the shard's previous ingredient (its checkpoints)")
    torch.set_num_threads(1)
    use_amp = device.startswith("cuda")
    if use_amp:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

    model = from_state(theta0).to(device)
    names = trainable_names(model)
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW([params[n] for n in names], lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    checkpoints = []
    if start_slice > 0:
        ck = copy.deepcopy(previous["checkpoints"][start_slice - 1])
        if ck["k"] != start_slice - 1:
            raise ValueError(f"checkpoint {start_slice - 1} of {sid} is labelled {ck['k']}")
        with torch.no_grad():
            for n in names:
                params[n].copy_(ck["weights"][n])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        checkpoints = copy.deepcopy(previous["checkpoints"][:start_slice])

    set_train_mode(model)
    for k in range(start_slice, len(slices)):
        images = sorted(set(slices[k]) - exclude)
        if images:  # an emptied slice is a no-op that is still checkpointed
            n_pos = sum(labels[n] for n in images)
            n_neg = len(images) - n_pos
            w_pos = n_neg / n_pos if n_pos and n_neg else 1.0
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w_pos, device=device))
            for e in range(epochs):
                epoch = epochs * k + e
                torch.manual_seed(derive_seed(seed, "torch", sid, epoch))
                order = np.random.default_rng(derive_seed(seed, "order", sid, epoch)).permutation(len(images))
                for b in range(0, len(images), batch_size):
                    batch = [images[i] for i in order[b:b + batch_size]]
                    x = torch.stack([augment(xi, n, seed, epoch) for xi, n in zip(_images(cache, batch), batch)])
                    y = torch.tensor([labels[n] for n in batch], dtype=torch.float32, device=device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        loss = loss_fn(model(_normalise(x.to(device))).squeeze(1), y)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
        ck = _checkpoint(k, params, names, opt, scaler, device)
        checkpoints.append(ck)
        if on_checkpoint is not None:
            on_checkpoint(ck)

    retained = sorted({n for s in slices for n in s} - exclude)
    fisher = _fisher(model, names, cache, retained, device)
    weights = {n: params[n].detach().to("cpu", copy=True) for n in names}
    tau = torch.cat([weights[n].double().flatten() for n in names]) - torch.cat([theta0[n].double().flatten() for n in names])
    return {
        "shard": sid,
        "weights": weights,
        "tau": tau,
        "fisher": fisher,
        "n": len(retained),
        "checkpoints": checkpoints,
        "sha256": tensor_sha256({**{f"weights.{n}": w for n, w in weights.items()}, "fisher": fisher}),
    }
