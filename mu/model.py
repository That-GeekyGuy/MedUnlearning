"""Recipe A model: EfficientNet-B0 (ImageNet) with a one-logit head, the trainable set, frozen BatchNorm, theta0 storage.

Purpose: build theta0 once per base seed, store it with its tensor hash, and rebuild the model from a stored theta0.
Inputs: base seed; the torchvision ImageNet weights file (cached under data/torch, sha256 checked).
Outputs: nn.Module models; trainable parameter names in named_parameters() order; theta0 file + tensor_sha256.
Claims: all (every shard and merge lives in theta0's coordinate system over this trainable set).
Spec: M3.1-M3.4
"""
import hashlib
import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from mu.hashing import tensor_sha256
from mu.seeding import derive_seed

# keep the ImageNet weights under data/ (survives tools/remote.sh sync) unless the caller chose a TORCH_HOME
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent.parent / "data" / "torch"))

WEIGHTS = EfficientNet_B0_Weights.IMAGENET1K_V1
WEIGHTS_SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"  # efficientnet_b0_rwightman-7f5810bc.pth
TRAINABLE_PREFIXES = ("features.7.", "features.8.", "classifier.")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _imagenet_state() -> dict:
    sd = WEIGHTS.get_state_dict(progress=False, check_hash=True)
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"ImageNet weights file {path} does not match sha256 {WEIGHTS_SHA256}")
    return sd


def build_model(seed: int) -> nn.Module:
    """theta0 for this base seed (M3.2): ImageNet backbone, head nn.Linear(1280, 1) seeded from derive_seed(seed, "theta0")."""
    model = efficientnet_b0()
    model.load_state_dict(_imagenet_state())
    torch.manual_seed(derive_seed(seed, "theta0"))
    model.classifier[1] = nn.Linear(1280, 1)
    return freeze(model)


def from_state(state: dict) -> nn.Module:
    """The model with a stored theta0 (or any full state dict) loaded; no download, no head initialisation draw."""
    model = efficientnet_b0()
    model.classifier[1] = nn.Linear(1280, 1)
    model.load_state_dict(state)
    return freeze(model)


def trainable_names(model: nn.Module) -> list[str]:
    return [n for n, _ in model.named_parameters() if n.startswith(TRAINABLE_PREFIXES)]


def freeze(model: nn.Module) -> nn.Module:
    """requires_grad only on the trainable set (M3.3)."""
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(TRAINABLE_PREFIXES))
    return model


def set_train_mode(model: nn.Module) -> nn.Module:
    """Recipe A training mode (M3.4): dropout and stochastic depth on, every BatchNorm in eval (statistics frozen)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    return model


def save_theta0(model: nn.Module, path: Path) -> str:
    """Save theta0's full state dict; returns its tensor_sha256 to record (M3.2)."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(sd, tmp)
    os.replace(tmp, path)
    return tensor_sha256(sd)


def load_theta0(path: Path, sha256: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    got = tensor_sha256(sd)
    if got != sha256:
        raise ValueError(f"theta0 at {path} has tensor_sha256 {got}, expected {sha256}")
    return sd
