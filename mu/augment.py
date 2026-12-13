"""Training augmentation: one of the 8 flips-and-90-degree-rotations of a square, keyed by image name and epoch.

Purpose: give every image a deterministic symmetry per shard epoch that depends only on (seed, image_name, epoch).
Inputs: a uint8 image tensor (3, S, S), its image_name, the base seed, the shard epoch index E.
Outputs: the transformed uint8 tensor (normalisation happens later, M3.1).
Claims: all (exact resume needs augmentation independent of step count and storage row).
Spec: M4.5
"""
import torch

from mu.seeding import derive_seed


def augment(x: torch.Tensor, image_name: str, seed: int, epoch: int) -> torch.Tensor:
    g = derive_seed(seed, "augment", image_name, epoch)
    if (g // 4) % 2:
        x = x.flip(2)  # width axis
    return torch.rot90(x, g % 4, dims=(1, 2))
