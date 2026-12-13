"""Derived seeds: every random stream is seeded from the base seed plus string labels.

Purpose: give stable, process-independent integer seeds for numpy and torch generators.
Inputs: base seed and labels.
Outputs: an integer in [0, 2**63).
Claims: all (determinism of every seeded step).
Spec: M1.1
"""
import hashlib


def derive_seed(seed: int, *labels) -> int:
    key = "|".join([str(seed)] + [str(x) for x in labels]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & (2**63 - 1)
