"""Tensor hash: one SHA-256 over a dict of named tensors, independent of file format.

Purpose: identify theta0, ingredients and merged models by their tensors, so equal tensors always give equal hashes.
Inputs: a dict name -> torch tensor or NumPy array.
Outputs: a hex SHA-256 string.
Claims: all (bit-identity of retrains is checked through this hash).
Spec: M1.1
"""
import hashlib

import numpy as np
import torch


def tensor_sha256(d: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(d):
        t = d[name]
        if isinstance(t, torch.Tensor):
            dtype, a = str(t.dtype).removeprefix("torch."), t.detach().cpu().contiguous().numpy()
        else:
            a = np.ascontiguousarray(t)
            dtype = str(a.dtype)
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        h.update(name.encode("utf-8") + b"\0" + dtype.encode() + b"\0" + ",".join(map(str, a.shape)).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()
