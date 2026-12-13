"""Recipe B features: the frozen ImageNet EfficientNet-B0's 1280-d pooled output for every cached image, computed once.

Purpose: turn the 256 px cache into float32 (N,1280) features (backbone fully eval, no augmentation, ImageNet normalisation), resumable on disk, hashed.
Inputs: cache (uint8 array (N,S,S,3), {image_name: row}), image names (ascending when written to disk), device, output folder; for the CLI the cache folder.
Outputs: float32 (N,1280) array in the given name order; on disk out/features_1280.f32 (raw float32 little-endian, rows in ascending image_name order), out/index.csv (image_name,row), out/params.json, out/done/ batch markers, out/COMPLETE, out/meta.json (hashes, device, seconds).
Claims: all recipe-B claims (every head is fitted on these features).
Spec: M8.1 (uses M3.1, M1.1, M1.7)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import efficientnet_b0

from mu.hashing import tensor_sha256
from mu.model import _imagenet_state
from mu.train import _images, _normalise

DIM = 1280
FILE = "features_1280.f32"
DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "MANIFEST.sha256"


def backbone() -> nn.Module:
    """ImageNet EfficientNet-B0, every module in eval(), nothing trainable (M8.1)."""
    m = efficientnet_b0()
    m.load_state_dict(_imagenet_state())
    return m.eval().requires_grad_(False)


def _batch(m, cache, names, device) -> np.ndarray:
    with torch.no_grad():
        x = _normalise(_images(cache, names).to(device))
        return torch.flatten(m.avgpool(m.features(x)), 1).cpu().numpy()


def extract_features(cache, image_names, device: str, out: Path | None = None, batch: int = 256,
                     stop_after_batches: int | None = None) -> np.ndarray | None:
    """Features of `image_names` in that order. With `out`, names must be ascending and the work is resumable by
    batch (a batch marker is written after its rows are flushed); `stop_after_batches` (tests only) stops early and
    returns None. GPU: deterministic algorithms, TF32 off (true float32; the caller's TF32 flags are restored)."""
    names = list(image_names)
    if len(set(names)) != len(names):
        raise ValueError("duplicate image name")
    torch.set_num_threads(1)
    tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    if device.startswith("cuda"):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        m = backbone().to(device)
        if out is None:
            return np.concatenate([_batch(m, cache, names[i:i + batch], device) for i in range(0, len(names), batch)]
                                  or [np.zeros((0, DIM), np.float32)])
        return _to_disk(m, cache, names, device, Path(out), batch, stop_after_batches)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32


def _to_disk(m, cache, names, device, out, batch, stop_after_batches):
    if names != sorted(names):
        raise ValueError("features on disk are stored in ascending image_name order (M8.1)")
    out.mkdir(parents=True, exist_ok=True)
    params = {"n": len(names), "batch": batch, "dim": DIM}
    pfile, ifile, done = out / "params.json", out / "index.csv", out / "done"
    if pfile.exists():
        if json.loads(pfile.read_text()) != params:
            raise ValueError(f"{out} was started with {pfile.read_text()}, not {params}")
        if pd.read_csv(ifile)["image_name"].tolist() != names:
            raise ValueError(f"{out}/index.csv lists other images")
    else:
        pd.DataFrame({"image_name": names, "row": range(len(names))}).to_csv(ifile, index=False)
        pfile.write_text(json.dumps(params))
    done.mkdir(exist_ok=True)
    path = out / FILE
    arr = np.memmap(path, dtype="<f4", mode="r+" if path.exists() else "w+", shape=(len(names), DIM))
    new = 0
    for lo in range(0, len(names), batch):
        marker = done / str(lo)
        if marker.exists():
            continue
        arr[lo:lo + batch] = _batch(m, cache, names[lo:lo + batch], device)
        arr.flush()
        marker.write_text("ok")
        new += 1
        if stop_after_batches is not None and new >= stop_after_batches:
            return None
    (out / "COMPLETE").write_text("ok")
    return np.array(arr, dtype=np.float32)


def file_sha256(out: Path) -> str:
    h = hashlib.sha256()
    with open(Path(out) / FILE, "rb") as fh:
        while block := fh.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def open_features(out: Path, verify: bool = True, manifest: Path = DEFAULT_MANIFEST) -> tuple[np.ndarray, dict]:
    """(float32 (N,1280) memmap, {image_name: row}); refuses an incomplete folder or, with verify, a file whose
    sha256 differs from its line in data/MANIFEST.sha256."""
    out = Path(out)
    if not (out / "COMPLETE").exists():
        raise ValueError(f"features at {out} are incomplete")
    if verify:
        want = [ln.split()[0] for ln in Path(manifest).read_text().splitlines() if ln.split()[-1:] == [FILE]]
        if len(want) != 1 or file_sha256(out) != want[0]:
            raise ValueError(f"{out / FILE} does not match its single line in {manifest}")
    idx = pd.read_csv(out / "index.csv")
    arr = np.memmap(out / FILE, dtype="<f4", mode="r", shape=(len(idx), DIM))
    return arr, dict(zip(idx["image_name"], idx["row"].astype(int)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract recipe B features for every image of the 256 px cache (M8.1).")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    from mu.data.cache import open_cache
    cache = open_cache(a.cache)
    names = sorted(cache[1])
    t = time.perf_counter()
    F = extract_features(cache, names, a.device, out=a.out, batch=a.batch)
    meta = {"n": len(names), "seconds": time.perf_counter() - t, "file_sha256": file_sha256(a.out),
            "tensor_sha256": tensor_sha256({"features": F}), "device": torch.cuda.get_device_name()
            if a.device.startswith("cuda") else "cpu", "torch": torch.__version__, "batch": a.batch}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    sys.exit(main())
