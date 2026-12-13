"""The 256 px image cache: uint8 memmap, resumable, built once and hashed.

Purpose: decode kept JPEGs once with the M1.4 square rule into one (N,S,S,3) uint8 array so training never reads JPEGs.
Inputs: JPEG paths (stem = image_name), output folder, size S (256), worker count; for the CLI the labels csv and JPEG root.
Outputs: out/images_<S>.u8 (raw uint8, rows in ascending image_name order), out/index.csv (image_name,row), out/COMPLETE_<S> when done; sha256 of the array file.
Claims: all (every claim trains or evaluates from this cache).
Spec: M1.4, M1.7
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def decode_square(path: Path, size: int) -> np.ndarray:
    """M1.4: open, RGB, no EXIF rotation, centre square, Lanczos (reducing_gap=None) to size x size."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.Resampling.LANCZOS, reducing_gap=None)
    return np.asarray(im, dtype=np.uint8)


def _array_path(out: Path, size: int) -> Path:
    return Path(out) / f"images_{size}.u8"


def _do_chunk(args) -> int:
    arr_path, n, size, lo, paths, done = args
    arr = np.memmap(arr_path, dtype=np.uint8, mode="r+", shape=(n, size, size, 3))
    for i, p in enumerate(paths):
        arr[lo + i] = decode_square(Path(p), size)
    arr.flush()
    del arr
    Path(done).write_text("ok")
    return lo


def build_cache(paths: list[Path], out: Path, size: int = 256, workers: int = 1, chunk: int = 256,
                stop_after_chunks: int | None = None) -> Path:
    """Build (or resume) the cache; chunks of `chunk` rows are the resume unit. Returns the array file path.
    `stop_after_chunks` (tests only) stops after that many new chunks, leaving the build resumable."""
    out = Path(out)
    done_dir = out / f"done_{size}"
    done_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted((Path(p) for p in paths), key=lambda p: p.stem)
    names = [p.stem for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("duplicate image_name in paths")
    n = len(paths)
    index = pd.DataFrame({"image_name": names, "row": range(n)})
    idx_file = out / "index.csv"
    if idx_file.exists():
        if not pd.read_csv(idx_file).equals(index):
            raise ValueError("existing cache was built from different images")
    else:
        index.to_csv(idx_file, index=False)
    arr_path = _array_path(out, size)
    want = n * size * size * 3
    if not arr_path.exists() or arr_path.stat().st_size != want:
        # no done marker can exist without a full-size file, so (re)creating is safe
        for d in done_dir.iterdir():
            d.unlink()
        with open(arr_path, "wb") as f:
            f.truncate(want)
    jobs = []
    for lo in range(0, n, chunk):
        done = done_dir / f"{lo}"
        if not done.exists():
            jobs.append((str(arr_path), n, size, lo, [str(p) for p in paths[lo:lo + chunk]], str(done)))
    if stop_after_chunks is not None:
        jobs = jobs[:stop_after_chunks]
    if workers <= 1:
        for j in jobs:
            _do_chunk(j)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for k, lo in enumerate(ex.map(_do_chunk, jobs)):
                if k % 20 == 0:
                    print(f"chunk {k + 1}/{len(jobs)} (row {lo})", flush=True)
    if len(list(done_dir.iterdir())) == len(range(0, n, chunk)):
        (out / f"COMPLETE_{size}").write_text(str(n))
    return arr_path


DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "data" / "MANIFEST.sha256"


def verify_cache(out: Path, manifest: Path = DEFAULT_MANIFEST, size: int = 256) -> None:
    """Hash the array file and raise ValueError unless it equals its line in the manifest (M1.7)."""
    name = _array_path(out, size).name
    want = [ln.split()[0] for ln in Path(manifest).read_text().splitlines() if ln.split()[-1:] == [name]]
    if len(want) != 1:
        raise ValueError(f"{manifest} has {len(want)} entries for {name}, expected 1")
    got = cache_sha256(out, size)
    if got != want[0]:
        raise ValueError(f"{name} sha256 {got} differs from manifest {want[0]}")


def open_cache(out: Path, size: int = 256, verify: bool = True,
               manifest: Path = DEFAULT_MANIFEST) -> tuple[np.memmap, dict[str, int]]:
    out = Path(out)
    if not (out / f"COMPLETE_{size}").exists():
        raise ValueError(f"cache at {out} (size {size}) is incomplete")
    if verify:
        verify_cache(out, manifest, size)
    idx = pd.read_csv(out / "index.csv")
    arr = np.memmap(_array_path(out, size), dtype=np.uint8, mode="r", shape=(len(idx), size, size, 3))
    return arr, dict(zip(idx["image_name"], idx["row"].astype(int)))


def cache_sha256(out: Path, size: int = 256) -> str:
    """SHA-256 of the array file (M1.7)."""
    h = hashlib.sha256()
    with open(_array_path(out, size), "rb") as fh:
        while block := fh.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def kept_paths(df: pd.DataFrame, jpeg_root: Path, workers: int) -> list[Path]:
    """Images kept after M1.5 (exact duplicates dropped, lexicographically first image_name wins)."""
    from mu.data.fingerprint import fingerprint
    from mu.data.raw import image_path
    from mu.data.units import drop_exact_duplicates
    fp = fingerprint([image_path(jpeg_root, n) for n in sorted(df["image_name"])], workers)
    kept = drop_exact_duplicates(fp)
    return [image_path(jpeg_root, n) for n in sorted(kept["image_name"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the 256 px cache for the images kept after M1.5 (S is fixed at 256 by M1.7).")
    ap.add_argument("--verify", type=Path, help="only verify out/images_256.u8 against this manifest")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--jpeg", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    from mu.data.raw import load_labels
    if a.verify:
        verify_cache(a.out, a.verify, 256)
        print("cache matches manifest", flush=True)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    kp = a.out / "kept.json"
    if kp.exists():
        paths = [Path(p) for p in json.loads(kp.read_text())]
    else:
        paths = kept_paths(load_labels(a.labels), a.jpeg, a.workers)
        kp.write_text(json.dumps([str(p) for p in paths]))
    print(f"kept {len(paths)} images", flush=True)
    build_cache(paths, a.out, 256, a.workers)
    print(f"sha256 {cache_sha256(a.out, 256)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
