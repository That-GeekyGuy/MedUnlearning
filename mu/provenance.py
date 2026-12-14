"""Provenance block collection.

Purpose: gather where, when, with what and by which command a result was produced.
Inputs: claim ids, config dict, data sha256, seeds, command line; the COMMIT file (or git), nvidia-smi, torch.
Outputs: a dict with the keys in REQUIRED_KEYS, stored under "provenance" in every result JSON.
Claims: all (every claim's evidence carries this block).
Spec: none (infrastructure).
"""
import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_KEYS = [
    "commit", "config_sha256", "data_sha256", "command", "hardware", "libraries",
    "threads", "seeds", "started_utc", "ended_utc", "claims",
]


def _run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def _commit():
    shipped = ROOT / "COMMIT"
    sha = shipped.read_text().strip() if shipped.is_file() else _run("git", "-C", str(ROOT), "rev-parse", "HEAD")
    if not COMMIT_RE.fullmatch(sha):
        raise RuntimeError(f"cannot determine the git commit (COMMIT file or git rev-parse gave {sha!r})")
    return sha


def _hardware():
    gpus = _run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    listing = _run("nvidia-smi", "-L")
    mig = [ln.split("MIG", 1)[1].split()[0] for ln in listing.splitlines() if "MIG" in ln and "Device" in ln]
    return {
        "gpu": gpus.splitlines() if gpus != "unknown" else [],
        "mig_profile": mig[0] if mig else "none",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def _libraries():
    import importlib.metadata as md
    import torch
    import torchvision

    libs = {"torch": torch.__version__, "torchvision": torchvision.__version__}
    for pkg in ("numpy", "scikit-learn", "pandas", "Pillow", "imagehash"):
        try:
            libs[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            libs[pkg] = "unknown"
    return libs


def collect(claims, config, data_sha256, seeds, command):
    """Build the provenance dict; `started_utc` is when collect ran (call it at the START of the unit of work), `ended_utc` is refreshed by write_result."""
    import torch

    now = datetime.now(timezone.utc).isoformat()
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return {
        "commit": _commit(),
        "config_sha256": config_sha,
        "data_sha256": data_sha256,
        "command": command,
        "hardware": _hardware(),
        "libraries": _libraries(),
        "tf32": {"cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                 "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32},
        "threads": torch.get_num_threads(),
        "seeds": list(seeds),
        "started_utc": now,
        "ended_utc": now,
        "claims": list(claims),
    }
