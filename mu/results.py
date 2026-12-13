"""Atomic result writer that refuses results without full provenance.

Purpose: be the only way a result JSON is written, so none lacks a provenance block.
Inputs: target path, result payload dict, provenance dict from mu.provenance.collect.
Outputs: the JSON file {**payload, "provenance": ...} written via temp file and os.replace.
Claims: all (guards the evidence of every claim).
Spec: none (infrastructure).
"""
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from mu.provenance import COMMIT_RE, REQUIRED_KEYS


def write_result(path, payload, provenance):
    missing = [k for k in REQUIRED_KEYS if k not in provenance]
    if missing:
        raise ValueError(f"provenance is missing keys: {missing}")
    if not COMMIT_RE.fullmatch(str(provenance["commit"])):
        raise ValueError(f"provenance commit is not a 40-hex sha: {provenance['commit']!r}")
    if "provenance" in payload:
        raise ValueError("payload must not contain its own 'provenance' key")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prov = {**provenance, "ended_utc": datetime.now(timezone.utc).isoformat()}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({**payload, "provenance": prov}, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path
