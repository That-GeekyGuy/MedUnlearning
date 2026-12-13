"""Tests for result writing and provenance collection.

Purpose: prove write_result refuses incomplete provenance, writes atomically, and collect fills every key.
Inputs: temporary directories from pytest; the shipped COMMIT file or git checkout for the commit hash.
Outputs: pass/fail.
Claims: none (infrastructure; supports every claim by guaranteeing provenance).
Spec: none (infrastructure).
"""
import json
import re

import pytest

from mu.provenance import REQUIRED_KEYS, collect
from mu.results import write_result


def _prov():
    return collect(["B1"], {"a": 1}, "d" * 64, [0], "cmd")


def test_write_result_refuses_missing_provenance(tmp_path):
    with pytest.raises(ValueError):
        write_result(tmp_path / "r.json", {"x": 1}, {"commit": "abc"})
    assert not (tmp_path / "r.json").exists()


def test_write_result_roundtrip(tmp_path):
    p = write_result(tmp_path / "r.json", {"x": 1}, _prov())
    data = json.loads(p.read_text())
    assert data["provenance"]["claims"] == ["B1"]
    assert data["x"] == 1
    assert list(tmp_path.iterdir()) == [p]  # no temp file left behind


def test_collect_fills_every_key():
    prov = _prov()
    assert set(REQUIRED_KEYS) <= set(prov)
    assert re.fullmatch(r"[0-9a-f]{40}", prov["commit"])
    assert prov["threads"] >= 1
    assert prov["data_sha256"] == "d" * 64
    assert prov["seeds"] == [0]
    assert prov["started_utc"] <= prov["ended_utc"]


def test_write_result_rejects_unknown_commit(tmp_path):
    with pytest.raises(ValueError):
        write_result(tmp_path / "r.json", {"x": 1}, {**_prov(), "commit": "unknown"})
