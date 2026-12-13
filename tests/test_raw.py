"""Tests for raw label loading.

Purpose: check load_labels accepts the fixture and refuses duplicates and inconsistent targets.
Inputs: tests/fixtures/gt_small.csv and edited copies of it.
Outputs: pass/fail.
Claims: none (infrastructure).
Spec: M1.3
"""
from pathlib import Path

import pytest

from mu.data.raw import COLUMNS, image_path, load_labels

FIX = Path(__file__).parent / "fixtures"


def test_labels_fixture_loads():
    df = load_labels(FIX / "gt_small.csv")
    assert df.image_name.is_unique and list(df.columns) == COLUMNS and len(df) == 6
    assert df.sex.isna().sum() == 1  # missing metadata stays missing, never imputed


def _edit(tmp_path, old, new):
    p = tmp_path / "gt.csv"
    p.write_text((FIX / "gt_small.csv").read_text().replace(old, new, 1))
    return p


def test_target_must_match_benign_malignant(tmp_path):
    with pytest.raises(ValueError, match="malignant"):
        load_labels(_edit(tmp_path, "melanoma,malignant,1", "melanoma,malignant,0"))


def test_benign_malignant_must_be_present(tmp_path):
    with pytest.raises(ValueError, match="'benign' or 'malignant'"):
        load_labels(_edit(tmp_path, "unknown,benign,0", "unknown,,0"))


def test_target_must_be_binary(tmp_path):
    with pytest.raises(ValueError, match="0 or 1"):
        load_labels(_edit(tmp_path, "unknown,benign,0", "unknown,benign,2"))


def test_duplicate_image_name_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_labels(_edit(tmp_path, "ISIC_0000002", "ISIC_0000001"))


def test_image_path(tmp_path):
    assert image_path(tmp_path, "ISIC_1") == tmp_path / "ISIC_1.jpg"
