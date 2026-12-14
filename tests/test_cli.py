"""Tests for the pipeline CLI (mu.cli) on a tiny synthetic data set, end to end on CPU.

Purpose: check that every stage (fetch-check, fingerprint, partition, cache, features, train, merge, revoke, evaluate, compare) runs end to end and writes result files with provenance; that a stage killed mid-way (train after one shard, revoke after one withdrawal) and rerun gives the same results file as an uninterrupted run (Review Focus 1); that the decision rule refuses B when any AUROC interval has hi < 0, a withdrawal is uncertified, or B is not faster; that a stage with too little free space exits non-zero and leaves no partial file (Review Focus 5); and that withdrawals record the M6.5 fields.
Inputs: 120 synthetic JPEGs (40 patients, one cross-patient exact duplicate, one cross-patient near duplicate) and a labels csv written into tmp_path; a config with tiny sizes (32 px, shards of 6 images, 1 epoch, CPU).
Outputs: pass/fail.
Claims: all (the pipeline that produces every result file of this project).
Spec: M1-M8 (the CLI chains them); Review Focus 1 and 5
"""
import copy
import hashlib
import json
import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import mu.cli
from mu.cli import _summary, decide, main

SITES = ["torso", "head/neck", "lower extremity", "upper extremity"]
COLUMNS = ["image_name", "patient_id", "lesion_id", "sex", "age_approx", "anatom_site_general_challenge",
           "diagnosis", "benign_malignant", "target"]


def _dataset(root: Path):
    """40 patients x 3 images of seeded noise; image 119 is a byte copy of image 0 (patient 39 vs patient 0) and
    image 118 a slightly brightened copy of image 3 (patient 39 vs patient 1)."""
    rng = np.random.default_rng(0)
    jpeg = root / "jpeg"
    jpeg.mkdir(parents=True)
    rows = []
    for i in range(120):
        name, pat = f"ISIC_{i:07d}", f"IP_{i // 3:07d}"
        t = int(rng.random() < 0.25)
        rows.append([name, pat, f"IL_{i:07d}", "male", float(20 + 10 * ((i // 3) % 6)), SITES[(i // 3) % 4],
                     "unknown", "malignant" if t else "benign", t])
        if i in (118, 119):
            continue
        Image.fromarray(rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)).save(jpeg / f"{name}.jpg", quality=95)
    shutil.copyfile(jpeg / "ISIC_0000000.jpg", jpeg / "ISIC_0000119.jpg")
    rows[119][-1], rows[119][-2] = rows[0][-1], rows[0][-2]  # exact duplicates must agree on the label
    im = np.asarray(Image.open(jpeg / "ISIC_0000003.jpg")).astype(np.int16)
    Image.fromarray(np.clip(im + 2, 0, 255).astype(np.uint8)).save(jpeg / "ISIC_0000118.jpg", quality=95)
    csv = root / "gt.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(csv, index=False)
    sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    (root / "MANIFEST.sha256").write_text(f"{sha}  gt_v2.csv\n")
    return csv, jpeg


def _config(root: Path, data: Path, runs: str = "runs", results: str = "results") -> Path:
    cfg = {
        "paths": {"labels": str(data / "gt.csv"), "jpeg": str(data / "jpeg"), "manifest": str(data / "MANIFEST.sha256"),
                  "cache": str(data / "cache"), "features": str(data / "features"), "runs": str(root / runs),
                  "results": str(root / results), "disk": str(root)},
        "data": {"n_images": 120, "image_size": 32, "max_hamming": 4, "ncc_threshold": 0.98, "workers": 2},
        "partition": {"seeds": [0], "modes": ["iid", "non_iid"], "shard_size": 6, "min_images": 1, "subsample": None},
        "train": {"device": "cpu", "epochs": 1, "batch_size": 4},
        "merges": ["ties", "fisher", "uniform", "weighted"],
        "revoke": {"sample": 2},
        "head": {"grid": [1e-2, 1e-1]},
        "bootstrap": {"n": 50, "seed": 0},
        "disk_gb": {"reserve": 0, "fetch-check": 0, "fingerprint": 0.001, "cache": 0.001, "features": 0.001,
                    "partition": 0.001, "train": 0.001, "merge": 0.001, "evaluate": 0.001, "revoke": 0.001,
                    "compare": 0.001},
    }
    path = root / f"config_{runs}.yaml"
    path.write_text(json.dumps(cfg, indent=1))
    return path


def _strip(x):
    """Drop what legitimately differs between two runs: provenance, wall-clock seconds, file paths."""
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("provenance", "path") and "seconds" not in k}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _load(p):
    return json.loads(Path(p).read_text())


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    _dataset(root / "data")
    cfg = _config(root, root / "data")
    for stage in ("fetch-check", "fingerprint", "cache", "features", "partition", "train", "merge", "evaluate"):
        assert main([stage, "--config", str(cfg)]) == 0
    assert main(["revoke", "--config", str(cfg), "--sample", "2"]) == 0
    assert main(["compare", "--config", str(cfg)]) == 0
    return root, cfg


def test_every_stage_writes_results_with_provenance(run):
    root, _ = run
    res = root / "results"
    expected = ["data/fetch_check.json", "data/units.json", "data/cache.json", "data/features.json", "compare.json"]
    for cell in ("seed0_iid", "seed0_non_iid"):
        expected.append(f"{cell}/partition.json")
        expected += [f"{cell}/{r}/{s}.json" for r in "AB" for s in ("train", "merge", "evaluate", "revoke")]
    for rel in expected:
        d = _load(res / rel)
        assert d["provenance"]["commit"] and d["provenance"]["claims"], rel
    units = _load(res / "data/units.json")
    assert units["n_raw"] == 120 and units["n_kept"] == 119 and units["exact_duplicate_images_dropped"] == 1
    assert units["exact_duplicate_groups"] == 1 and units["cross_patient_exact_duplicate_glue_pairs"] == 1
    assert units["linked_pairs"] >= 1 and units["glued_units"] >= 1


def test_revoke_records_m65_fields(run):
    root, _ = run
    a = _load(root / "results/seed0_iid/A/revoke.json")
    assert len(a["withdrawals"]) == 2
    for w in a["withdrawals"]:
        assert w["shard_sha256_equal"] is True
        assert 0 <= w["fraction_retrained"] <= 1
        assert {"cheap_total", "gold_total", "fisher_cheap", "fisher_gold", "remerge"} <= set(w["seconds"])
        for m in ("ties", "fisher", "uniform", "weighted"):
            c = w["merges"][m]
            assert {"equal", "l2", "agreement", "auroc_diff"} <= set(c)
            assert c["l2"] < 1e-6 and c["agreement"] == 1.0
    b = _load(root / "results/seed0_iid/B/revoke.json")
    for w in b["withdrawals"]:
        assert w["certificate"]["new"]["grad_norm"] < 1e-10
        assert w["certificate"]["previous"]["grad_norm"] > w["certificate"]["new"]["grad_norm"]
    # the same patients are withdrawn under both recipes (paired timings)
    assert [w["patient"] for w in a["withdrawals"]] == [w["patient"] for w in b["withdrawals"]]


def test_compare_applies_the_rule(run):
    root, _ = run
    c = _load(root / "results/compare.json")
    for mode in ("iid", "non_iid"):
        for m in ("ties", "fisher", "uniform", "weighted"):
            boot = c["auroc"][mode][m]
            assert boot["lo"] <= boot["hi"] and boot["no_worse"] == (boot["hi"] >= 0)
    assert c["decision"]["keep_b"] == (c["decision"]["auroc_no_worse_everywhere"] and c["decision"]["other_measure_better"])


def test_killed_stage_rerun_gives_same_result(run, monkeypatch):
    root, cfg = run
    cfg2 = _config(root, root / "data", runs="runs_kill", results="results_kill")
    shutil.copytree(root / "runs" / "units", root / "runs_kill" / "units")
    assert main(["partition", "--config", str(cfg2), "--seed", "0", "--mode", "iid"]) == 0
    real, calls = mu.cli.train_shard, []

    def dying(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt("simulated kill")
        return real(*a, **k)

    monkeypatch.setattr(mu.cli, "train_shard", dying)
    with pytest.raises(KeyboardInterrupt):
        main(["train", "--config", str(cfg2), "--recipe", "A", "--seed", "0", "--mode", "iid"])
    assert not (root / "results_kill/seed0_iid/A/train.json").exists()
    monkeypatch.setattr(mu.cli, "train_shard", real)
    assert main(["train", "--config", str(cfg2), "--recipe", "A", "--seed", "0", "--mode", "iid"]) == 0
    got = _strip(_load(root / "results_kill/seed0_iid/A/train.json"))
    assert got == _strip(_load(root / "results/seed0_iid/A/train.json"))


def test_insufficient_space_fails_without_partial_file(run, monkeypatch):
    root, _ = run
    cfg3 = _config(root, root / "data", runs="runs_full", results="results_full")
    shutil.copytree(root / "runs" / "units", root / "runs_full" / "units")
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(mu.cli.shutil, "disk_usage", lambda p: Usage(100, 100, 0))
    with pytest.raises(SystemExit) as e:
        main(["partition", "--config", str(cfg3), "--seed", "0", "--mode", "iid"])
    assert e.value.code not in (0, None)
    assert not (root / "results_full/seed0_iid/partition.json").exists()
    assert not (root / "runs_full/seed0_iid/manifest.json").exists()


def _boot(hi):
    return {"diff": 0.0, "lo": min(hi, 0.0) - 0.01, "hi": hi, "no_worse": hi >= 0}


def _auroc(bad_hi=None):
    out = {mode: {m: _boot(0.01) for m in ("ties", "fisher", "uniform", "weighted")} for mode in ("iid", "non_iid")}
    if bad_hi is not None:
        out["non_iid"]["ties"] = _boot(bad_hi)
    return out


def test_decide_keeps_b_only_when_every_part_holds():
    fast, slow = [10.0, 11.0, 12.0], [1.0, 1.0, 1.0]
    assert decide(_auroc(), fast, slow, 3, [])["keep_b"] is True
    assert decide(_auroc(bad_hi=-0.001), fast, slow, 3, [])["keep_b"] is False  # one interval below 0
    d = decide(_auroc(), fast, slow, 2, [])  # one withdrawal not certified
    assert d["certificate"]["better"] is False and d["keep_b"] is False
    d = decide(_auroc(), fast, [20.0, 20.0, 20.0], 3, [])  # B not faster
    assert d["withdrawal_seconds"]["better"] is False and d["keep_b"] is False
    assert decide(_auroc(), fast, slow, 3, ["seed1_iid"])["keep_b"] is False  # a cell missing


def test_uncertified_withdrawals_are_not_counted():
    def w(new, prev):
        return {"merges": {}, "seconds": {"withdrawal": 1.0},
                "certificate": {"new": {"grad_norm": new}, "previous": {"grad_norm": prev}}}
    rows = [w(1e-11, 1e-3), w(2e-10, 1e-3), w(1e-11, 1e-12)]  # honest; gradient too large; previous not larger
    assert _summary(rows, "B")["certified"] == 1


def test_killed_revoke_rerun_gives_same_result(run, monkeypatch):
    root, _ = run
    cfg4 = _config(root, root / "data", runs="runs_rk", results="results_rk")
    shutil.copytree(root / "runs", root / "runs_rk")
    shutil.copytree(root / "results", root / "results_rk")
    shutil.rmtree(root / "runs_rk/seed0_iid/A/revoke")
    (root / "results_rk/seed0_iid/A/revoke.json").unlink()
    real, calls = mu.cli._withdraw_a, []

    def dying(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt("simulated kill")
        return real(*a, **k)

    args = ["revoke", "--config", str(cfg4), "--recipe", "A", "--seed", "0", "--mode", "iid", "--sample", "2"]
    monkeypatch.setattr(mu.cli, "_withdraw_a", dying)
    with pytest.raises(KeyboardInterrupt):
        main(args)
    assert (root / "runs_rk/seed0_iid/A/revoke/00.json").exists()
    assert not (root / "runs_rk/seed0_iid/A/revoke/01.json").exists()
    assert not (root / "results_rk/seed0_iid/A/revoke.json").exists()
    monkeypatch.setattr(mu.cli, "_withdraw_a", real)
    assert main(args) == 0
    got = _strip(_load(root / "results_rk/seed0_iid/A/revoke.json"))
    assert got == _strip(_load(root / "results/seed0_iid/A/revoke.json"))


def test_resume_skips_matching_files_and_refuses_other_config(run, tmp_path):
    root, cfg = run
    part = root / "results/seed0_iid/partition.json"
    before = part.read_bytes()
    assert main(["partition", "--config", str(cfg), "--seed", "0", "--mode", "iid"]) == 0  # same config: skipped
    assert part.read_bytes() == before
    other = json.loads(Path(cfg).read_text())
    other["bootstrap"]["n"] = 51  # a different config over the same folders
    cfg_other = tmp_path / "other.yaml"
    cfg_other.write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="config_sha256"):
        main(["partition", "--config", str(cfg_other), "--seed", "0", "--mode", "iid"])
    assert part.read_bytes() == before


def test_done_checks_commit_and_withdrawn_patient(run, tmp_path):
    from mu.cli import Ctx
    from mu.results import write_result
    _, cfg = run
    ctx = Ctx(cfg, [])
    f = tmp_path / "00.json"
    assert ctx.done(f) is False
    write_result(f, {"patient": "IP_1"}, ctx.prov(["B1"], "d" * 64, [0]))
    assert ctx.done(f, patient="IP_1") is True
    with pytest.raises(SystemExit, match="patient"):
        ctx.done(f, patient="IP_2")
    stale = _load(f)
    stale["provenance"]["commit"] = "0" * 40
    f.write_text(json.dumps(stale))
    with pytest.raises(SystemExit, match="commit"):
        ctx.done(f, patient="IP_1")
