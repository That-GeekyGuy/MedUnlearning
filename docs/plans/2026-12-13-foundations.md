# MedUnlearning v2, project 1 (foundations) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new, fully labeled repository whose clean-room ML library runs recipe A and candidate B (certified convex head) on full ISIC 2020 on the college GPU server, and decides B by the owner's rule.

**Architecture:** Edit and commit on the laptop in `C:\Users\bansa\Documents\Projects\MedUnlearning-v2`; ship `HEAD` to the GPU server with `tools/remote.sh` and run every test and job there. One Python package `mu/` with small modules per pipeline stage; every stage writes results with a provenance block; `CLAIMS.md` indexes everything.

**Tech Stack:** Python 3.12, uv, PyTorch + torchvision (version pinned in Task 1 by the determinism test), numpy, pandas, scikit-learn, Pillow, imagehash, pytest. Server: H100 MIG 3g.40gb + Xeon 8480C.

**Spec:** `docs/superpowers/specs/2026-12-13-medunlearn-v2-foundations-design.md` (in the old repository; copied into v2 by Task 1).

## Global Constraints
- Clean-room: never open `.py`, `.sol`, `.sh` or test files of the old repository. Allowed sources: `docs/paper/*`, `docs/ARCHITECTURE.md`, `docs/WALKTHROUGH.md`, `docs/HANDOFF.md`, `configs/*.yaml`, old `CLAUDE.md`, the design's section 19, papers, library docs.
- Nothing runs on the laptop except editing, git and `tools/remote.sh`. Tests and jobs run on `ssh gpu`.
- Every number comes from a run of v2; old results are never copied in.
- Every folder has `README.md`; every `.py` starts with a header docstring containing the lines `Purpose:`, `Inputs:`, `Outputs:`, `Claims:`, `Spec:`.
- Every result JSON has a `provenance` block (commit, config hash, data hash, command, hardware incl. MIG profile, library versions, threads, seeds, start/end UTC, claim ids).
- Determinism: `torch.set_num_threads(1)`, `PYTHONHASHSEED=0`, seeded generators; divide by tensors, not Python scalars, in any merge.
- Recipe A values: 256 px; split 0.7/0.1/0.2 over placement units, stratified on has-any-malignant; 6 hospitals, IID and non-IID (Dirichlet alpha 0.5 over site x age band); shard 1,000 images, slack 1.02, 5 slices; EfficientNet-B0 ImageNet, trainable `features.7.`, `features.8.`, `classifier.`; BN eval frozen; flips + 90-degree rotations; AdamW lr 1e-4 wd 1e-4; batch 64; 4 epochs per slice; class-weighted; pHash Hamming <= 4 then NCC >= 0.98; TIES density 0.2.
- Metrics: AUROC headline, PR-AUC, sensitivity at 95% specificity; bootstrap 1,000; never accuracy.
- Acceptance rule: keep B only if the upper end of the paired-bootstrap 95% interval of AUROC(B) - AUROC(A) is not below 0 and B is better at a named other measure.
- Storage: raw data on `/scratch/isic` (wiped on restart); everything kept on `/workspace/v2` (100 GB total, shared with other folders).
- Commit locally, never push. Run the `ponytail` skill after each task is built.

## Review Focus
1. Container restart mid-job wipes `/scratch` and kills processes: every long job must resume from its last completed unit, and data must re-verify by hash (Tasks 3, 12).
2. A withdrawal request for a patient not in `train_pool` (val/test or unknown): refused with a clear error, nothing retrained (Task 9).
3. A withdrawal that empties a whole slice: the slice is skipped but still checkpointed, and later slices resume correctly (Task 7).
4. Two patients glued into one placement unit by a near-duplicate: withdrawing either patient retrains the shard holding the unit, and the unit never straddles splits (Tasks 5, 9).
5. `/workspace` near full: a job checks free space before writing and fails before leaving partial files (Task 12).

---

### Task 1: Repository, labeling enforcement, provenance, remote runner

**Files:**
- Create: `README.md`, `CLAIMS.md`, `GLOSSARY.md`, `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `.gitignore`
- Create: `docs/README.md`, `docs/design/2026-12-13-foundations-design.md` (copy of the spec), `docs/plans/2026-12-13-foundations.md` (copy of this plan)
- Create: `mu/__init__.py`, `mu/README.md`, `mu/provenance.py`, `mu/results.py`
- Create: `tools/README.md`, `tools/remote.sh`
- Create: `tests/README.md`, `tests/test_labels.py`, `tests/test_results.py`

**Interfaces:**
- Produces: `mu.provenance.collect(claims: list[str], config: dict, data_sha256: str, seeds: list[int], command: str) -> dict`
- Produces: `mu.results.write_result(path: Path, payload: dict, provenance: dict) -> Path` (atomic write; raises `ValueError` if a provenance key is missing)
- Produces: `tools/remote.sh sync` (git archive HEAD -> `/workspace/v2`, prints sha256 both sides) and `tools/remote.sh run <cmd...>` (sync, then run in `/workspace/v2` with the venv, `PYTHONHASHSEED=0`, 1 thread)

- [ ] **Step 1:** `git init` the new repo; write the root files. `CLAIMS.md` lists every claim id from the old `docs/paper/outline.md` (S1-S10, C1-C7, X1-X9) with plain statement and status `not run`, plus `B1 certified convex head` for this project. `GLOSSARY.md` defines shard, slice, ingredient, soup/merge, revocation, gold, placement unit, recipe A, recipe B, certificate, LiRA, provenance.
- [ ] **Step 2: Write failing tests**
```python
def test_every_folder_has_readme(): ...      # walk repo, skip .git/.venv/data/__pycache__; missing -> fail listing paths
def test_every_py_has_header():              # first docstring contains all of:
    REQUIRED = ["Purpose:", "Inputs:", "Outputs:", "Claims:", "Spec:"]
def test_write_result_refuses_missing_provenance(tmp_path):
    with pytest.raises(ValueError): write_result(tmp_path/"r.json", {"x": 1}, {"commit": "abc"})
def test_write_result_roundtrip(tmp_path):
    p = write_result(tmp_path/"r.json", {"x": 1}, collect(["B1"], {"a": 1}, "d"*64, [0], "cmd"))
    assert json.loads(p.read_text())["provenance"]["claims"] == ["B1"]
```
- [ ] **Step 3:** `tools/remote.sh run uv run pytest -q tests/test_labels.py tests/test_results.py` -> FAIL (modules missing).
- [ ] **Step 4:** Implement `collect` (reads `git rev-parse HEAD` from the shipped `COMMIT` file, `nvidia-smi --query-gpu=name`, MIG profile from `nvidia-smi -L`, `platform`, `torch.__version__`, `torch.get_num_threads()`, UTC time) and `write_result` (temp file + `os.replace`). Pin torch/torchvision in `pyproject.toml` to the newest pair that imports and sees CUDA on the server; record the choice in `docs/README.md`.
- [ ] **Step 5:** `tools/remote.sh run uv run pytest -q` -> PASS.
- [ ] **Step 6:** Commit `chore: repository skeleton, labeling tests, provenance, remote runner`. Run `ponytail` on the diff.

### Task 2: Method specification (clean-room source of truth)

**Files:**
- Create: `docs/method/README.md`, `docs/method/M1-data.md`, `M2-partition.md`, `M3-model.md`, `M4-training.md`, `M5-merge.md`, `M6-revocation.md`, `M7-evaluation.md`, `M8-convex-head.md`

**Interfaces:**
- Produces: section ids `M1`..`M8`; every later source header's `Spec:` line cites one of them.

- [ ] **Step 1:** Write each section from the allowed sources only, with the exact values of Global Constraints. Where the sources are silent (resize filter, NCC on which pixels, slice assignment order, Fisher estimator, TIES sign election details, bootstrap resampling unit), write the choice and mark it `Builder's choice`.
- [ ] **Step 2:** M8 defines B: frozen EfficientNet-B0 (all layers eval), 1280-d pooled features, per-shard L2-regularised logistic regression (bias unregularised), Newton in float64 to gradient norm < 1e-10, lambda grid {1e-4, 1e-3, 1e-2, 1e-1} chosen on val AUROC, class weighting as A; certificate = gradient norm on retained data / lambda; merges applied to head weights only; revocation = retrain the shard's head without the patient.
- [ ] **Step 3:** Add `docs/method/sources.md`: for each section, the allowed documents it was written from; and the disclosure paragraph from the spec section 4.1.
- [ ] **Step 4:** Commit `docs: method specification M1-M8`. Run `ponytail` on it.

### Task 3: Data acquisition and verification

**Files:**
- Create: `data/README.md` (data never committed; explains layout), `tools/fetch_isic2020.sh`, `data/MANIFEST.sha256`
- Create: `mu/data/__init__.py`, `mu/data/README.md`, `mu/data/raw.py`
- Test: `tests/test_raw.py`, `tests/fixtures/README.md`, `tests/fixtures/gt_small.csv`

**Interfaces:**
- Produces: `mu.data.raw.load_labels(csv: Path) -> pd.DataFrame` (columns image_name, patient_id, lesion_id, sex, age_approx, anatom_site_general_challenge, diagnosis, benign_malignant, target)
- Produces: `mu.data.raw.image_path(root: Path, image_name: str) -> Path`

- [ ] **Step 1: Failing tests**
```python
def test_labels_fixture_loads(): df = load_labels(FIX/"gt_small.csv"); assert df.image_name.is_unique
def test_target_must_match_benign_malignant(tmp_path):  # flip one target -> ValueError
def test_duplicate_image_name_rejected(tmp_path): ...  # -> ValueError
```
- [ ] **Step 2:** Run on server -> FAIL. **Step 3:** implement. **Step 4:** PASS.
- [ ] **Step 5:** `tools/fetch_isic2020.sh`: aria2c `-c -x 16` from `https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_JPEG.zip` (24,707,698,022 bytes) and `ISIC_2020_Training_GroundTruth_v2.csv`; verify size, then sha256 against `data/MANIFEST.sha256` (written on the first verified download and committed); unzip to `/scratch/isic/jpeg/`; assert 33,126 JPEGs and 33,126 csv rows. Idempotent.
- [ ] **Step 6:** Run it on the server; commit the manifest. Commit `feat: ISIC 2020 fetch and label loading`. `ponytail`.

### Task 4: Fingerprints and placement units

**Files:**
- Create: `mu/data/fingerprint.py`, `mu/data/units.py`
- Test: `tests/test_units.py`

**Interfaces:**
- Produces: `fingerprint(paths: list[Path], workers: int) -> pd.DataFrame` (image_name, sha256, phash)
- Produces: `drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame` (keeps lexicographically first image_name per sha256)
- Produces: `placement_units(df: pd.DataFrame, pixels: Callable[[str], np.ndarray], max_hamming: int = 4, ncc_threshold: float = 0.98) -> pd.Series` (unit id per image_name; patients glued by a confirmed cross-patient pair share a unit)

- [ ] **Step 1: Failing tests** with synthetic images: identical bytes -> one kept (first name); pHash-close pair with NCC 0.99 across two patients -> same unit for all images of both patients; pHash-close pair with NCC 0.90 -> separate units; same-patient pairs never create cross-unit links; result deterministic.
- [ ] **Steps 2-4:** fail, implement, pass. **Step 5:** commit `feat: fingerprints and placement units`. `ponytail`.

### Task 5: Splits, hospitals, shards, slices

**Files:**
- Create: `mu/data/partition.py`
- Test: `tests/test_partition.py`

**Interfaces:**
- Produces: `split_units(units: pd.DataFrame, seed: int, fractions=(0.7, 0.1, 0.2)) -> dict[str, list[str]]` (train_pool/val/test -> unit ids)
- Produces: `assign_hospitals(units: pd.DataFrame, n: int = 6, mode: str, alpha: float = 0.5, seed: int) -> dict[str, list[str]]`
- Produces: `pack_shards(units: pd.DataFrame, size: int = 1000, slack: float = 1.02, n_slices: int = 5, seed: int) -> list[Shard]` where `Shard = {"id": str, "hospital": str, "slices": list[list[str]]}` (image names)
- Produces: `Manifest` JSON writer `write_manifest(path, splits, hospitals, shards, provenance)`

- [ ] **Step 1: Failing tests:** no patient or unit in two splits, hospitals, shards or slices; split fractions within 0.01 of target by images; malignant-unit rate within 0.01 across splits; every shard <= 1020 images; same seed -> identical manifest; non-IID differs from IID; a glued unit lands wholly in one slice (Review Focus 4).
- [ ] **Steps 2-5:** fail, implement, pass, commit `feat: splits, hospitals, shards`. `ponytail`.

### Task 6: 256 px image cache

**Files:**
- Create: `mu/data/cache.py`
- Test: `tests/test_cache.py`

**Interfaces:**
- Produces: `build_cache(paths: list[Path], out: Path, size: int = 256, workers: int) -> Path` (uint8 memmap `(N,256,256,3)` + `index.csv` image_name -> row; resumable by row ranges)
- Produces: `open_cache(out: Path) -> tuple[np.memmap, dict[str, int]]`

- [ ] **Step 1: Failing tests:** shape/dtype; row of image equals a fresh decode with the M1 resize rule; interrupted build (stop after half) resumes to the same bytes as an uninterrupted one.
- [ ] **Steps 2-5:** fail, implement, pass, commit. Build the full cache on the server into `/workspace/v2/data/cache/` (about 6.5 GB) and record its sha256 in `data/MANIFEST.sha256`. `ponytail`.

### Task 7: Recipe A model and shard training

**Files:**
- Create: `mu/model.py`, `mu/train.py`, `mu/augment.py`
- Test: `tests/test_model.py`, `tests/test_train.py`

**Interfaces:**
- Produces: `build_model(seed: int) -> nn.Module`; `trainable_names(model) -> list[str]`; `freeze(model) -> nn.Module`
- Produces: `augment(x: Tensor, image_name: str, seed: int, epoch: int) -> Tensor` (flip/rot90 keyed by name, seed, epoch)
- Produces: `train_shard(shard: Shard, cache, labels: dict[str,int], seed: int, device: str, start_slice: int = 0, state: dict | None = None, exclude: set[str] = frozenset(), on_checkpoint=None) -> Ingredient` with `Ingredient = {"shard": str, "weights": dict[str, Tensor], "checkpoints": list[dict], "sha256": str}`

- [ ] **Step 1: Failing tests (tiny: 2 slices x 8 images, 1 epoch, CPU, 1 thread):** only trainable params change; BN running stats unchanged; two runs bit-identical; resuming from slice 1's checkpoint equals the full run; `exclude` that empties a slice still yields a checkpoint for it and the same result as training without those images (Review Focus 3).
- [ ] **Steps 2-5:** fail, implement, pass, commit `feat: recipe A model and shard training`. `ponytail`.

### Task 8: Merges

**Files:**
- Create: `mu/merge.py`
- Test: `tests/test_merge.py`

**Interfaces:**
- Produces: `task_vector(ing, theta0) -> Tensor`; `RunningSum.add(key, tau, weight)`, `.remove(key, tau, weight)`, `.delta() -> Tensor`
- Produces: `merge(ingredients, theta0, method: str, **kw) -> dict[str, Tensor]` for `uniform`, `weighted`, `fisher`, `ties` (density 0.2)

- [ ] **Step 1: Failing tests:** add then remove restores the sum exactly; merging k identical ingredients returns that ingredient for every method; TIES on a hand-worked 6-element example matches the M5 definition; uniform merge on CPU equals GPU bit for bit (tensor division).
- [ ] **Steps 2-5:** fail, implement, pass, commit. `ponytail`.

### Task 9: Recipe A revocation and gold

**Files:**
- Create: `mu/revoke.py`
- Test: `tests/test_revoke.py`

**Interfaces:**
- Produces: `revoke(manifest, patient_id: str, ingredients: dict, cache, labels, seed, device) -> RevocationResult` (`{"patient", "shards": [...], "new_ingredients": {...}, "seconds": float}`); raises `NotInTrainPool` for val/test/unknown patients (Review Focus 2)
- Produces: `gold(manifest, patient_id, ...) -> dict` (retrain affected shards from theta0 without the patient)

- [ ] **Step 1: Failing tests (tiny config, CPU, 1 thread):** revoke equals gold bit for bit for the shard weights and for the uniform and TIES merges; withdrawing a patient glued with another retrains the unit's shard; val/test/unknown patient raises `NotInTrainPool` and changes nothing.
- [ ] **Steps 2-5:** fail, implement, pass, commit. `ponytail`.

### Task 10: Evaluation and the paired bootstrap

**Files:**
- Create: `mu/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `predict(model_or_head, split_images, cache) -> np.ndarray`; `metrics(y, p) -> {"auroc", "pr_auc", "sens_at_spec95"}`
- Produces: `paired_bootstrap(y, p_a, p_b, n: int = 1000, seed: int = 0, unit: np.ndarray | None = None) -> {"diff", "lo", "hi"}` (resample by `unit` when given, per M7)
- Produces: `no_worse(boot: dict) -> bool` (AUROC half of the owner's rule: True iff `boot["hi"] >= 0`; the "better at something else" half is decided in Task 12's report)

- [ ] **Step 1: Failing tests:** metrics equal scikit-learn on a fixed vector; `sens_at_spec95` on a hand-worked case; bootstrap of identical predictions gives diff 0 and lo = hi = 0; a clearly worse B gives `hi < 0` and `no_worse` False; deterministic for a seed.
- [ ] **Steps 2-5:** fail, implement, pass, commit. `ponytail`.

### Task 11: Recipe B, certified convex head

**Files:**
- Create: `mu/features.py`, `mu/head.py`
- Test: `tests/test_head.py`

**Interfaces:**
- Produces: `extract_features(cache, image_names, device) -> np.ndarray` (float32, (N,1280), backbone fully eval, resumable to `/workspace/v2/data/features/`)
- Produces: `train_head(F: np.ndarray, y: np.ndarray, lam: float, class_weighted: bool = True) -> np.ndarray` (float64, 1281 incl. bias; Newton to grad norm < 1e-10)
- Produces: `certificate(w, F, y, lam) -> {"grad_norm", "bound"}`; `revoke_head(...)` mirroring `revoke` for B

- [ ] **Step 1: Failing tests (synthetic separable-ish data):** trained head has grad norm < 1e-10; certificate of the honest retrain after removing 3 rows is at least 1,000x smaller than of the not-unlearned head; `bound >= ||w - w_star||` for both; same inputs give identical bytes on CPU at 1 and 4 threads (float64 path).
- [ ] **Steps 2-5:** fail, implement, pass, commit. `ponytail`.

### Task 12: Full ISIC 2020 runs and the A-vs-B decision

**Files:**
- Create: `mu/cli.py`, `configs/README.md`, `configs/foundations.yaml`, `results/README.md`, `experiments/README.md`, `experiments/INDEX.md`, `experiments/001-convex-head/README.md`, `experiments/001-convex-head/REPORT.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: `python -m mu.cli <stage> --config configs/foundations.yaml [--recipe A|B] [--seed N] [--mode iid|non_iid]` with stages `fetch-check`, `fingerprint`, `partition`, `cache`, `features`, `train`, `merge`, `revoke --sample 20`, `evaluate`, `compare`. Every stage is resumable, checks `shutil.disk_usage("/workspace").free` against its estimated need before writing (Review Focus 5), and writes results via `write_result`.

- [ ] **Step 1: Failing tests:** each stage on the tiny fixture end to end (CPU); a stage killed mid-way and rerun produces the same results file (Review Focus 1); a stage with insufficient free space (monkeypatched) exits non-zero and leaves no partial file.
- [ ] **Steps 2-4:** fail, implement, pass, commit.
- [ ] **Step 5:** On the server, in `tmux`, run seeds 0-2 x {iid, non_iid} x {A, B}: partition, train, merge (ties, fisher, uniform, weighted), 20 sampled withdrawals per cell, evaluate on test. Verify every result file has provenance.
- [ ] **Step 6:** `compare`: paired bootstrap B vs A per merge method, pooled over seeds; name the other measure (withdrawal seconds and certificate availability); write `experiments/001-convex-head/REPORT.md` with the decision by the rule, and update `CLAIMS.md` (B1 status) and `experiments/INDEX.md` (parked ideas listed as not run).
- [ ] **Step 7:** Sanity comparison of A against the old reported numbers in the old `docs/paper/outline.md`: a table of differences with likely causes, labeled "reference only, not evidence".
- [ ] **Step 8:** Commit `results: foundations runs and convex-head decision`. Run `ponytail`, then `ponytail-audit` on the whole repository, then superpowers:requesting-code-review. Fix findings, re-run tests on the server.
