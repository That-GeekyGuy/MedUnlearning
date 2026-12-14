# tests

Run on the GPU server: `tools/remote.sh run uv run pytest -q`.

| file | what it tests |
|---|---|
| `test_labels.py` | every folder has a `README.md` and every `.py` file has the five-line header docstring |
| `test_results.py` | `write_result` refuses incomplete provenance and writes atomically; `collect` fills every key |
| `test_raw.py` | `load_labels` accepts the fixture and refuses duplicate names, missing benign_malignant and inconsistent targets |
| `test_units.py` | exact-duplicate removal, pHash/NCC candidate pairs and placement-unit gluing on synthetic images |
| `test_partition.py` | whole-unit placement, split fractions and malignant rate, hospital IID/non-IID, shard cap, slices, seeds, manifest hash |
| `test_cache.py` | cache shape/dtype/index order, rows equal a fresh M1.4 decode, interrupted build resumes to identical bytes, incomplete cache refused, dedup selection |
| `test_model.py` | trainable count 1,130,673 and order, seeded one-logit head, theta0 save/load hash check, BatchNorm frozen in training mode, M4.5 augmentation draw, M1.1 tensor hash |
| `test_train.py` | tiny synthetic shard: only trainable parameters move, BN statistics unchanged, two runs bit-identical, resume equals full run, emptied slice still checkpointed and equals training without (Focus 3), cheap path equals gold, GPU determinism |
| `test_merge.py` | synthetic ingredients: add/remove exact, merge of identical ingredients, TIES worked example, remove+add equals from-scratch, two-level equals flat, uniform CPU equals GPU bit for bit, duplicate-key and empty-sum refusals, full_state composition |
| `test_revoke.py` | tiny two-shard manifest: revoke equals gold bit for bit (shard artifact, all four merges; closed-form re-merge within round-off), sequential revocations (earlier slice, same slice) equal gold under the union exclude, glued partner retrains the unit's shard (Focus 4), val/test/unknown raise NotInTrainPool and change nothing (Focus 2) |
| `test_evaluate.py` | metrics equal scikit-learn, hand-worked sensitivity at 95% specificity, identical models give diff 0 / lo = hi = 0, worse B gives hi < 0 and `no_worse` False, determinism, patient (not image) resampling, single-class redraw, pooled over seeds, predict on a module (eval, no BN update) and a callable |
| `test_head.py` | recipe B: Newton reaches grad norm < 1e-10 (also with no positive), certificate of the honest retrain >= 1,000x smaller than the not-unlearned head's and bound >= distance to the optimum, same bytes on repeated 1-thread runs and caller threads restored, revoke_head refits, records both certificates, keeps a cumulative exclude and refuses val/test/unknown without change, closed-form re-merge equals scratch, lambda ties to the smaller, features equal the pooled backbone and resume to identical bytes |
| `test_cli.py` | the pipeline CLI end to end on a tiny synthetic JPEG set (CPU): every stage writes results with provenance, withdrawals record the M6.5 fields, compare applies the acceptance rule, `decide` refuses B on doctored inputs (an interval with hi < 0, an uncertified withdrawal, B not faster, a missing cell), a killed train or revoke stage rerun gives the same results file (Focus 1), too little free space exits non-zero with no partial file (Focus 5) |
| `fixtures/` | small hand-made inputs |
