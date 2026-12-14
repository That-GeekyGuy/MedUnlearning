# mu

The Python library of MedUnlearning v2, written clean-room. One small module per pipeline stage.

| file | what it is |
|---|---|
| `__init__.py` | marks the folder as the package `mu` |
| `provenance.py` | `collect(...)` gathers the provenance block (commit, config hash, data hash, command, hardware incl. MIG profile, library versions, threads, seeds, UTC times, claim ids) |
| `results.py` | `write_result(path, payload, provenance)` writes a result JSON atomically and refuses incomplete provenance |
| `seeding.py` | `derive_seed(seed, *labels)`, the single source of every random stream (M1.1) |
| `hashing.py` | `tensor_sha256(d)`, the SHA-256 of a dict of named tensors used for theta0, ingredients and merged models (M1.1) |
| `model.py` | recipe A model (M3): `build_model(seed)` (theta0: ImageNet EfficientNet-B0 + seeded one-logit head), `from_state(theta0)`, `trainable_names`, `freeze`, `set_train_mode` (BatchNorm frozen), `save_theta0` / `load_theta0` (hash-checked); ImageNet weights cached in `data/torch`, sha256 checked |
| `augment.py` | `augment(x, image_name, seed, epoch)`: one of the 8 flips-and-90-degree-rotations keyed by name and epoch (M4.5) |
| `train.py` | `train_shard(shard, cache, labels, seed, device, *, theta0, start_slice, previous, exclude, on_checkpoint)`: slice-by-slice training with checkpoints, Fisher diagonal, ingredient (M4, resume for M6.2) |
| `merge.py` | `task_vector`, `RunningSum` (add/remove/delta, float64, tensor division), `merge(ingredients, theta0, method)` for uniform, weighted, Fisher and TIES density 0.2 (M5, M6.3); `apply_delta`, and `full_state(theta0, trainable)` to compose a loadable model state; `RunningSum` refuses a duplicate key and an empty sum |
| `revoke.py` | `revoke` (M6.2 cheap path: resume the shard's current version from the slice before the first newly withdrawn image, cumulative exclude), `gold` (M6.4: same shards from theta0), `remerge` (M6.3 closed form), `NotInTrainPool` (M6.1) |
| `evaluate.py` | `predict(model_or_head, names, cache, device, batch)` (eval, float32, no augmentation; nn.Module or callable on a normalised batch), `metrics` (AUROC, average-precision PR-AUC, sensitivity at 95% specificity), `paired_bootstrap` / `paired_bootstrap_pooled` (patient-level, one generator, redraw of single-class draws, M7), `no_worse` (hi >= 0) |
| `features.py` | recipe B features (M8.1): `backbone()` (ImageNet EfficientNet-B0, all eval), `extract_features(cache, names, device, out, batch)` (float32 (N,1280) pooled output, TF32 off, resumable by batch on disk), `open_features` (manifest-checked), CLI `python -m mu.features --cache data/cache --out data/features` |
| `head.py` | recipe B convex head (M8.2-M8.7): `train_head` (float64 Newton to grad norm < 1e-10, one thread), `certificate` (grad_norm, bound = grad_norm / lambda), `fisher`, `fit_shard` (ingredient), `revoke_head` (M6.1 refusals, cumulative exclude, refit from 0, new and previous certificates), `merge_heads`, `scores`, `select_lambda` (TIES val AUROC, ties to the smaller lambda) |
| `cli.py` | the pipeline CLI: `python -m mu.cli <stage> --config configs/foundations.yaml [--recipe A\|B] [--seed N] [--mode iid\|non_iid] [--sample N]`, stages `fetch-check`, `fingerprint`, `partition`, `cache`, `features`, `train`, `merge`, `revoke`, `evaluate`, `compare`, `pairs-summary`; each resumable (skips finished units), checks free space before writing, writes results via `write_result` |
| `data/` | the data layer: raw-file loading, fingerprints, placement units, the partition and the image cache (see `data/README.md`) |
