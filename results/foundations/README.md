# results/foundations

Project 1 runs on full ISIC 2020 (`configs/foundations.yaml`, seeds 0, 1, 2, IID and non-IID). Written on the GPU
server by `tools/run_foundations.sh` (`python -m mu.cli <stage>`) to `/workspace/v2/data/runs/foundations/results/`
and copied here unchanged (`scp`; the sha256 of every file is the same on both sides). Each file carries its own
`provenance` block. Large artifacts (fingerprints, units, partition manifests, ingredients with slice checkpoints,
merged models, test scores) stay on the server under `/workspace/v2/data/runs/foundations/` and are referenced here
by sha256.

| file or folder | what it is | written by stage |
|---|---|---|
| `data/fetch_check.json` | labels csv sha256 equals `data/MANIFEST.sha256`; 33,126 rows and JPEGs with matching names; patient and malignant counts | `fetch-check` |
| `data/units.json` | exact-duplicate groups and images dropped, cross-patient glue pairs, pHash candidate pairs, NCC-confirmed (linked) pairs, units, glued units; sha256 of `fingerprints.csv`, `pairs.csv`, `units.csv`; seconds | `fingerprint` |
| `data/cache.json` | 256 px cache: image count and sha256 (equal to the manifest line) | `cache` |
| `data/features.json` | recipe B features: count, dimension, sha256 (equal to the manifest line) | `features` |
| `seed{s}_{mode}/partition.json` | per (seed, mode): `partition_sha256`, manifest file sha256 and server path, images / malignant / units / patients per split, per hospital, images per shard, overflow, non-IID attempt | `partition` |
| `seed{s}_{mode}/{A,B}/train.json` | A: theta0 tensor sha256 and per shard sha256, images, seconds (slices, Fisher). B: chosen lambda, val AUROC per lambda, per shard sha256, images, certificate | `train` |
| `seed{s}_{mode}/{A,B}/merge.json` | tensor sha256 and seconds of the four merges (TIES, Fisher, uniform, weighted) | `merge` |
| `seed{s}_{mode}/{A,B}/evaluate.json` | test AUROC, PR-AUC, sensitivity at 95% specificity per merge; test image, malignant and patient counts; tensor sha256 of the stored test scores | `evaluate` |
| `seed{s}_{mode}/{A,B}/revoke.json` | 20 sampled single-patient withdrawals. A: cheap path vs gold (shard sha256 equal, per merge torch.equal, L2, test prediction agreement, AUROC difference), slice k, fraction of the shard retrained, seconds (cheap path, gold, Fisher pass of each, re-merge per method). B: new and previous certificates, closed-form re-merge vs from-scratch merge per method, seconds (refit, re-merge). Plus a summary | `revoke` |
| `compare.json` | paired patient-level bootstrap of AUROC(B) - AUROC(A) per mode and merge, pooled over seeds; per-cell metrics; the pre-registered other measures (withdrawal seconds, certificates) and the decision | `compare` |
