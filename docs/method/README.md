# docs/method

The method specification of MedUnlearning v2: the single source of truth that every piece of code is written from.
It was written clean-room, from the allowed written sources only (never the old code); `sources.md` says which
document each section came from. Every source file's header names the section it implements in its `Spec:` line, for
example `Spec: M4.8`.

Where the sources are silent, the section states the choice made and marks it with a line starting
`Builder's choice:` plus a one-line reason. The owner may overrule any of them; a change to this folder comes before
the matching change in code.

## Reading order

Read M1 to M7 in order for recipe A (the baseline), then M8 for recipe B (the candidate improvement).

| file | what it is |
|---|---|
| `README.md` | this file |
| `M1-data.md` | conventions shared by every section (seed derivation, sort order, tensor hashing, determinism), the raw files and their checks, labels and the leakage split, the image resize rule, exact and near duplicates, placement units, the 256 px cache |
| `M2-partition.md` | the split into train_pool/val/test, the six hospitals (IID and non-IID), shards of about 1,000 images, five slices per shard, and the manifest file format |
| `M3-model.md` | recipe A's network: EfficientNet-B0, the shared starting weights theta0, which parameters train, BatchNorm frozen |
| `M4-training.md` | how one shard is trained slice by slice: hyperparameters, seeds, class weighting, augmentation, precision, checkpoints, the Fisher diagonal, the stored ingredient |
| `M5-merge.md` | the four merges (uniform, weighted, Fisher, TIES), the running sum that makes re-merging closed-form, a worked TIES example |
| `M6-revocation.md` | removing a withdrawn patient: resume from the slice before them, re-merge, the gold standard and what is compared |
| `M7-evaluation.md` | the metrics (AUROC, PR-AUC, sensitivity at 95% specificity), the patient-level and paired bootstrap, the acceptance rule for B |
| `M8-convex-head.md` | recipe B: frozen features, per-shard logistic regression solved by Newton's method, the certificate, lambda selection, merges and revocation of the head |
| `sources.md` | for each section, the allowed documents it was written from, and the clean-room disclosure |

Written by hand (Task 2 of the foundations plan, `docs/plans/2026-12-13-foundations.md`); nothing generates these
files.
