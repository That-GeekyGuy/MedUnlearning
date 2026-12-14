# Experiment 001 report: certified convex head (recipe B) against recipe A

**Decision: keep B.** Under the owner's rule, pre-registered in `README.md` before the run, B's AUROC is no worse than
A's in all 8 (mode, merge) comparisons, and B is better at both named measures (withdrawal seconds and certificate
availability). Source: `results/foundations/compare.json` (`decision.keep_b = true`).

All runs: commit `8aef2d5d930af4d44f4700a52c2aa7571ef75f66`, `configs/foundations.yaml` (config sha256
`93271abc2b697a5cc4b0b638506123734ee1f760c77a4213e868e531e74d47a9`), one H100 MIG 3g.40gb slice, torch 2.14.1+cu130,
seeds 0, 1, 2, IID and non-IID, 2026-12-13 14:46-16:47 UTC. Every number below is read from a file under
`results/foundations/`, and each file carries its `provenance` block. AUROC and other metrics are rounded to 4 decimals,
seconds to 2-3.

## 1. AUROC rule: paired bootstrap of AUROC(B) - AUROC(A), pooled over seeds 0-2

Patient-level, 1,000 resamples, bootstrap seed 0 (M7.4); `no_worse` is `hi >= 0` (M7.5). From `compare.json` `auroc`.

| mode | merge | diff | lo | hi | no worse |
|---|---|---|---|---|---|
| IID | TIES | -0.0081 | -0.0205 | 0.0058 | yes |
| IID | Fisher | 0.0141 | 0.0017 | 0.0281 | yes |
| IID | uniform | 0.0077 | -0.0046 | 0.0205 | yes |
| IID | weighted | 0.0075 | -0.0048 | 0.0203 | yes |
| non-IID | TIES | -0.0066 | -0.0182 | 0.0070 | yes |
| non-IID | Fisher | 0.0132 | 0.0019 | 0.0252 | yes |
| non-IID | uniform | 0.0051 | -0.0066 | 0.0173 | yes |
| non-IID | weighted | 0.0044 | -0.0074 | 0.0166 | yes |

No resample had only one class, so none was redrawn. With the Fisher merge, B is significantly higher (the interval
is above 0) in both modes. With TIES, B's point estimate is lower but the interval includes 0, so the rule's "no worse"
holds. TIES gives B its lowest pooled AUROC(B) - AUROC(A) in both modes (-0.0081 IID, -0.0066 non-IID) and B's
lowest per-cell AUROC in 4 of 6 cells (table 2; not in seed1 non-IID, where uniform is lower, nor in seed2 IID, where
weighted is lower). TIES is also the merge that chooses B's lambda (M8.5).

## 2. Per cell: test metrics (AUROC / PR-AUC / sensitivity at 95% specificity)

From `seed{s}_{mode}/{A,B}/evaluate.json`. Each cell's test split has 116 malignant images; seeds 0 / 1 / 2 have
6,552 / 6,531 / 6,540 test images (`partition.json`).

| cell | recipe | TIES | Fisher | uniform | weighted |
|---|---|---|---|---|---|
| seed0 IID | A | 0.8224 / 0.1016 / 0.3362 | 0.8232 / 0.1011 / 0.3707 | 0.8208 / 0.0985 / 0.3276 | 0.8208 / 0.0984 / 0.3362 |
| seed0 IID | B | 0.8023 / 0.0952 / 0.2845 | 0.8195 / 0.0955 / 0.3534 | 0.8124 / 0.0920 / 0.3362 | 0.8122 / 0.0925 / 0.3362 |
| seed0 non-IID | A | 0.8224 / 0.1105 / 0.3362 | 0.8233 / 0.1021 / 0.3448 | 0.8224 / 0.1044 / 0.3534 | 0.8226 / 0.1043 / 0.3534 |
| seed0 non-IID | B | 0.7982 / 0.1054 / 0.3103 | 0.8217 / 0.1014 / 0.3534 | 0.8146 / 0.1023 / 0.3448 | 0.8140 / 0.1019 / 0.3362 |
| seed1 IID | A | 0.8605 / 0.0981 / 0.3276 | 0.8433 / 0.0940 / 0.3362 | 0.8403 / 0.0899 / 0.3362 | 0.8404 / 0.0899 / 0.3362 |
| seed1 IID | B | 0.8586 / 0.1104 / 0.4138 | 0.8816 / 0.1279 / 0.4310 | 0.8755 / 0.1204 / 0.4483 | 0.8753 / 0.1202 / 0.4483 |
| seed1 non-IID | A | 0.8558 / 0.0958 / 0.3448 | 0.8390 / 0.0902 / 0.3276 | 0.8344 / 0.0893 / 0.3190 | 0.8355 / 0.0895 / 0.3190 |
| seed1 non-IID | B | 0.8682 / 0.1182 / 0.3707 | 0.8717 / 0.1184 / 0.3879 | 0.8658 / 0.1165 / 0.4138 | 0.8659 / 0.1168 / 0.3966 |
| seed2 IID | A | 0.8046 / 0.0888 / 0.2931 | 0.8079 / 0.0885 / 0.2759 | 0.8028 / 0.0907 / 0.2586 | 0.8027 / 0.0907 / 0.2586 |
| seed2 IID | B | 0.8023 / 0.0936 / 0.3103 | 0.8156 / 0.1045 / 0.3534 | 0.7990 / 0.0969 / 0.2845 | 0.7989 / 0.0970 / 0.2845 |
| seed2 non-IID | A | 0.7989 / 0.0912 / 0.2759 | 0.8035 / 0.0952 / 0.2586 | 0.8016 / 0.0942 / 0.2414 | 0.8009 / 0.0938 / 0.2328 |
| seed2 non-IID | B | 0.7909 / 0.0900 / 0.3103 | 0.8120 / 0.1053 / 0.3534 | 0.7933 / 0.0879 / 0.3103 | 0.7923 / 0.0879 / 0.3103 |

B's lambda, chosen by the val AUROC of the TIES merge (`B/train.json`): 0.01 in seed0 IID, seed0 non-IID, seed1
non-IID and seed2 non-IID; 0.0001 in seed1 IID and seed2 IID. The spread between seeds (A Fisher 0.8035-0.8433) is
larger than most A-vs-B differences.

## 3. Named measure 1: withdrawal wall-clock seconds (better: B)

120 paired withdrawals (20 per cell, the same patients for A and B). From `compare.json`
`decision.withdrawal_seconds` and the per-withdrawal `seconds` in `revoke.json`.

| recipe | what a withdrawal includes | median seconds per withdrawal |
|---|---|---|
| A | cheap-path shard retrain incl. the Fisher pass (GPU) + 3 closed-form re-merges + TIES recompute | 10.29 |
| B | head refit incl. Fisher and both certificates (CPU, 1 thread) + the same re-merges | 0.72 |

B was faster in 120 of the 120 paired withdrawals. Breakdown (medians over the 120):
- A's cheap-path retrain took 6.32 s, of which the Fisher pass took 4.87 s (median share 0.786).
- A's TIES recompute took 3.95 s. Its linear re-merges took 0.0367 s (Fisher), 0.0115 s (uniform) and 0.0107 s
  (weighted).
- Without TIES, A's median withdrawal is 6.37 s, still above B's 0.72 s. B's slowest withdrawal took 1.18 s.
- B's refit took 0.72 s and its TIES recompute 0.0034 s.

## 4. Named measure 2: certificate availability (better: B)

All 120 B withdrawals posted a certificate whose gradient norm on the retained data is below 1e-10 (largest 9.74e-11).
In every one, the previous (not unlearned) head's gradient norm on the same data was larger: the smallest was 4.09e-05,
and the smallest ratio of previous to new was 1.46e+06. `compare.json` `decision.certificate` gives
`B_certified = 120` of 120. Recipe A has no certificate: its withdrawals are checked by a bit-exact replay against
gold (section 5), which needs the same hardware class.

## 5. Recipe A revocation against gold (M6.5; claims S1, C1)

From `seed{s}_{mode}/A/revoke.json`: 120 single-patient withdrawals, each from the cell's base ingredients.
- **Shard ingredient.** The new shard ingredient's sha256 equals gold's in 120 / 120.
- **Merged models.** For all four merges (TIES, Fisher, uniform, weighted), the merged trainable vectors are
  `torch.equal` to the gold merge in 120 / 120, with L2 distance 0, test prediction agreement 1.0 and AUROC difference
  0 in every case. The closed-form linear re-merge differs from the from-scratch merge only in float64 association
  order; after the cast to float32 the merged parameters were identical in every measured case.
- **Locality.** Exactly one shard was retrained per withdrawal. The fraction of that shard's images retrained had a
  median of 0.585 (min 0.107, max 0.997), and slice k ranged over 0-4.
- **Timing.** Medians: cheap path 6.32 s, gold 6.70 s; the Fisher pass took 4.87 s (cheap) and 4.86 s (gold). The
  cheap path was slower than gold in 31 of 120 withdrawals. The Fisher pass over the whole shard dominates both
  paths, so slice checkpointing saves little; the saving comes from retraining one shard of 24-27.
- **Cell training.** Training a whole cell of recipe A (24-27 shards) took 175.6-185.5 s (`A/train.json`).

Recipe B, closed-form re-merge against a from-scratch merge of the heads (`B/revoke.json`): TIES is equal in 120 / 120.
The linear merges differ only by float64 round-off (largest L2 6.67e-16; B's heads stay in float64 and are never cast
to float32). Prediction agreement is 1.0 and the AUROC difference 0 throughout.

## 6. Data and units (`data/units.json`)

| quantity | value |
|---|---|
| images fingerprinted | 33,126 (415 s, 48 workers) |
| exact-duplicate groups | 433 |
| images dropped as exact duplicates | 433 (32,693 kept, the same set as the cache) |
| cross-patient exact-duplicate glue pairs | 0 |
| pHash candidate pairs (Hamming <= 4, different patients) | 11,794 |
| images needing NCC pixels | 3,000 |
| pairs linked at NCC >= 0.98 | **0** |
| placement units | 2,056, one patient each (0 glued units) |
| seconds to build the units | 67 |

The partition had no overflow. It made 24 shards in IID and 25 / 25 / 27 shards in non-IID (seeds 0 / 1 / 2). Every
non-IID partition was accepted at attempt 0 (`partition.json`).

## 7. Reference only, not evidence: recipe A against the old reported numbers

The old numbers come from the old repository's `docs/paper/outline.md` (an allowed source). They are **not** evidence for
any v2 claim; they are listed only to catch gross differences.

| quantity | old outline (reference only) | v2 (this run) | likely causes of the difference |
|---|---|---|---|
| revocation vs gold, TIES and uniform | bit-identical in 461 / 461 | bit-identical in 120 / 120 | same finding |
| revocation vs gold, Fisher | never bit-identical, max L2 5.96e-17 | bit-identical in 120 / 120 | v2 merges in float64 on CPU and casts to float32 (M5.1); the old code's merge precision and device are unknown (clean-room) |
| revocation vs gold, weighted | 422 / 461 bit-identical, max L2 4.47e-19 | bit-identical in 120 / 120 | as above |
| shards per partition | 22 to 24 | 24 (IID), 25-27 (non-IID) | Ruling 9 split (malignant-image deficit first), M2.5 shard count `ceil(n/1000)` and capacity rule, non-IID strata over site x age band |
| retrain of the affected shard | about 11 s, 74% Fisher pass | 6.32 s median, Fisher share 0.786 | H100 MIG slice vs RTX 4060; fp16 autocast in v2's training; the Fisher pass is batch-of-one in both, so it dominates in both |
| closed-form re-merge | about 18 ms | 10.7-36.7 ms median for the linear merges; TIES recompute 3.95 s | v2 recomputes TIES from all task vectors (M5.3); the outline does not name the merge behind its figure |
| cheap path slower than the theta0 retrain | 140 of 461 | 31 of 120 | same direction: the Fisher pass dominates both paths |
| best merge AUROC (shard size 1,000) | greedy 0.8449 (IID) / 0.8474 (non-IID); FedAvg 0.8708 / 0.8680 | not run (greedy and FedAvg belong to project 2); A's best merge per cell 0.8035-0.8605 | different seeds (old: 10 seeds), split rule (Rulings 7 and 9), clean-room choices (M1.4 centre crop, M4 class weighting per slice, BatchNorm frozen) |
| TIES - uniform, TIES - Fisher (A) | -0.0037 and -0.0017 over 20 cells | not tested in v2 (no A-vs-A bootstrap was run) | - |
| test positives per seed | 108 to 123 | 116 in every cell | Ruling 9 balances malignant images across splits by deficit |
| near-duplicate glued units | not given in the outline | 0 linked pairs, 0 glued units | - |

## 8. What this shows and what it does not
- **Shown** on 3 seeds and 2 modes of full ISIC 2020:
  - B's AUROC is not detectably worse than A's for any merge.
  - B withdraws a patient about 14 times faster by median (0.72 s against 10.29 s).
  - Each B withdrawal carries a certificate that anyone holding the retained features can check on any hardware.
- **Not shown:**
  - Membership-inference leakage was not measured (project 2).
  - The A-vs-B AUROC comparison rests on 3 seeds only.
- **Caveat on lambda.** B's lambdas (0.0001 or 0.01) were chosen by the val AUROC of the TIES merge, as M8.5 requires,
  and TIES gives B its lowest pooled AUROC difference in both modes and its lowest per-cell AUROC in 4 of 6 cells.
- **Limitation: lambda at the edge of the grid.** Lambda 0.0001, the smallest value of the grid {1e-4, 1e-3, 1e-2,
  1e-1}, was chosen in 2 of 6 cells (seed1 IID, seed2 IID). The val optimum may lie below the grid there; the grid is
  fixed by M8.5 and was not widened.
- **Limitation: no glued units in the real data.** With 0 linked pairs (section 6), every placement unit is one
  patient, so gluing patients into a unit (Review Focus 4) is exercised only by the tests (`tests/test_units.py`,
  `tests/test_revoke.py`, `tests/test_cli.py`), not by the real data. The evidence that the 0 is real comes from the
  server's `/workspace/v2/data/runs/foundations/units/pairs.csv` (sha256 in `data/units.json`, checked equal): there
  the largest NCC of the 11,794 candidate pairs is 0.970, no NCC is NaN, and 27 pairs have Hamming distance 0
  (`results/foundations/data/pairs_summary.json`, written after the run by `python -m mu.cli pairs-summary`).
- **Scoring precision.** Recipe A was scored (and its Fisher pass run) with cuDNN TF32 convolutions, the PyTorch
  default; recipe B's features were extracted without TF32 (M8.1). The A-vs-B comparison therefore mixes the two.
- **Provenance timestamps.** In the foundations results, `started_utc` equals the write time (fixed after the run).
