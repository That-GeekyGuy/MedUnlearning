# Claims index

Every claim this project may make, one row each. A claim is only `supported` when a run of v2 produced a result file
with a `provenance` block naming it. Nothing is copied from the old repository: the statements below are the
questions to re-answer, not answers. Status values: `not run`, `running`, `supported`, `not supported`.

Evidence and re-check command stay `-` until a run exists. Explainer pages per claim belong to project 4 (evidence site).

## New in this project

| id | statement | status | evidence | re-check command |
|---|---|---|---|---|
| B1 | certified convex head: a convex classifier head with a certificate (recipe B) is kept only if it passes the acceptance rule against recipe A | supported (kept: AUROC no worse in 8 / 8 mode x merge comparisons pooled over seeds 0-2; median withdrawal 0.72 s vs A's 10.29 s; 120 / 120 withdrawals certified) | `results/foundations/compare.json`, `experiments/001-convex-head/REPORT.md` | on the server, set `paths.results` and `paths.runs` in a copy of the config to fresh folders (resume refuses files from another commit or config), run `tools/run_foundations.sh`, then diff the new result JSONs against the committed ones ignoring `provenance` and `seconds`; `test_scores.npz` lives only on the server under `paths.runs` |

## S: supported claims of the original paper (to re-establish)

| id | statement | status | evidence | re-check command |
|---|---|---|---|---|
| S1 | Revocation reproduces the retrain-one-shard gold: the revoked shard and all four merges (ties, fisher, uniform, weighted) were bit-identical to gold in every tested withdrawal (float round-off for fisher and weighted: not observed in v2) | supported (tested: shard artifact and all four merges bit-identical in 120 / 120 single-patient withdrawals, one GPU hardware class) | `results/foundations/seed*_*/A/revoke.json` | on the server, set `paths.results` and `paths.runs` in a copy of the config to fresh folders (resume refuses files from another commit or config), run `tools/run_foundations.sh`, then diff the new result JSONs against the committed ones ignoring `provenance` and `seconds`; `test_scores.npz` lives only on the server under `paths.runs` |
| S2 | The fixed-partition gold is close to interchangeable with a re-derived (re-packed) partition for the patients tested | not run | - | - |
| S3 | Shard training is bit-reproducible at 1 thread across several CPU types | not run | - | - |
| S4 | On the six-hospital fleet every audit replay matched, the withdrawn model version became unusable and the next one usable | not run | - | - |
| S5 | Staged cheating scenarios by a hospital are caught, and the spot-check catch rate follows the audit rate | not run | - | - |
| S6 | The deployed merged model is more exposed than the shard to patient-level LiRA membership inference | not run | - | - |
| S7 | Patient-level DP-SGD on one shard lowers validation PR-AUC strongly, at a small per-step cost | not run | - | - |
| S8 | Merges and SISA sit below centralised training and FedAvg in AUROC | not run | - | - |
| S9 | A scan for known personal-data values finds none on the chains or storage, and finds planted control values | not run | - | - |
| S10 | A 7-validator QBFT research chain keeps mining with 2 validators down, halts with 3 down, and resumes with state intact | not run | - | - |

## C: supported with a caveat

| id | statement | status | evidence | re-check command |
|---|---|---|---|---|
| C1 | Revocation is local: one shard is retrained and the closed-form re-merge is milliseconds; the saving comes from touching one shard, not from slice checkpointing | supported (one shard per withdrawal; linear re-merge 10.7-36.7 ms median, TIES recompute 3.95 s; cheap path 6.32 s vs gold 6.70 s median, Fisher pass 4.87 s; cheap slower than gold in 31 / 120) | `results/foundations/seed*_*/A/revoke.json` | on the server, set `paths.results` and `paths.runs` in a copy of the config to fresh folders (resume refuses files from another commit or config), run `tools/run_foundations.sh`, then diff the new result JSONs against the committed ones ignoring `provenance` and `seconds`; `test_scores.npz` lives only on the server under `paths.runs` |
| C2 | Withdraw-to-deployable latency on the fleet is dominated by the withdraw step and the audit replay step | not run | - | - |
| C3 | Besu costs the same gas as Anvil for most calls and adds seconds only to transaction-bound steps | not run | - | - |
| C4 | A hospital stack fits an 8 GB VM | not run | - | - |
| C5 | Exact erasure leaves the remaining patients identifiable (pooled patient-level LiRA above chance on the shard) | not run | - | - |
| C6 | Crypto-shredding makes the sealed records of a subject unreadable while other subjects stay readable | not run | - | - |
| C7 | Fail-closed deployment: one flagged revocation blocks every model version, with a resolution path (hospital re-submission) | not run | - | - |

## X: extra experiments

| id | statement | status | evidence | re-check command |
|---|---|---|---|---|
| X1 | After exact revocation of the most-exposed patients, the remaining patients become easier to identify (replication of the published onion effect) | not run | - | - |
| X2 | A 20-patient batch revocation matches the gold for all four merges and costs less than retraining everything | not run | - | - |
| X3 | On the external sets PH2 and Derm7pt, TIES scores higher than fisher and uniform (needs an image-level paired bootstrap) | not run | - | - |
| X4 | Centralised and SISA baselines on the external sets PH2 and Derm7pt | not run | - | - |
| X5 | The spot-check catch rate follows the audit rate across several audit rates | not run | - | - |
| X6 | The merge ranking is not robust across backbones: TIES collapses on DenseNet-121 and ResNet-50 at density 0.2 | not run | - | - |
| X7 | Accuracy of the cloud (fleet) models | not run | - | - |
| X8 | Fork-freedom of the 7-validator research chain with the services running | not run | - | - |
| X9 | Determinism on a host without AVX-512 | not run | - | - |
