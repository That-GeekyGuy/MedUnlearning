# Experiment 001: certified convex head (recipe B) against recipe A

One variable changed: recipe A's trained last block and head (EfficientNet-B0 `features.7`, `features.8`,
`classifier`, slice-checkpointed SGD) is replaced by recipe B, an L2-regularised logistic regression per shard on the
frozen ImageNet backbone's 1280-d features (M8). Same data, splits, hospitals and shards; same merge methods applied to
the head weights only. Claim row: `B1` in `CLAIMS.md`.

| file | what it is |
|---|---|
| `README.md` | this page: the hypothesis, the pre-registered decision rule and named measure (written before the run) |
| `REPORT.md` | the outcome, with every number read from the result files under `results/foundations/` |

## Pre-registered before the run (2026-12-13, commit that adds this file)

**Decision rule (owner, design section 7; M7.5).** Keep B only if both hold:

1. **AUROC no worse.** For each partition mode (IID, non-IID) and each merge method (TIES, Fisher, uniform, weighted),
   the paired patient-level bootstrap of `AUROC(B) - AUROC(A)` on the test split, pooled over seeds 0, 1, 2 (M7.4;
   1,000 resamples; bootstrap seed 0), has upper end `hi >= 0`. All 8 (mode, merge) comparisons must pass.
   PR-AUC and sensitivity at 95% specificity are reported, not gating.
2. **Better at a named other measure.** The measure is named here, before the run:
   - **Withdrawal wall-clock seconds** (primary). The same 20 sampled train_pool patients per (seed, mode) cell are
     withdrawn under A and under B (one at a time, each from the cell's base models), so the times are paired.
     A's withdrawal = the cheap-path shard retrain from the slice before the patient (M6.2, GPU, including the Fisher
     pass) + the closed-form re-merge of uniform, weighted and Fisher + the TIES recompute. B's withdrawal = the
     shard head refit from zero (M8.7, CPU at 1 thread, including Fisher, the new certificate and the previous head's
     certificate) + the same re-merges. B is better if its median over all withdrawals of all 6 cells is lower
     than A's.
   - **Certificate availability** (second). B is better if every B withdrawal posts a certificate whose gradient norm
     on the retained data is below 1e-10 and below the previous (not unlearned) head's gradient norm. Recipe A has no
     certificate: its withdrawal is checked only by a bit-exact replay on the same hardware class.
   B counts as better at something else only if **both** hold.

Not measured in this project: membership-inference leakage (project 2), cost in money.

Builder's calls fixed here: withdrawals are independent (each starts from the base ingredients, so the 20 are 20
measurements of a single-patient withdrawal, not a sequence); the 20 patients are a seeded draw without replacement
from the cell's sorted train_pool patients (`derive_seed(seed, "withdraw", mode)`), the same draw for A and B.

## How to reproduce
On the GPU server: `tools/remote.sh sync`, then `tmux new -d -s found 'bash /workspace/v2/tools/run_foundations.sh'`
(resumable; rerun it after a restart). Result files land in `/workspace/v2/data/runs/foundations/results/` and are
copied unchanged to `results/foundations/`.
