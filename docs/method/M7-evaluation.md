# M7. Evaluation: metrics, patient-level bootstrap, paired comparison, acceptance rule

## M7.1 Scores

- A model is scored on every image of the `test` split (selection uses `val`, M8.5; test is never used to choose
  anything). Recipe A: the merged network (M5.1) in `eval()` mode, float32 parameters, cuDNN TF32 convolutions (PyTorch default), no autocast, no augmentation, batch 256.
  Recipe B: the merged head on the stored features (M8).
  Builder's choice: no test-time augmentation and float32 at evaluation. Reason: the sources are silent; this is the plain deterministic forward pass.
- The score of an image is its logit `z` (all metrics below depend only on the ranking, so `z` and `sigmoid(z)` give
  the same values).

## M7.2 Metrics

Headline: **AUROC**. Alongside: **PR-AUC** and **sensitivity at 95% specificity**. Never accuracy.

- AUROC: `sklearn.metrics.roc_auc_score(y, z)`.
- PR-AUC: average precision, `sklearn.metrics.average_precision_score(y, z)`.
  Builder's choice: average precision as the PR-AUC estimator. Reason: it is the standard step-wise estimator; trapezoidal PR-AUC is optimistic.
- Sensitivity at 95% specificity: from `sklearn.metrics.roc_curve(y, z, drop_intermediate=False)`, the largest TPR
  among points with `FPR <= 0.05`.
  Builder's choice: the best operating point with specificity at least 0.95 on the ROC curve. Reason: the sources name the measure, not the thresholding rule.

## M7.3 Bootstrap: 1,000 resamples, patient-level

- Resampling unit: the **patient** (`docs/paper/threats-to-validity.md`: "paired bootstrap on same resample,
  patient-level"). Each draw takes the test patients' ids in ascending order (`n_patients` of them) and picks
  `rng.integers(0, n_patients, size=n_patients)` of them with replacement, then takes all images of each picked patient
  (a patient picked twice counts twice).
- Generator: one `np.random.default_rng(derive_seed(seed, "bootstrap"))` per bootstrap call (M1.1), where `seed` is the
  call's seed argument (default 0).
- A draw with no positive or no negative image is discarded and drawn again from the same generator; the number of
  redraws is recorded.
  Builder's choice: redraw resamples that contain one class only. Reason: AUROC is undefined on them; with few positives they are possible on small sets.
- 1,000 valid resamples. Interval: 2.5% and 97.5% quantiles (`np.quantile`, default linear method). The point estimate
  is the metric on the full test set, not the bootstrap mean.

## M7.4 Paired bootstrap

To compare models A and B scored on the **same** test images: in every resample (M7.3) compute
`metric(B) - metric(A)` on the same drawn images. Report `diff` (full set), `lo`, `hi` (2.5% and 97.5% quantiles of the
resampled differences). A difference is significant when `[lo, hi]` excludes 0. Overlapping marginal intervals are not
a test.

Pooled over seeds (each seed has its own test split): the statistic is the mean over seeds of the per-seed
`metric(B) - metric(A)`. One generator `np.random.default_rng(derive_seed(seed, "bootstrap"))` serves the whole pooled
bootstrap. Within each resample the run seeds are processed in ascending order, and for each one the draw is
`rng.integers(0, n_patients_s, size=n_patients_s)` over that seed's sorted test patients; if that draw has a single
class, only that seed's draw is redrawn. The resample's value is the mean of the per-seed differences.
Builder's choice: average per-seed paired differences, resampling within seed. Reason: the seeds' test splits overlap in patients, so pooling images across seeds would count patients twice.

## M7.5 Acceptance rule (owner, 2026-12-13)

Keep recipe B only if (1) the upper end `hi` of the paired-bootstrap 95% interval of `AUROC(B) - AUROC(A)` is not below
0 (`no_worse` is `hi >= 0`), and (2) B is better at a measure named before the run (verifiability, membership-inference
leakage, withdrawal time or cost), measured by the run. PR-AUC and sensitivity at 95% specificity are reported but do
not gate.
