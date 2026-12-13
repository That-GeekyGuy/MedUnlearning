# M6. Revocation (recipe A) and the gold standard

A revocation is a patient withdrawing consent: all of that patient's images are removed, the one shard holding them
is retrained without them, and the global model is re-merged. Consent covers all of a patient's images at once.

## M6.1 Who can be revoked

- The patient must have images in `train_pool`. A patient in `val` or `test`, or unknown, is refused with
  `NotInTrainPool` and nothing is retrained or written.
- Only that patient's images are removed. If the patient shares a placement unit with others (M1.6), the other
  patients stay; the shard holding the unit is the one retrained.
- Several patients at once (a batch) are allowed: the affected shards are the shards holding any of them, each
  handled as below with the union of their images excluded.

## M6.2 Cheap path: resume from the slice before the patient

For an affected shard with `k` = the lowest slice index holding a withdrawn image:
1. If `k == 0`, start from theta0 with fresh optimiser and scaler; otherwise load checkpoint `k - 1` (M4.7, deep copy).
2. Train slices `k..4` with `exclude` = the withdrawn images (M4.2). A slice emptied by the exclusion is a no-op that
   still writes its checkpoint.
3. Run the Fisher pass over all retained images of the shard (M4.8) and form the new ingredient (M4.9), stored as a new
   version; the old one is kept.

Every other shard is untouched.

## M6.3 Re-merge

- Linear merges (M5.2): `N' = N - w_r * tau_r + w_r' * tau_r'`, `D' = D - w_r + w_r'`, `Delta' = N' / D'`, using the
  stored old `(tau_r, w_r)` and the new `(tau_r', w_r')`. For `weighted`, `w_r' = n_r'` (fewer images); for `fisher`,
  the new floored Fisher.
- TIES: recomputed from all current task vectors (M5.3).

## M6.4 Gold standard

The gold model for a revocation holds the partition fixed: retrain each affected shard **from theta0 through all five
slices** with the same `exclude`, same seed and same code (M4.2 with `start_slice = 0`), keep every other ingredient,
and merge from scratch in shard order. This is the retrain-one-shard comparison of SISA.

Why the cheap path equals gold: (1) the patient's images lie in one slice, so slices before `k` see identical data in
both runs; (2) so checkpoint `k - 1` equals the gold run's state after slice `k - 1`; (3) both then train slices
`k..4` with the same data, seeds (M4.3), optimiser and scaler state. A removal whose images spanned two slices would
not reproduce gold; the tests check that direction too.

## M6.5 What is compared and recorded

Per revocation, against gold:
- the new shard ingredient: `sha256` equal (bit-identical artifact);
- per merge method: `torch.equal` of the merged trainable vectors, their L2 distance, test-set prediction agreement
  (share of test images whose logit sign agrees), and the AUROC difference (M7);
- wall-clock seconds for the cheap path, the gold retrain, the Fisher pass and the re-merge (with
  `torch.cuda.synchronize()` before each clock read on GPU), and the fraction of the shard's images retrained.

Expected: identical shard artifacts; merged models bit-identical or within float64 association-order round-off for the
linear merges; prediction agreement 1 and AUROC difference 0. Results are reported as measured, never assumed.
