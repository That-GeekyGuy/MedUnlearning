# Glossary

Plain definitions of the terms used across this repository.

- **shard**: a fixed group of about 1,000 training images (slack 1.02) held by one hospital. Each shard trains its own
  model independently, so withdrawing a patient means retraining only the shard that held them.
- **slice**: one of 5 consecutive pieces of a shard. Training goes slice by slice with a checkpoint after each, so a
  retrain can restart from the last checkpoint before the first affected slice.
- **ingredient**: the trained weights of one shard (or its trained difference from the shared starting weights), the
  input to a merge.
- **soup / merge**: the global model, built by combining the ingredients in weight space (uniform average, TIES,
  Fisher-weighted, or weighted). No training data is needed for the combination.
- **revocation**: a patient withdrawing consent. The patient's images are removed, the affected shard is retrained
  without them, and the global model is re-merged.
- **gold**: the reference result of an exact revocation, namely retraining the affected shard from scratch without the
  patient. A cheaper path is correct if it reproduces the gold.
- **placement unit**: the smallest group of images that must stay together on one side of a split, one hospital and one
  shard: a patient, or several patients glued together by near-duplicate images.
- **recipe A**: the baseline training recipe taken from the original project (EfficientNet-B0, 256 px, AdamW, class
  weighted, frozen BatchNorm, TIES density 0.2, and so on). Fixed values are in the plan's Global Constraints.
- **recipe B**: the candidate improvement under test, a certified convex classifier head (claim B1). Kept only if it
  passes the acceptance rule against recipe A.
- **certificate**: a checkable proof object. For recipe B, evidence that the convex head reached its optimum (so the
  retrained result is unique); for deployment, a record that a withdrawal was audited.
- **LiRA**: Likelihood-Ratio Attack, a membership inference attack that decides whether a given patient's data was
  used to train a model by comparing the model's output to shadow models trained with and without the data.
- **provenance**: the block stored in every result file that says exactly how the result was produced: git commit,
  config hash, data hash, command, hardware (including MIG profile), library versions, threads, seeds, start and end
  time in UTC, and the claim ids it supports.
