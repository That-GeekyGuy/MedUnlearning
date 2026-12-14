# results/foundations/seed1_non_iid/A

Recipe A results for cell seed1_non_iid (see `../../README.md` for what each file holds).

| file | what it is |
|---|---|
| `train.json` | shard training (A) or lambda selection and head fits (B) (stage `train`) |
| `merge.json` | the four merges' tensor sha256 and seconds (stage `merge`) |
| `evaluate.json` | test AUROC, PR-AUC, sensitivity at 95% specificity per merge (stage `evaluate`) |
| `revoke.json` | 20 sampled single-patient withdrawals and their summary (stage `revoke`) |
