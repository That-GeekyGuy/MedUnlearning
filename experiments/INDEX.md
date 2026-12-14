# Experiment index

Every candidate change to recipe A, run or parked (design section 7). Status values: `not run`, `running`, `kept`,
`rejected`, `not decided`.

| id | candidate | one variable changed | gain named before the run | status | report |
|---|---|---|---|---|---|
| 001 | certified convex head (recipe B) | last block + head trained by SGD -> per-shard L2 logistic regression on frozen features | withdrawal wall-clock seconds and certificate availability | kept (AUROC no worse in 8 / 8 mode x merge comparisons; median withdrawal 0.72 s vs 10.29 s; 120 / 120 withdrawals certified) | `001-convex-head/REPORT.md` |

## Parked ideas (from the probes; not run)

| idea | why parked | status |
|---|---|---|
| stochastic depth off in the frozen blocks | a determinism / exactness idea for recipe A; not needed while A's replay is exact on one hardware class | not run |
| fixed-order head arithmetic | would make B's head fit bit-identical across hardware; B is checked by its certificate instead | not run |
| fixed-point ingredients for project 3's commitments | belongs to project 3 (ledger commitments) | not run |
