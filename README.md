# MedUnlearning v2

Clean-room rewrite of MedUnlearning: federated learning on skin-lesion images (ISIC 2020, six hospitals) where a
patient can withdraw consent and the global model is corrected by retraining only one small shard and re-merging.
The goal of this repository is that every claim of the paper can be checked against evidence from runs, by someone who
was not in the room.

## Where to start
| file or folder | what it is |
|---|---|
| `CLAIMS.md` | the index of every claim, its status, its evidence and the command that re-checks it |
| `GLOSSARY.md` | plain definitions of the terms used everywhere (shard, slice, gold, LiRA, ...) |
| `CLAUDE.md` | the working rules for people and AI agents editing this repository |
| `docs/` | design, plans and notes; start at `docs/README.md` |
| `mu/` | the Python library (provenance and result writing now; data, model, merge and so on later) |
| `tools/` | helper scripts; `tools/remote.sh` ships this repository to the GPU server and runs commands there |
| `tests/` | the test suite, including the tests that enforce the labeling rules |
| `pyproject.toml`, `uv.lock` | the Python dependencies and their exact locked versions |
| `.gitignore` | files git must not track (virtual environment, caches) |

## How to run anything
Nothing runs on a laptop. Commit, then run on the GPU server: `tools/remote.sh run uv run pytest -q`.
