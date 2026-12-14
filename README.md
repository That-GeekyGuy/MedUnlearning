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
| `configs/` | run configurations for the pipeline CLI (`foundations.yaml`) |
| `data/` | data folder: `MANIFEST.sha256` and a README; the data itself is server-only and git-ignored |
| `experiments/` | pre-registered experiments and their reports (`001-convex-head`) |
| `results/` | committed result JSONs of v2 runs, each with a provenance block (`foundations/`) |
| `docs/` | design, plans and notes; start at `docs/README.md`; `docs/method/` is the method specification M1-M8 |
| `mu/` | the Python library: provenance, results, data handling, model, training, merging, revocation, evaluation, convex head and the pipeline CLI |
| `tools/` | helper scripts; `tools/remote.sh` ships this repository to the GPU server and runs commands there |
| `tests/` | the test suite, including the tests that enforce the labeling rules |
| `pyproject.toml`, `uv.lock` | the Python dependencies and their exact locked versions |
| `.gitattributes` | line-ending rules (LF everywhere) |
| `.gitignore` | files git must not track (virtual environment, caches) |

## Clean-room disclosure
During the 2026-12-13 session the builder read parts of the old `medunlearn/model.py` (`build`, `trainable_names`,
`freeze`), `medunlearn/train.py` (`train_slices` loop), `medunlearn/merge.py` (header, `RunningSum`),
`medunlearn/data.py` (`load_frame`), `scripts/college/*.sh` and several service files. The rewrite is therefore
clean-room from that point on, not fully independent.

## How to run anything
Nothing runs on a laptop. Commit, then run on the GPU server: `tools/remote.sh run uv run pytest -q`.
