# tools

Helper scripts that are not part of the library.

| file | what it is |
|---|---|
| `remote.sh` | `sync` ships `git HEAD` to `/workspace/v2` on the GPU server (`ssh gpu`) and prints the archive sha256 on both sides; `run <command...>` syncs and then runs the command there with `PYTHONHASHSEED=0` and one thread. Commit before running, because only `HEAD` is shipped |
| `fetch_isic2020.sh` | downloads (or reuses) the ISIC 2020 zip and labels into `/scratch/isic`, checks size and sha256 against `data/MANIFEST.sha256` (writing it on the first run), unzips to `/scratch/isic/jpeg` and checks 33,126 JPEGs match 33,126 csv rows; safe to re-run |
| `run_foundations.sh` | on the server: freezes a copy of the shipped commit under `data/runs/foundations/code-<commit>`, then runs `mu.cli` stages (data stages, partition, then per seed and mode: train, merge, evaluate, revoke; then compare) with logs in `data/runs/logs/`; resumable, start it in `tmux` |
