# tools

Helper scripts that are not part of the library.

| file | what it is |
|---|---|
| `remote.sh` | `sync` ships `git HEAD` to `/workspace/v2` on the GPU server (`ssh gpu`) and prints the archive sha256 on both sides; `run <command...>` syncs and then runs the command there with `PYTHONHASHSEED=0` and one thread. Commit before running, because only `HEAD` is shipped |
