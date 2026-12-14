# results

Result JSON files of v2 runs, committed. Every file was written by `mu.results.write_result` and carries a
`provenance` block (commit, config hash, data hash, command, hardware incl. MIG profile, library versions, threads,
seeds, UTC start and end, claim ids). Nothing here is typed by hand or copied from the old repository.

| folder | what it is |
|---|---|
| `foundations/` | project 1 runs on full ISIC 2020 (`configs/foundations.yaml`), written on the GPU server to `/workspace/v2/data/runs/foundations/results/` by `tools/run_foundations.sh` and copied unchanged here; see `foundations/README.md` |

In the foundations results, `started_utc` equals the write time (fixed after the run). `data/pairs_summary.json` is a later addition (stage `pairs-summary`).
