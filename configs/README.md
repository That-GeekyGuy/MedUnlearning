# configs

Run configurations for `python -m mu.cli`. Each file is written in the JSON subset of YAML (so it is valid YAML and
the standard-library `json` parser reads it; no YAML dependency). Its SHA-256 (of the parsed dict) is the
`config_sha256` of every result produced with it.

| file | what it is |
|---|---|
| `foundations.yaml` | project 1 headline runs on full ISIC 2020 on the GPU server: seeds 0, 1, 2; IID and non-IID; 256 px; shards of 1,000 images; 4 epochs per slice, batch 64; merges TIES, Fisher, uniform, weighted; 20 sampled single-patient withdrawals per cell; lambda grid 1e-4..1e-1; bootstrap 1,000 (seed 0); per-stage free-space estimates in GB plus a 5 GB reserve on `/workspace` |

Keys: `paths` (labels csv, JPEG folder, `MANIFEST.sha256`, cache, features, `runs` for large artifacts, `results` for
result JSONs, `disk` = the file system whose free space is checked), `data` (image count, cache size, pHash Hamming
and NCC thresholds, workers), `partition` (seeds, modes, shard size, minimum non-IID hospital size, subsample),
`train` (device, epochs, batch size), `merges`, `revoke.sample`, `head.grid`, `bootstrap`, `disk_gb`.
All values come from the plan's Global Constraints and the method spec (M1-M8); nothing here is tuned.
