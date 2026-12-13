# mu/data

Data loading for ISIC 2020 (spec M1).

| file | what it is |
|---|---|
| `__init__.py` | marks the folder as the package `mu.data` |
| `raw.py` | `load_labels(csv)` reads and validates the labels csv; `image_path(root, image_name)` gives a JPEG path |
| `fingerprint.py` | `fingerprint(paths, workers)` gives sha256 and 64-bit pHash per JPEG in parallel; `pixels64` and `ncc` for confirmation |
| `units.py` | `drop_exact_duplicates`, `exact_duplicate_glue`, `candidate_pairs`, `placement_units` (low level); callers should use `build_units(df_raw, pixels)`, which does dedup, glue, pairs and units in the right order (patients glued by NCC-confirmed cross-patient pairs) |
| `partition.py` | `unit_table`, `split_units`, `assign_hospitals` (IID / Dirichlet non-IID), `pack_shards` (shards and 5 slices), `partition` (whole M2 chain), `build_manifest` / `write_manifest` (manifest JSON with `partition_sha256`, written via `write_result`) |
