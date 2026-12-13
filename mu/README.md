# mu

The Python library of MedUnlearning v2, written clean-room. One small module per pipeline stage.

| file | what it is |
|---|---|
| `__init__.py` | marks the folder as the package `mu` |
| `provenance.py` | `collect(...)` gathers the provenance block (commit, config hash, data hash, command, hardware incl. MIG profile, library versions, threads, seeds, UTC times, claim ids) |
| `results.py` | `write_result(path, payload, provenance)` writes a result JSON atomically and refuses incomplete provenance |
| `data/` | raw-file loading and (later) fingerprints, splits and the image cache |
