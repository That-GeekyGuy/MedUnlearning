# docs

Design, plans and notes for MedUnlearning v2.

| path | what it is |
|---|---|
| `design/` | the approved design of project 1 (foundations); see `design/README.md` |
| `plans/` | the step-by-step implementation plan of project 1; see `plans/README.md` |
| `method/` | the clean-room method specification (M1-M8) that all code is written from; see `method/README.md` |
| `README.md` | this file, plus the decisions recorded below |

## Decisions

### PyTorch pin
`torch==2.14.1` and `torchvision==0.29.1` from the PyTorch CUDA 13.0 wheel index (`cu130`), locked in `uv.lock`.
Why: on the GPU server (NVIDIA driver 535 with CUDA 13.4 forward-compatibility, H100 MIG 3g.40gb) the newest release on
the index, torch 2.14.1+cu130, imports, reports `torch.cuda.is_available()` True and runs a CUDA matrix multiply, so the
newest pair is used. Only `torch` and `torchvision` come from the PyTorch index (`explicit = true` in `pyproject.toml`);
everything else, `typing_extensions` included, comes from PyPI, because an old `typing_extensions` served by the PyTorch
index once broke `import torch` on this server. The determinism tests that may force a different pin are added in a
later task.

### Provenance
Every result JSON is written by `mu.results.write_result` and carries a `provenance` block with the keys listed in
`mu/provenance.py` (`REQUIRED_KEYS`). The commit comes from the `COMMIT` file that `tools/remote.sh` ships, falling
back to `git rev-parse HEAD` inside a checkout.

### Storage and server
Everything kept lives under `/workspace/v2` on the GPU server (the virtual environment `.venv`, the uv cache
`.uv-cache`, and later `data/`); `tools/remote.sh sync` preserves those across syncs and replaces everything else.
