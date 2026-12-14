# MedUnlearning v2: working rules

Clean-room rewrite of MedUnlearning. Read `README.md`, then `CLAIMS.md`, then `docs/README.md`.

## The one rule
Never fabricate, estimate, hardcode or interpolate a result. Every number must come from a run of v2 whose result file
carries a `provenance` block. Old results are never copied in as evidence; they may appear only in a report table explicitly labelled "reference only, not evidence". "Not run" is an acceptable answer.

## Clean-room
Never open `.py`, `.sol`, `.sh` or test files of the old repository. Allowed: its `docs/paper/*`, `docs/ARCHITECTURE.md`,
`docs/WALKTHROUGH.md`, `docs/HANDOFF.md`, `configs/*.yaml`, old `CLAUDE.md`, papers and library docs.

## Where things run
Nothing runs on the laptop except editing, git and `tools/remote.sh`. Tests and jobs run on the GPU server:
`tools/remote.sh run uv run pytest -q`. The script ships `git HEAD`, so commit before running remotely.

## Labeling rules (enforced by `tests/test_labels.py`)
- Every folder has a `README.md` saying what the folder is and what each file in it is.
- Every `.py` file (tests and `__init__.py` included) starts with a docstring containing the lines `Purpose:`,
  `Inputs:`, `Outputs:`, `Claims:`, `Spec:`.
- Every result JSON is written with `mu.results.write_result`, which refuses a result without a full provenance block.

## Determinism
`torch.set_num_threads(1)`, `PYTHONHASHSEED=0`, seeded generators; divide by tensors, not Python scalars, in any merge.

## Git
Commit locally, never push.

## Owner's rules
- Run the `ponytail` skill before anything is approved and after anything is built.
- Use the available skills whenever one fits. Brainstorm (`superpowers:brainstorming`) before every major milestone,
  then the relevant superpowers skills (writing-plans, executing-plans, test-driven-development,
  verification-before-completion, requesting-code-review).
- Patient data never leaves its hospital: the central GPU server sees weights, hashes and commitments only.
- Card limit 100 USD including tax; every Google VM gets a max run time with termination action DELETE; ask the owner
  before launching VMs.
