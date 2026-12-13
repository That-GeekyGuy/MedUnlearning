"""Labeling rules enforced on the whole repository.

Purpose: fail when a folder has no README.md or a .py file lacks the five-line header docstring.
Inputs: the repository tree on disk (the shipped copy on the GPU server, or a checkout).
Outputs: pass/fail with the list of offending paths.
Claims: none (infrastructure).
Spec: none (infrastructure).
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".venv", "data", "__pycache__", ".pytest_cache", ".uv-cache", ".superpowers", ".incoming"}
REQUIRED = ["Purpose:", "Inputs:", "Outputs:", "Claims:", "Spec:"]


def _walk(base):
    for p in sorted(base.iterdir()):
        if p.name in SKIP or p.name.endswith(".egg-info"):
            continue
        yield p
        if p.is_dir():
            yield from _walk(p)


def test_every_folder_has_readme():
    dirs = [ROOT] + [p for p in _walk(ROOT) if p.is_dir()]
    missing = [str(d.relative_to(ROOT)) or "." for d in dirs if not (d / "README.md").is_file()]
    assert not missing, f"folders without README.md: {missing}"


def test_every_py_has_header():
    bad = []
    for p in _walk(ROOT):
        if p.suffix != ".py":
            continue
        doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))
        if doc is None or any(r not in doc for r in REQUIRED):
            bad.append(str(p.relative_to(ROOT)))
    assert not bad, f"files without the full header docstring: {bad}"
