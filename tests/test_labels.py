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
ROOT_SKIP = {".git", ".venv", "data", ".uv-cache", ".superpowers", ".incoming"}  # only at the repository root
ANY_SKIP = {"__pycache__", ".pytest_cache"}
REQUIRED = ["Purpose:", "Inputs:", "Outputs:", "Claims:", "Spec:"]


def _walk(base, top=None):
    top = base if top is None else top
    for p in sorted(base.iterdir()):
        if p.name in ANY_SKIP or p.name.endswith(".egg-info") or (base == top and p.name in ROOT_SKIP):
            continue
        yield p
        if p.is_dir():
            yield from _walk(p, top)


def folders_without_readme(root):
    dirs = [root] + [p for p in _walk(root) if p.is_dir()]
    return [str(d.relative_to(root)) for d in dirs if not (d / "README.md").is_file()]


def files_without_header(root):
    bad = []
    for p in _walk(root):
        if p.suffix != ".py":
            continue
        doc = ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))
        if doc is None or any(r not in doc for r in REQUIRED):
            bad.append(str(p.relative_to(root)))
    return bad


def test_every_folder_has_readme():
    missing = folders_without_readme(ROOT)
    assert not missing, f"folders without README.md: {missing}"


def test_every_py_has_header():
    bad = files_without_header(ROOT)
    assert not bad, f"files without the full header docstring: {bad}"


def test_checkers_report_real_violations(tmp_path):
    (tmp_path / "README.md").write_text("x")
    (tmp_path / "good").mkdir()
    (tmp_path / "good" / "README.md").write_text("x")
    (tmp_path / "good" / "ok.py").write_text('"""Purpose: a\nInputs: b\nOutputs: c\nClaims: d\nSpec: e\n"""\n')
    (tmp_path / "noreadme").mkdir()
    (tmp_path / "noreadme" / "bad.py").write_text('"""Purpose: only this."""\n')
    (tmp_path / "data").mkdir()  # skipped at the root
    (tmp_path / "good" / "data").mkdir()  # NOT skipped below the root
    assert sorted(folders_without_readme(tmp_path)) == ["good/data", "noreadme"]
    assert files_without_header(tmp_path) == ["noreadme/bad.py"]
