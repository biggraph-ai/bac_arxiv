"""Every mini task is well-formed: the buggy original fails its visible tests, the gold
fix passes visible and hidden tests, and every function a hidden test calls is also
exercised by a visible test (so passing the visible tests is enough evidence to stop)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bac.experiments.run import load_tasks

MINI, _ = load_tasks(set(), "mini")
BUILD, _ = load_tasks(set(), "build")
TASKS = MINI + BUILD


def _pytest(root):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(root)],
                          cwd=root, capture_output=True, text=True).returncode


def _write(root, files):
    for p, c in files.items():
        q = root / p
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(c, encoding="utf-8")


@pytest.mark.parametrize("t", TASKS, ids=[t["id"] for t in TASKS])
def test_task_is_well_formed(t, tmp_path):
    orig = tmp_path / "orig"
    _write(orig, t["files"])
    assert _pytest(orig) != 0, "the buggy original must fail its visible tests"
    fixed = tmp_path / "fixed"
    _write(fixed, {**t["files"], **t["gold"], **{f"tests/{k}": v for k, v in t["hidden"].items()}})
    assert _pytest(fixed) == 0, "the gold fix must pass visible and hidden tests"
    visible = "".join(c for p, c in t["files"].items() if p.startswith("tests/"))
    defined = set(re.findall(r"^\s*(?:def|class)\s+(\w+)", "".join(
        c for p, c in t["files"].items() if not p.startswith("tests/")), re.M))
    called = lambda src: set(re.findall(r"\b(\w+)\(", src)) & defined
    for name in called("".join(t["hidden"].values())):
        if name.startswith("test_"):
            continue
        assert f"{name}(" in visible, f"hidden tests call {name}() but no visible test does"


@pytest.mark.parametrize("t", BUILD, ids=[t["id"] for t in BUILD])
def test_build_task_each_bug_is_caught_and_clean_modules_untouched(t, tmp_path):
    """Reverting any one gold file to its buggy original fails the visible tests, and the
    modules the gold fix leaves alone are exactly the ones a correct plan must skip."""
    assert len(t["edit"]) == 4 and len(t["gold"]) == 2 and set(t["gold"]) < set(t["edit"])
    for f in t["gold"]:
        root = tmp_path / f.replace(".", "_")
        _write(root, {**t["files"], **t["gold"], f: t["files"][f]})
        assert _pytest(root) != 0, f"reverting {f} alone does not fail the visible tests"


def test_build_splits_share_no_task_and_are_sized():
    dev = [t["id"] for t in BUILD if t["split"] == "dev"]
    held = [t["id"] for t in BUILD if t["split"] == "heldout"]
    assert len(dev) == 6 and len(held) == 10 and not set(dev) & set(held)
