"""Differential tests: the runtime and the reference models must agree.

Each case runs one workflow with one fault schedule on both engines and
compares the run status, success, write tool calls, repairs, retries and how
many times each node executed. The reference model represents a file as
[[content, tag]] and the runtime as bytes, so bindings read file contents
through C().
"""
import pathlib
import random

import pytest

from bac.compiler import compile_source
from bac.reference import recovery_ref as ref
from bac.reference.mutate_ref import Env
from bac.runtime import FaultPlan, Workspace, build, run_task

ROOT = pathlib.Path(__file__).resolve().parents[1]


def C(x):
    """File content as text, from either engine's read output."""
    return x[0][0] if isinstance(x, list) else x


def fix_foo_bindings(quality):
    """quality(n) -> True if the patch generated after n repairs is correct."""
    return {
        "patch": lambda src, delta=None: [("good" if quality(len(delta or [])) else "bad") + str(len(delta or [])), "p"],
        "validate": lambda p: {"ok": True, "value": p},
        "verify": lambda s: {"ok": C(s).startswith("good"), "delta": "tests fail"},
    }


def two_coder_bindings(quality):
    return {
        "coderA": lambda delta=None: [("goodA" if quality(len(delta or [])) else "badA") + str(len(delta or [])), "p"],
        "coderB": lambda delta=None: ["goodB" + str(len(delta or [])), "p"],
        "valA": lambda p: {"ok": True, "value": p},
        "valB": lambda p: {"ok": True, "value": p},
        "build": lambda a, b: {"a.py": C(a).startswith("good"), "b.py": C(b).startswith("good")},
        "buildok": lambda res: {"ok": all(res.values()), "delta": "build fails",
                                "files": sorted(f for f, ok in res.items() if not ok)},
    }


WORKFLOWS = {
    "fix_foo": (ROOT / "examples" / "fix_foo.bac", fix_foo_bindings, {"foo.py": "orig"}),
    "two_coders": (ROOT / "examples" / "two_coders.bac", two_coder_bindings, {"a.py": "origA", "b.py": "origB"}),
}


def run_reference(name, quality, faults, b3m=False):
    path, bindings, files = WORKFLOWS[name]
    cw = compile_source(path.read_text())[name]
    env = Env(scopes=())
    for p, c in files.items():
        env.files[p] = [[c, "w"]]
    writers = [d for d in cw.decls.values() if d.kind == "write"]
    rt = ref.Runtime(cw.nodes(bindings(quality)), env, faults={k: list(v) for k, v in faults.items()},
                     reconstruct=all(d.reconstruct for d in writers), retry_cap=cw.workflow.retry)
    rt.b3m = b3m
    out = ref.run_task(rt, r_max=cw.workflow.repairs)
    return summary(out, env.calls, rt.execs)


def run_runtime(name, quality, faults, tmp, b3m=False):
    path, bindings, files = WORKFLOWS[name]
    cw = compile_source(path.read_text(), engine="runtime")[name]
    for p, c in files.items():
        (tmp / p).write_text(c)
    rt = build(cw, bindings(quality), Workspace(tmp), faults=FaultPlan(by_node=faults), b3m=b3m)
    out = run_task(rt, r_max=cw.workflow.repairs, score=False)
    return summary(out, out["calls"], rt.execs)


def summary(out, calls, execs):
    runs = {}
    for k, v in execs.items():
        runs[k.rstrip("'")] = runs.get(k.rstrip("'"), 0) + v
    return {"status": out["status"], "success": out["success"], "calls": calls,
            "repairs": out["repairs"], "retries": out["retries"], "runs": runs}


NODE_FAULTS = {
    "fix_foo": {"r0": ["timeout", "transient"], "patch": ["timeout", "transient"],
                "w": ["timeout_before", "timeout_after"], "r1": ["timeout", "transient"],
                "verify": ["timeout"]},
    "two_coders": {"coderA": ["timeout"], "wA": ["timeout_before", "timeout_after"],
                   "wB": ["timeout_before", "timeout_after"], "rA": ["timeout", "transient"],
                   "rB": ["transient"], "build": ["timeout"]},
}


def random_case(name, rng):
    faults = {}
    for node, kinds in NODE_FAULTS[name].items():
        if rng.random() < 0.5:
            faults[node] = [rng.choice(kinds) for _ in range(rng.randint(1, 5))]
    good_after = rng.randint(0, 3)
    return faults, (lambda n, g=good_after: n >= g), rng.random() < 0.25


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_random_schedules_agree(name, tmp_path):
    rng = random.Random(2026)
    statuses = {}
    for i in range(1000):
        faults, quality, b3m = random_case(name, rng)
        d = tmp_path / f"run{i}"
        d.mkdir()
        a = run_reference(name, quality, faults, b3m)
        b = run_runtime(name, quality, faults, d, b3m)
        assert a == b, f"case {i}: faults={faults} b3m={b3m}\nreference={a}\nruntime  ={b}"
        statuses[a["status"]] = statuses.get(a["status"], 0) + 1
    assert len(statuses) >= 2          # the schedules exercise more than one outcome


SCENARIO_FAULTS = [
    ("fix_foo", {}),
    ("fix_foo", {"w": ["timeout_after"]}),
    ("fix_foo", {"w": ["timeout_before"]}),
    ("fix_foo", {"r1": ["transient"]}),
    ("fix_foo", {"r1": ["timeout"] * 4}),
    ("two_coders", {}),
]


@pytest.mark.parametrize("name,faults", SCENARIO_FAULTS)
def test_example_scenarios_agree(name, faults, tmp_path):
    quality = lambda n: n >= 1 if name == "two_coders" else True
    assert run_reference(name, quality, faults) == run_runtime(name, quality, faults, tmp_path)
