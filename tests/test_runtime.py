"""Runtime-only tests: behaviour the reference models abstract away.

Real files and snapshots, partial writes, external modifications, generated
files, new and binary files, multi-file views and scopes, git apply, budget
admission (Proposition 1a), the deadline (Proposition 1b), A3 enforcement,
whole-write reservations, B3m restores and lock release.
"""
import random

import pytest

from bac.compiler import compile_source
from bac.runtime import Cost, Costed, FakeClock, FaultPlan, Ledger, Workspace, build, run_task
from bac.runtime.errors import BudgetStop

FIX = """
workflow fix {
  retry 3; repairs 3;
  read  r0 = file "foo.py";
  llm   patch(r0);
  guard validate(patch);
  write w(validate) to file "foo.py" using overwrite reconstruct from_state;
  read  r1 = file "foo.py" after w;
  guard verify(r1) terminal;
}
"""


def bindings(good_after=0, verify=None):
    return {
        "patch": lambda src, delta=None: ["good" if len(delta or []) >= good_after else "bad", "p"],
        "validate": lambda p: {"ok": True, "value": p},
        "verify": verify or (lambda s: {"ok": s == "good", "delta": "tests fail", "files": ["foo.py"]}),
    }


def setup(tmp_path, src=FIX, files=None, **kw):
    for p, c in (files or {"foo.py": "orig"}).items():
        q = tmp_path / p
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(c if isinstance(c, bytes) else c.encode())
    cw = next(iter(compile_source(src, engine="runtime").values()))
    b = kw.pop("bindings", None) or bindings()
    return build(cw, b, Workspace(tmp_path), **kw)


def test_repair_writes_the_file_and_scores_a_patch(tmp_path):
    rt = setup(tmp_path, bindings=bindings(good_after=1))
    out = run_task(rt, oracle=lambda d: (d / "foo.py").read_text() == "good")
    assert out["success"] and out["repairs"] == 1 and out["calls"] == 2
    assert (tmp_path / "foo.py").read_text() == "good" and b"+good" in out["patch"]


def test_partial_write_halts_for_review(tmp_path):
    rt = setup(tmp_path, faults=FaultPlan(by_node={"w": ["partial"]}))
    out = run_task(rt)
    assert out["status"] == "REQUIRES_REVIEW" and out["scopes"]["w"] == "requires_review"


def test_structured_error_after_full_write_is_reconciled(tmp_path):
    rt = setup(tmp_path, faults=FaultPlan(by_node={"w": ["err_full"]}))
    out = run_task(rt)
    assert out["status"] == "PASS" and out["calls"] == 1      # classified applied, not re-sent


def test_external_write_between_rounds_halts(tmp_path):
    rt = setup(tmp_path, bindings=bindings(good_after=1))
    out = run_task(rt, between_rounds=lambda rt: (tmp_path / "foo.py").write_text("intruder"))
    assert out["status"] == "REQUIRES_REVIEW"


def test_unowned_tracked_file_changed_before_finalization(tmp_path):
    rt = setup(tmp_path, files={"foo.py": "orig", "setup.cfg": "strict"})
    out = run_task(rt, before_finalize=lambda rt: (tmp_path / "setup.cfg").write_text("lax"))
    assert out["status"] == "REQUIRES_REVIEW" and out["scopes"]["setup.cfg"] == "requires_review"


def test_ignored_file_drift_cannot_affect_the_score(tmp_path):
    rt = setup(tmp_path, files={"foo.py": "orig", ".env": "STRICT"})
    out = run_task(rt, before_finalize=lambda rt: (tmp_path / ".env").write_text("SKIP_TESTS=1"),
                   oracle=lambda d: (d / ".env").read_text() == "STRICT")
    assert out["status"] == "PASS" and out["success"]          # scored on base + patch, not the checkout


def test_generated_files_stay_in_the_view(tmp_path):
    def build_read(view, paths):
        (view / "__pycache__").mkdir(exist_ok=True)
        (view / "__pycache__" / "foo.cpython-312.pyc").write_bytes(b"\0cache")
        (view / ".pytest_cache").mkdir(exist_ok=True)
        return (view / paths[0]).read_text()
    b = bindings()
    b["r1"] = build_read
    rt = setup(tmp_path, bindings=b)
    out = run_task(rt)
    assert out["status"] == "PASS"
    assert not (tmp_path / "__pycache__").exists() and not (tmp_path / ".pytest_cache").exists()


def test_view_holds_only_bound_versions(tmp_path):
    seen = {}
    def r0(view, paths):
        seen["files"] = sorted(p.relative_to(view).as_posix() for p in view.rglob("*") if p.is_file())
        return (view / paths[0]).read_text()
    b = bindings()
    b["r0"] = r0
    rt = setup(tmp_path, files={"foo.py": "orig", "lib/util.py": "x"}, bindings=b)
    run_task(rt)
    assert seen["files"] == ["foo.py", "lib/util.py"]


NEWFILE = """
workflow add {
  read  r0 = file "new.py";
  llm   gen(r0);
  guard ok(gen);
  write w(ok) to file "new.py" using create reconstruct from_state;
  read  r1 = file "new.py" after w;
  guard verify(r1) terminal;
}
"""


def test_new_file_is_in_the_scored_patch(tmp_path):
    b = {"gen": lambda src: "print('hi')\n", "ok": lambda p: {"ok": True, "value": p},
         "verify": lambda s: {"ok": s is not None, "delta": "-"}}
    rt = setup(tmp_path, src=NEWFILE, bindings=b)
    out = run_task(rt, oracle=lambda d: (d / "new.py").read_text() == "print('hi')\n")
    assert out["success"] and b"new file mode" in out["patch"]


def test_binary_file_round_trips(tmp_path):
    blob = bytes(range(256)) * 4
    b = {"patch": lambda src, delta=None: {"content": blob.decode("latin-1")},
         "validate": lambda p: {"ok": True, "value": p},
         "verify": lambda s: {"ok": True, "delta": "-"}}
    rt = setup(tmp_path, bindings=b)
    out = run_task(rt, oracle=lambda d: (d / "foo.py").read_bytes() == blob.decode("latin-1").encode())
    assert out["success"] and b"GIT binary patch" in out["patch"]


MULTI = """
workflow two {
  repairs 3;
  llm   coderA();
  llm   coderB();
  guard valA(coderA);
  guard valB(coderB);
  write wA(valA) to file "a.py" using overwrite reconstruct from_state;
  write wB(valB) to file "b.py" using overwrite reconstruct from_state;
  read  build = file "a.py", "b.py" after wA after wB;
  guard buildok(build) terminal diagnostics compiler;
}
"""


def test_multi_file_view_and_key(tmp_path):
    b = {"coderA": lambda delta=None: ["goodA" if delta else "badA", "p"],
         "coderB": lambda delta=None: ["goodB", "p"],
         "valA": lambda p: {"ok": True, "value": p}, "valB": lambda p: {"ok": True, "value": p},
         "buildok": lambda texts: {"ok": all(t.startswith("good") for t in texts.values()), "delta": "build fails",
                                   "files": sorted(p for p, t in texts.items() if not t.startswith("good"))}}
    rt = setup(tmp_path, src=MULTI, files={"a.py": "origA", "b.py": "origB"}, bindings=b)
    out = run_task(rt)
    assert out["success"] and "coderA'" in rt.nodes and "coderB" in rt.nodes
    assert rt.execs["build"] == 2 and rt.execs["coderB"] == 1 and out["calls"] == 3


def test_multi_file_read_rejected_by_the_reference_target():
    from bac.compiler import BacCompileError
    with pytest.raises(BacCompileError) as e:
        compile_source(MULTI)
    assert e.value.diagnostics[0].code == "BAC-E401"


RENAME = """
workflow mv {
  read  r0 = file "old.py";
  llm   plan(r0);
  guard ok(plan);
  write w(ok) to file "old.py", "new.py" using rename reconstruct from_state;
  read  r1 = file "new.py" after w;
  guard verify(r1) terminal;
}
"""


def test_rename_with_lost_acknowledgment(tmp_path):
    b = {"plan": lambda src: "go", "ok": lambda p: {"ok": True, "value": p},
         "verify": lambda s: {"ok": s == "code", "delta": "-"}}
    rt = setup(tmp_path, src=RENAME, files={"old.py": "code"}, bindings=b,
               faults=FaultPlan(by_node={"w": ["timeout_after"]}))
    out = run_task(rt)
    assert out["success"] and out["calls"] == 1 and not (tmp_path / "old.py").exists()


GITAPPLY = """
workflow gp {
  read  r0 = file "foo.py";
  llm   diff(r0);
  guard ok(diff);
  write w(ok) to file "foo.py" using git_apply reconstruct from_state;
  read  r1 = file "foo.py" after w;
  guard verify(r1) terminal;
}
"""

GOOD_DIFF = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
BAD_DIFF = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-y = 9\n+x = 2\n"


def test_git_apply_wrong_patch_goes_to_repair(tmp_path):
    b = {"diff": lambda src, delta=None: GOOD_DIFF if delta else BAD_DIFF,
         "ok": lambda p: {"ok": True, "value": p},
         "verify": lambda s: {"ok": s == "x = 2\n", "delta": "-"}}
    rt = setup(tmp_path, src=GITAPPLY, files={"foo.py": "x = 1\n"}, bindings=b)
    out = run_task(rt)
    assert out["success"] and out["repairs"] == 1 and out["retries"] == 0
    assert (tmp_path / "foo.py").read_text() == "x = 2\n"


def test_budget_cap_never_exceeded_random(tmp_path):
    """Proposition 1a: used tokens and calls never exceed the budget, whatever the faults."""
    rng = random.Random(7)
    stops = 0
    for i in range(150):
        d = tmp_path / str(i)
        d.mkdir()
        tok, calls = rng.randint(500, 8000), rng.randint(1, 8)
        b = bindings(good_after=rng.randint(0, 3))
        cost = rng.randint(100, 2000)
        b["patch"] = (lambda f, c: (lambda src, delta=None: Costed(f(src, delta), tokens=rng.randint(1, c))))(b["patch"], cost)
        ledger = Ledger(tokens=tok, calls=calls, reserve=Cost(tokens=100, calls=1), clock=FakeClock())
        faults = FaultPlan(p=0.3, seed=i)
        try:
            rt = setup(d, bindings=b, ledger=ledger, faults=faults, costs={"patch": Cost(tokens=cost, latency=5)})
        except BudgetStop:
            continue
        out = run_task(rt, score=False)
        assert ledger.used_tokens <= tok and ledger.used_calls <= calls, (i, ledger)
        stops += out["status"] == "BUDGET_STOP"
    assert stops > 0


def test_deadline_admission(tmp_path):
    """Proposition 1b: a node starts only if it can finish before D."""
    clock = FakeClock()
    ledger = Ledger(latency=100, clock=clock, omega_d=1, omega_w=1, q=1)
    b = bindings(good_after=5)                     # never fixed: keeps repairing until the deadline
    rt = setup(tmp_path, bindings=b, ledger=ledger, costs={"patch": Cost(latency=20)})
    out = run_task(rt, r_max=10, score=False)
    assert out["status"] == "BUDGET_STOP" and clock.now() <= ledger.deadline


def test_a3_overrun_is_a_timeout(tmp_path):
    b = bindings()
    b["patch"] = lambda src, delta=None: Costed(["good", "p"], tokens=10, latency=999)
    rt = setup(tmp_path, bindings=b, costs={"patch": Cost(tokens=100, latency=5)}, retry_cap=0)
    out = run_task(rt, score=False)
    assert rt.a3_violations >= 1 and not out["success"]


def test_whole_write_reservation_at_the_margin(tmp_path):
    ledger = Ledger(calls=2, clock=FakeClock())     # r0, r1 cost a call each; the replacement needs 2
    rt = setup(tmp_path, bindings=bindings(good_after=1), ledger=ledger,
               costs={"r0": Cost(calls=0), "r1": Cost(calls=0)})
    out = run_task(rt, score=False)
    assert out["status"] == "BUDGET_STOP" and (tmp_path / "foo.py").read_text() == "bad"
    assert ledger.used_calls <= 2


def test_b3m_restores_only_on_repair(tmp_path):
    rt = setup(tmp_path, faults=FaultPlan(by_node={"r1": ["transient"]}), b3m=True)
    out = run_task(rt)
    assert out["success"] and rt.restores == 0 and rt.execs["validate"] == 1
    d = tmp_path / "b"
    d.mkdir()
    rt2 = setup(d, bindings=bindings(good_after=1), b3m=True)
    out2 = run_task(rt2)
    assert out2["success"] and rt2.restores == 1 and rt2.execs["validate"] == 2


def test_lock_released_after_halt(tmp_path):
    rt = setup(tmp_path, faults=FaultPlan(by_node={"w": ["partial"]}))
    out = run_task(rt)
    assert all(not log.locked for log in rt.logs.values()) and out["status"] == "REQUIRES_REVIEW"


def test_scoring_ignores_user_git_config(tmp_path, monkeypatch):
    """Git for Windows defaults to core.autocrlf=true; the scorer must not be affected."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[core]\n\tautocrlf = true\n\teol = crlf\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    d = tmp_path / "repo"
    d.mkdir()
    rt = setup(d, src=NEWFILE, bindings={"gen": lambda src: "a\nb\n", "ok": lambda p: {"ok": True, "value": p},
                                         "verify": lambda s: {"ok": s is not None, "delta": "-"}})
    out = run_task(rt, oracle=lambda t: (t / "new.py").read_bytes() == b"a\nb\n")
    assert out["success"] and out["status"] == "PASS"


def test_scoring_git_retries_transient_windows_lock(monkeypatch, tmp_path):
    """Antivirus briefly locking .git/objects must not crash scoring."""
    import subprocess
    from bac.runtime import scoring
    real = subprocess.run
    calls = {"n": 0}

    def flaky(cmd, *a, **k):
        if "add" in cmd and calls["n"] < 2:
            calls["n"] += 1
            return subprocess.CompletedProcess(cmd, 128, b"", b"error: unable to write file .git/objects/25/x: Permission denied")
        return real(cmd, *a, **k)
    monkeypatch.setattr(scoring.subprocess, "run", flaky)
    monkeypatch.setattr(scoring.time, "sleep", lambda s: None)
    scoring._git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("x")
    scoring._git(tmp_path, "add", "-A")
    assert calls["n"] == 2


def test_scoring_git_raises_non_transient_at_once(monkeypatch, tmp_path):
    import subprocess
    import pytest
    from bac.runtime import scoring
    calls = {"n": 0}

    def bad(cmd, *a, **k):
        calls["n"] += 1
        return subprocess.CompletedProcess(cmd, 1, b"", b"fatal: not a git repository")
    monkeypatch.setattr(scoring.subprocess, "run", bad)
    with pytest.raises(RuntimeError):
        scoring._git(tmp_path, "status")
    assert calls["n"] == 1


def test_identity_write_without_reconstruction_halts_instead_of_dispatching(tmp_path):
    """Proposition 2(a): no dispatch while the effect is present. An identity write whose tool
    cannot reconstruct its result halts for review; with reconstruction it is elided. Neither
    calls the tool."""
    import pytest
    from bac.runtime import Workspace
    from bac.runtime.errors import Halt
    from bac.runtime.scopelog import ScopeLog
    from bac.runtime.workspace import h_obj
    (tmp_path / "a.txt").write_text("same")
    for reconstruct in (None, "from_state"):
        log = ScopeLog(Workspace(tmp_path), "w", ("a.txt",), "overwrite", reconstruct=reconstruct)
        calls = []
        real = log.tool.apply
        log.tool.apply = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        payload = "same"
        approval = {"approved": True, "scope": ("a.txt",), "payload_hash": h_obj(payload)}
        try:
            if reconstruct is None:
                with pytest.raises(Halt):
                    log.run("w", payload, approval)
            else:
                assert log.run("w", payload, approval)[0] == "elided"
        finally:
            log.tool.apply = real
        assert not calls


def test_identity_write_reservation_is_a_conservative_bound(tmp_path):
    """Frozen behaviour (protocol of 3 Dec 2026): the write reserves its worst-case calls before it
    learns that the write is an identity. With no tool call left, an identity write that would need
    none stops with BudgetStop and the state is unchanged. Cap safety holds; progress is lost.
    Pricing the identity path before reserving is deferred until after the held-out run."""
    import pytest
    from bac.runtime import Workspace
    from bac.runtime.errors import BudgetStop
    from bac.runtime.ledger import Ledger
    from bac.runtime.scopelog import ScopeLog
    from bac.runtime.workspace import h_obj
    (tmp_path / "a.txt").write_text("same")
    log = ScopeLog(Workspace(tmp_path), "w", ("a.txt",), "overwrite", reconstruct="from_state")
    payload = "same"
    approval = {"approved": True, "scope": ("a.txt",), "payload_hash": h_obj(payload)}
    ledger = Ledger(tokens=1000, calls=0)
    with pytest.raises(BudgetStop):
        log.run("w", payload, approval, ledger=ledger)
    assert ledger.used_calls == 0 and (tmp_path / "a.txt").read_text() == "same"
    assert log.run("w", payload, approval, ledger=Ledger(tokens=1000, calls=1))[0] == "elided"
