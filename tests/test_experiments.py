"""End-to-end harness test with the scripted model (fast settings)."""
import json

from bac.experiments import report, run


def test_pipeline_runs_and_reports(tmp_path):
    out = tmp_path / "pilot"
    run.main(["--model", "scripted", "--tasks", "slugify,config", "--seeds", "1", "--p", "0,0.3",
              "--budgets", "1,2", "--out", str(out)])
    rows = [json.loads(l) for l in open(out / "rows.jsonl")]
    kinds = {r["kind"] for r in rows}
    assert {"calibrate", "grid"} <= kinds
    grid = [r for r in rows if r["kind"] == "grid"]
    assert len(grid) == 2 * 1 * 2 * 2 * 5                     # tasks x seeds x p x budgets x systems
    for r in grid:
        if r["system"] in ("bac", "b3m", "b1a"):
            assert not r["violated"]                             # Proposition 1a (B1a by construction)
            assert r["system"] == "b1a" or r.get("dups", 0) == 0  # H4, per run
            assert r["used_tokens"] <= r["budget_tokens"] and r["used_calls"] <= r["budget_calls"]
    text = report.report(out)
    assert "PIPELINE VALIDATION ONLY" in text and "H4 (side effects)" in text


def test_fork_gives_both_arms_the_same_failure_state(tmp_path):
    from bac.experiments.run import forked_pair, load_tasks
    from bac.models import ScriptedModel
    import argparse
    tasks, gold = load_tasks({"config"})
    args = argparse.Namespace(max_output_tokens=4000, test_timeout=60.0, retry=3, repairs=3)
    found = False
    for seed in range(6):
        pair = forked_pair(tasks[0], ScriptedModel(gold, seed=seed, skill=0.3), tmp_path / str(seed), seed, args)
        if pair:
            found = True
            assert pair["b3m"]["restores"] >= 1 or not pair["b3m"]["success"] or pair["bac"]["success"]
            assert pair["bac"]["recovery_executions"] <= pair["b3m"]["recovery_executions"]
    assert found


def test_harness_error_is_logged_and_resume_fills_it(tmp_path, monkeypatch):
    import json
    from bac.experiments import run as R
    real = R.run_bac
    state = {"fail": True}

    def flaky(t, *a, **k):
        if state["fail"] and t["id"] == "slugify":
            state["fail"] = False
            raise RuntimeError("git add -A: Permission denied")
        return real(t, *a, **k)
    monkeypatch.setattr(R, "run_bac", flaky)
    argv = ["--tasks", "slugify", "--seeds", "1", "--p", "0", "--budgets", "4", "--systems", "bac,b1",
            "--no-fork", "--out", str(tmp_path)]
    R.main(argv)
    rows = [json.loads(l) for l in open(tmp_path / "rows.jsonl")]
    assert [r["kind"] for r in rows].count("harness_error") == 1
    assert sum(r["kind"] == "grid" for r in rows) == 1
    R.main(argv + ["--resume"])
    rows = [json.loads(l) for l in open(tmp_path / "rows.jsonl")]
    grid = [(r["system"]) for r in rows if r["kind"] == "grid"]
    assert sorted(grid) == ["b1", "bac"]


def test_calibrated_floor():
    from bac.experiments.run import calibrated_floor
    assert calibrated_floor([], 4000) is None
    assert calibrated_floor([40, 80], 4000) == 132          # ceil(1.25 * 80) + 32
    assert calibrated_floor([1], 4000) == 34
    assert calibrated_floor([10_000], 4000) == 4000


def test_output_floor_admits_small_calls_and_keeps_the_bound_exact():
    """With a calibrated floor, a coder call fits a budget that prompt + 256 would not;
    the reservation is still prompt bound + the exact cap the call is made with."""
    from bac.agents.repair import RepairAgent
    from bac.experiments.run import load_tasks
    from bac.models import ScriptedModel
    tasks, gold = load_tasks({"slugify"})
    t = tasks[0]
    src = {p: t["files"][p] for p in t["edit"]}
    for floor, ok in ((None, False), (64, True)):
        agent = RepairAgent(t, ScriptedModel(gold, seed=0, skill=1.0), min_output=floor)
        code = agent.coder(t["edit"][0])
        bound = agent.model.input_bound("", agent.prompt(t["edit"][0], src, None))
        remaining = bound + 200
        c = code.cmax(src, delta=None, remaining=remaining)
        assert (c.tokens <= remaining + 64) and ((c.tokens <= remaining) == ok)


def test_call_ceiling_bounds_one_call():
    from bac.agents.repair import RepairAgent
    from bac.experiments.run import load_tasks
    from bac.models import ScriptedModel
    tasks, gold = load_tasks({"slugify"})
    a = RepairAgent(tasks[0], ScriptedModel(gold), min_output=100, ceiling=2.0)
    assert a.output_range() == (100, 200)
    assert RepairAgent(tasks[0], ScriptedModel(gold), min_output=100).output_range() == (100, 4000)
    assert RepairAgent(tasks[0], ScriptedModel(gold)).output_range() == (256, 4000)
    t = tasks[0]
    src = {p: t["files"][p] for p in t["edit"]}
    c = a.coder(t["edit"][0]).cmax(src, delta=None, remaining=10_000)
    bound = a.model.input_bound(__import__("bac.agents.repair", fromlist=["INSTRUCTIONS"]).INSTRUCTIONS,
                                a.prompt(t["edit"][0], src, None))
    assert c.tokens == bound + 200


def test_planned_workflow_skips_unplanned_coders_and_elides_identity_writes(tmp_path):
    """A coder the plan does not name costs 0 tokens; its unchanged write is elided (0 calls)."""
    from bac.agents.repair import RepairAgent
    from bac.compiler import compile_source
    from bac.experiments.run import load_tasks, materialize
    from bac.models import ScriptedModel
    from bac.runtime import Workspace
    from bac.runtime.engine import run_task
    from bac.runtime.ledger import FakeClock, Ledger
    from bac.runtime.loader import build
    tasks, gold = load_tasks({"inventory"}, "build")
    t = tasks[0]
    materialize(t, tmp_path)
    agent = RepairAgent(t, ScriptedModel(gold, seed=0, skill=1.0))
    src = agent.source()
    assert "llm   plan(src);" in src and "code_report(src, plan)" in src
    cw = next(iter(compile_source(src, engine="runtime").values()))
    rt = build(cw, agent.bindings(), Workspace(tmp_path), ledger=Ledger(clock=FakeClock()))
    out = run_task(rt, r_max=3, oracle=agent.oracle)
    assert out["success"]
    called = {node for node, _, _ in agent.calls}
    assert called == {"plan", "code_stock", "code_pricing"}            # report and money skipped
    assert (tmp_path / "report.py").read_text() == t["files"]["report.py"]


def test_files_named_maps_failing_test_modules():
    from bac.agents.repair import files_named
    log = "FAILED tests/test_pricing.py::test_qty - assert 5 == 11"
    assert files_named(log, ["pricing.py", "stock.py"]) == ["pricing.py"]
    srcs = {"tests/test_counts.py": "from counts import word_counts\n", "counts.py": "from tokens import tokenize\n",
            "tokens.py": "def tokenize(t):\n    return t\n", "top.py": ""}
    log = "FAILED tests/test_counts.py::test_whitespace - assert {...} == {...}"
    assert files_named(log, ["counts.py", "tokens.py", "top.py"], srcs) == ["counts.py", "tokens.py"]


def test_fork_arms_start_from_the_same_sample_state(tmp_path):
    """Both arms of a forked pair send their first repair as the same request (H2 primary)."""
    import argparse
    from bac.experiments import run as R
    from bac.models import ScriptedModel
    tasks, gold = R.load_tasks({"config"})
    seen = {}
    real = ScriptedModel.complete

    def spy(self, instructions, prompt, max_output_tokens=4000, sample=0, **kw):
        seen.setdefault(prompt, []).append(sample)
        return real(self, instructions, prompt, max_output_tokens, sample, **kw)
    ScriptedModel.complete = spy
    try:
        args = argparse.Namespace(max_output_tokens=4000, test_timeout=60.0, retry=3, repairs=3)
        for seed in range(6):
            seen.clear()
            pair = R.forked_pair(tasks[0], ScriptedModel(gold, seed=seed, skill=0.3), tmp_path / str(seed), seed, args)
            if pair:
                repairs = [s for p, s in seen.items() if "### ERROR REPORT 1" in p and "ERROR REPORT 2" not in p]
                assert repairs and all(s[0] == s[1] for s in repairs if len(s) >= 2)
                return
    finally:
        ScriptedModel.complete = real
    raise AssertionError("no forked failure state found")


def test_build_fork_injects_a_model_error_and_bac_repairs_locally(tmp_path):
    """On BAC-Build-local the shared failure is injected: one buggy module's first coder output is
    its original source. BAC repairs that coder only; B3m redoes at least as much."""
    import argparse
    from bac.experiments.run import forked_pair, load_tasks
    from bac.models import ScriptedModel
    tasks, gold = load_tasks({"inventory"}, "build")
    args = argparse.Namespace(max_output_tokens=4000, test_timeout=60.0, retry=3, repairs=3)
    pair = forked_pair(tasks[0], ScriptedModel(gold, seed=0, skill=1.0), tmp_path, 0, args)
    assert pair and pair["bac"]["injected"] in tasks[0]["gold"]
    assert pair["bac"]["success"] and pair["b3m"]["success"]
    assert pair["bac"]["recovery_executions"] <= pair["b3m"]["recovery_executions"]
    assert pair["bac"]["recovery_tokens"] <= pair["b3m"]["recovery_tokens"]


def test_fault_draws_depend_on_task():
    from bac.experiments.run import fault_seed
    assert fault_seed({"id": "a"}, 0) != fault_seed({"id": "b"}, 0)
    assert fault_seed({"id": "a"}, 0) == fault_seed({"id": "a"}, 0)


def test_torn_writes_only_in_the_torn_condition():
    import collections
    from bac.runtime.faults import FaultPlan
    for torn, want in ((False, False), (True, True)):
        c = collections.Counter()
        for s in range(40):
            f = FaultPlan(p=0.5, seed=s, torn=torn)
            for _ in range(5):
                c[f.draw("w", "write")] += 1
        assert ("partial" in c) == want


def test_check_flags_a_duplicate_by_bac(tmp_path):
    import json
    from bac.experiments import check
    (tmp_path / "config.json").write_text(json.dumps({"seeds": 1, "no_fork": True}))
    row = dict(kind="grid", task="t", system="bac", seed=0, p=0.3, budget=2, dups=0, violated=False,
               used_tokens=10, budget_tokens=20, used_calls=1, budget_calls=4, success=True, category="PASS")
    (tmp_path / "rows.jsonl").write_text(json.dumps(row) + "\n")
    assert check.check(tmp_path) == 0
    (tmp_path / "rows.jsonl").write_text(json.dumps({**row, "dups": 1}) + "\n")
    assert check.check(tmp_path) == 1
