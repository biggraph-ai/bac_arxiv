"""Experiment runner (Section 7).

    python -m bac.experiments.run --model scripted --out runs/pilot
    OPENAI_API_KEY=... python -m bac.experiments.run --model gpt-5.4-mini --out runs/mini \
        --tasks slugify,config --seeds 1 --p 0 --budgets 1          # a cheap first run

Phases, all logged as JSONL rows to OUT/rows.jsonl:
  1. calibrate: B1 unconstrained at p = 0 per task and seed; the median tokens and
     tool calls per task define budget level 1x (Section 7.3);
  2. grid: every task x system x seed x fault rate p x budget multiple;
  3. fork: for every task and seed whose first round fails, the failure state is
     forked and recovered by BAC and by B3m with no further faults; the repair
     call is recorded once and replayed in both arms (H2, primary comparison).
Model calls go through a record/replay cache in OUT/cache, so a rerun replays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from ..agents import RepairAgent
from ..compiler import compile_source
from ..models import OpenAIModel, ReplayCache, ScriptedModel
from ..runtime import Cost, FakeClock, FaultPlan, Ledger, Workspace, build, run_task
from ..runtime.engine import Costed, fork
from ..agents.repair import file_node
from ..runtime.errors import BudgetStop
from .baselines import B1, B1a, B2, SoftLedger

PRICES = {  # USD per 1M tokens (input, output), checked 1 December 2026
    "gpt-5.4": (2.50, 15.00), "gpt-5.4-mini": (0.75, 4.50), "gpt-5.2": (1.75, 14.00),
    "gpt-5.2-2025-12-11": (1.75, 14.00), "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
    "gpt-5.4-2026-03-05": (2.50, 15.00),
}


SUITES = {"mini": "benchmarks.bacbuild_mini.tasks", "build": "benchmarks.bacbuild.tasks"}


def load_tasks(names=None, suite="mini", split="all"):
    """Tasks of one suite: "mini" (BAC-Build-mini, one or two files, development only) or
    "build" (BAC-Build-local, four modules with planning; split "dev", "heldout" or "all")."""
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    mod = importlib.import_module(SUITES[suite])
    tasks = [t for t in mod.TASKS if (not names or t["id"] in names)
             and (split == "all" or t.get("split", "dev") == split)]
    return tasks, mod.GOLD


def make_model(args, seed, gold, cache):
    if args.model == "scripted":
        return ScriptedModel(gold, seed=seed, skill=args.skill)
    inner = OpenAIModel(args.model, reasoning_effort=args.reasoning_effort, timeout=args.model_timeout)
    return ReplayCache(inner, cache / f"seed{seed}", mode=args.cache_mode)


def materialize(task, root: Path):
    for p, c in task["files"].items():
        q = root / p
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(c, encoding="utf-8", newline="\n")


def fault_seed(task, seed):
    """Fault draws depend on the task as well as the seed, so tasks with the same call pattern do
    not all see the same fault sequence (3 Dec 2026; before, every task shared seed's sequence)."""
    return int(hashlib.sha256(f"{task['id']}|{seed}".encode()).hexdigest()[:12], 16)


def floor_for(task, args):
    """Output floor for BAC's coders: calibrated per task (see calibrated_floor), or a fixed value."""
    if str(getattr(args, "output_floor", "calibrated")) != "calibrated":
        return int(args.output_floor)
    return getattr(args, "floors", {}).get(task["id"])


def calibrated_floor(outputs, max_out):
    """1.25x the largest coder output seen in the unconstrained B1 calibration runs, plus 32
    tokens of slack, within [32, max_out]. Set before any grid run and never from grid data."""
    if not outputs:
        return None
    return int(min(max_out, max(32, math.ceil(1.25 * max(outputs)) + 32)))


def run_bac(task, model, root, p, seed, budget, b3m, args):
    materialize(task, root)
    agent = RepairAgent(task, model, args.max_output_tokens, args.test_timeout, retry=args.retry, repairs=args.repairs,
                        min_output=floor_for(task, args), ceiling=getattr(args, "call_ceiling", 0))
    cw = next(iter(compile_source(agent.source(), engine="runtime").values()))
    try:
        ledger = Ledger(tokens=budget[0], calls=budget[1], reserve=Cost(calls=1), clock=FakeClock())
    except BudgetStop:
        return dict(status="BUDGET_STOP", success=False, category="BUDGET_STOP", used_tokens=0, used_calls=0,
                    calls=0, dups=0, violated=False, repairs=0, retries=0)
    rt = build(cw, agent.bindings(), Workspace(root), faults=FaultPlan(p=p, seed=fault_seed(task, seed), torn=getattr(args, "torn_writes", "on") == "on"),
               ledger=ledger, b3m=b3m)
    out = run_task(rt, r_max=args.repairs, oracle=agent.oracle)
    out.pop("patch", None)
    out.pop("scopes", None)
    out["violated"] = ledger.used_tokens > budget[0] or ledger.used_calls > budget[1]
    return out


def run_baseline(cls, task, model, root, p, seed, budget, args):
    materialize(task, root)
    ledger = SoftLedger(tokens=budget[0], calls=budget[1], strict=cls is B1a)
    return cls(task, model, root, ledger,
               FaultPlan(p=p, seed=fault_seed(task, seed), torn=getattr(args, "torn_writes", "on") == "on"),
               max_steps=args.repairs + 1,
               max_output_tokens=args.max_output_tokens, test_timeout=args.test_timeout,
               min_output=floor_for(task, args) if cls is B1a else None,
               ceiling=getattr(args, "call_ceiling", 0) if cls is B1a else 0).run()


def inject_model_error(task, bindings, seed):
    """The shared failure of the H2 primary comparison: the first output of one buggy module's coder
    (chosen by seed) is that module's original source, as if the model had returned it unfixed.
    Repairs (calls with an error report) are untouched. Returns the injected file."""
    target = sorted(task["gold"])[seed % len(task["gold"])]
    name = f"code_{file_node(target)}"
    real = bindings[name]

    def code(src, *rest, delta=None):
        if not delta:
            return Costed(task["files"][target], tokens=0, latency=0.0)
        return real(src, *rest, delta=delta)

    def cmax(src, *rest, delta=None, remaining=float("inf")):
        if not delta:
            return Cost(tokens=0, latency=0.0)
        return real.cmax(src, *rest, delta=delta, remaining=remaining)
    code.cmax, code.fits_budget = cmax, True
    bindings[name] = code
    return target


def forked_pair(task, model, tmp: Path, seed, args):
    """H2 primary: one failure state, recovered by BAC and by B3m, no faults after the fork. For tasks
    with a gold fix of more than one file the failure is injected (inject_model_error); otherwise the
    run's own first failure is used, and a first attempt that passes gives no pair."""
    root = tmp / "fork0"
    materialize(task, root)
    agent = RepairAgent(task, model, args.max_output_tokens, args.test_timeout, retry=args.retry, repairs=args.repairs,
                        min_output=floor_for(task, args), ceiling=getattr(args, "call_ceiling", 0))
    cw = next(iter(compile_source(agent.source(), engine="runtime").values()))
    bindings = agent.bindings()
    injected = inject_model_error(task, bindings, seed) if task.get("plan") else None
    rt = build(cw, bindings, Workspace(root), ledger=Ledger(clock=FakeClock()))
    v = rt.start()
    if v[0] == "pass":
        return None
    at_fork = rt.ledger.used_tokens
    rows = {}
    at_fork_samples = dict(agent.tries)
    for arm, b3m in (("bac", False), ("b3m", True)):
        agent.reset_samples(at_fork_samples)     # same requests in both arms, so the same (cached) repair
        r = fork(rt, tmp / f"fork_{arm}")
        r.b3m, r.faults = b3m, FaultPlan()
        out = run_task(r, r_max=args.repairs, oracle=agent.oracle, start=v)
        rows[arm] = dict(success=out["success"], status=out["status"], recovery_tokens=r.ledger.used_tokens - at_fork,
                         recovery_executions=sum(r.execs.values()) - sum(rt.execs.values()), restores=out["restores"],
                         failures=out.get("failures", []), fork_failures=rt.failures[-8:], fork_verdict=str(v)[:300],
                         injected=injected)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="scripted", help="scripted | gpt-5.4 | gpt-5.4-mini | gpt-5.2 | a pinned snapshot")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--model-timeout", type=float, default=300.0)
    ap.add_argument("--cache-mode", default="record", choices=["record", "replay", "live"])
    ap.add_argument("--skill", type=float, default=0.5, help="scripted model only")
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--suite", default="mini", choices=["mini", "build"],
                    help="mini: BAC-Build-mini (development); build: BAC-Build-local (planning, four modules)")
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"],
                    help="build suite only: dev tasks tune the harness; heldout tasks are run once for results")
    ap.add_argument("--systems", default="bac,b3m,b1,b1a,b2")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--p", default="0,0.15,0.3", help="fault rates per call")
    ap.add_argument("--torn-writes", default="off", choices=["off", "on"],
                    help="off (main grid): write faults are timeouts and lost acknowledgments; on (torn-write "
                         "condition): a third of write faults leave a half-written file, which BAC halts on")
    ap.add_argument("--budgets", default="1,2,4,8", help="multiples of B1's median unconstrained usage")
    ap.add_argument("--retry", type=int, default=3)
    ap.add_argument("--repairs", type=int, default=3)
    ap.add_argument("--max-output-tokens", type=int, default=4000)
    ap.add_argument("--call-ceiling", type=float, default=2.0,
                    help="cap each BAC/B1a model call at this multiple of the calibrated output floor, so one "
                         "runaway reply cannot spend the whole budget (0 = off; the December runs used 0)")
    ap.add_argument("--output-floor", default="calibrated",
                    help="smallest output cap BAC will admit a coder call with: 'calibrated' (from B1 "
                         "calibration runs, per task) or a fixed number of tokens (256 was the old default)")
    ap.add_argument("--test-timeout", type=float, default=60.0)
    ap.add_argument("--no-fork", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="continue a run in --out: keep its rows and skip every cell already recorded")
    args = ap.parse_args(argv)

    if args.model != "scripted" and args.cache_mode != "replay" and not os.environ.get("OPENAI_API_KEY"):
        ap.error("OPENAI_API_KEY is not set in this shell. Set it first (PowerShell: $env:OPENAI_API_KEY = ...) "
                 "or use --cache-mode replay.")
    out = Path(args.out)
    done = []
    if (out / "rows.jsonl").exists() and (out / "rows.jsonl").stat().st_size:
        if not args.resume:
            ap.error(f"{out / 'rows.jsonl'} already has rows; add --resume to continue it, use a new --out, "
                     "or delete rows.jsonl to start over (the cache folder is reused either way)")
        old = json.loads((out / "config.json").read_text(encoding="utf-8"))
        for k in ("model", "tasks", "systems", "seeds", "p", "budgets", "retry", "repairs",
                  "max_output_tokens", "reasoning_effort", "output_floor", "call_ceiling", "suite", "split",
                  "torn_writes"):
            dflt = {"output_floor": "calibrated", "call_ceiling": 0.0, "suite": "mini", "split": "all",
                    "torn_writes": "on"}.get(k)
            if old.get(k, dflt) != getattr(args, k, None):
                ap.error(f"--resume: {k} differs from the original run ({old[k]!r} vs {getattr(args, k, None)!r})")
        with open(out / "rows.jsonl", encoding="utf-8") as f:
            done = [json.loads(l) for l in f if l.strip()]
        done = [r for r in done if r.get("kind") != "harness_error"]
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    tasks, gold = load_tasks(set(filter(None, args.tasks.split(","))), args.suite, args.split)
    systems = args.systems.split(",")
    ps = [float(x) for x in args.p.split(",")]
    mults = [float(x) for x in args.budgets.split(",")]
    rows_f = open(out / "rows.jsonl", "a", encoding="utf-8")
    if not done:
        (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    cal_done = {(r["task"], r["seed"]): r for r in done if r["kind"] == "calibrate"}
    grid_done = {(r["task"], r["system"], r["seed"], r["p"], r["budget"]) for r in done if r["kind"] == "grid"}
    fork_done = {(r["task"], r["seed"]) for r in done if r["kind"] == "fork"}
    if done:
        print(f"resuming: {len(cal_done)} calibrations, {len(grid_done)} grid runs, "
              f"{len(fork_done)} forks already recorded", flush=True)

    def guarded(what, fn):
        """A harness failure (not a system outcome) is logged and the run goes on; --resume retries it."""
        try:
            return fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:
            log(dict(kind="harness_error", what=what, error=f"{type(e).__name__}: {e}"[:2000]))
            print(f"harness error in {what}: {type(e).__name__}: {str(e)[:200]} (logged; rerun with --resume)",
                  flush=True)
            return None

    def log(row):
        row["t"] = time.time()
        rows_f.write(json.dumps(row) + "\n")
        rows_f.flush()

    inf = (float("inf"), float("inf"))
    level = {}
    args.floors = {}
    for t in tasks:                                           # 1. calibrate
        used, outs = [], []
        for seed in range(args.seeds):
            if (t["id"], seed) in cal_done:
                r = cal_done[(t["id"], seed)]
            else:
                def go(t=t, seed=seed):
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                        return run_baseline(B1, t, make_model(args, seed, gold, cache), Path(d), 0.0, seed, inf, args)
                r = guarded(f"calibrate {t['id']} seed {seed}", go)
                if r is None:
                    continue
                log(dict(kind="calibrate", task=t["id"], seed=seed, **r))
            used.append((r["used_tokens"], r["used_calls"]))
            outs += r.get("outputs", [])
        if not used:
            print(f"calibrate {t['id']}: no calibration run finished; skipping this task", flush=True)
            continue
        level[t["id"]] = (statistics.median(u[0] for u in used), statistics.median(u[1] for u in used))
        args.floors[t["id"]] = calibrated_floor(outs, args.max_output_tokens)
        print(f"calibrate {t['id']}: 1x = {level[t['id']][0]:.0f} tokens, {level[t['id']][1]:.0f} calls, "
              f"output floor {floor_for(t, args) or RepairAgent.MIN_OUTPUT}", flush=True)

    for t in tasks:                                           # 2. grid
        if t["id"] not in level:
            continue
        for seed in range(args.seeds):
            for p in ps:
                for m in mults:
                    budget = (level[t["id"]][0] * m, max(1, level[t["id"]][1] * m))
                    for s in systems:
                        if (t["id"], s, seed, p, m) in grid_done:
                            continue

                        def go(t=t, s=s, seed=seed, p=p, budget=budget):
                            model = make_model(args, seed, gold, cache)
                            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                                if s in ("bac", "b3m"):
                                    return run_bac(t, model, Path(d), p, seed, budget, s == "b3m", args)
                                return run_baseline({"b1": B1, "b1a": B1a, "b2": B2}[s], t, model, Path(d), p, seed, budget, args)
                        r = guarded(f"grid {t['id']} {s} seed {seed} p {p} budget {m}", go)
                        if r is None:
                            continue
                        log(dict(kind="grid", task=t["id"], system=s, seed=seed, p=p, budget=m,
                                 budget_tokens=budget[0], budget_calls=budget[1],
                                 output_floor=floor_for(t, args) if s in ("bac", "b3m") else None, **r))
            print(f"grid {t['id']} seed {seed} done", flush=True)

    if not args.no_fork:                                      # 3. forked pairs (H2)
        for t in tasks:
            for seed in range(args.seeds):
                if (t["id"], seed) in fork_done:
                    continue

                def go(t=t, seed=seed):
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                        return forked_pair(t, make_model(args, seed, gold, cache), Path(d), seed, args)
                pair = guarded(f"fork {t['id']} seed {seed}", go)
                if pair:
                    for arm, r in pair.items():
                        log(dict(kind="fork", task=t["id"], system=arm, seed=seed, **r))
        print("forked pairs done", flush=True)
    rows_f.close()


if __name__ == "__main__":
    main()
