"""Metrics and hypothesis checks from logged rows only (Section 7.5).

    python -m bac.experiments.report runs/pilot          # writes runs/pilot/report.md

Confidence intervals are bootstrap intervals that resample tasks (each task's
seeds and fault rates stay together); comparisons between systems use paired
bootstrap over the same tasks, seeds, fault rates and budgets. Runs made with
the scripted model are labelled as pipeline validation, never as results.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REVIEW = {"REQUIRES_REVIEW", "UNRESOLVED"}


def load(path):
    return [json.loads(l) for l in open(Path(path) / "rows.jsonl", encoding="utf-8")]


def boot_ci(groups: dict, stat, n=4000, seed=0):
    """groups: task -> list of values; resample tasks with replacement."""
    rng = random.Random(seed)
    keys = list(groups)
    if not keys:
        return (float("nan"),) * 3
    point = stat([v for k in keys for v in groups[k]])
    draws = []
    for _ in range(n):
        vals = [v for k in (rng.choice(keys) for _ in keys) for v in groups[k]]
        draws.append(stat(vals))
    draws.sort()
    return point, draws[int(0.025 * n)], draws[int(0.975 * n) - 1]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def paired(rows, a, b, metric, where=lambda r: True):
    """Per-task lists of metric(a) - metric(b) over matched (task, seed, p, budget) cells."""
    idx = {}
    for r in rows:
        if r["kind"] == "grid" and where(r):
            idx[(r["system"], r["task"], r["seed"], r["p"], r["budget"])] = r
    diffs = defaultdict(list)
    for (s, t, seed, p, m), r in idx.items():
        if s == a and (b, t, seed, p, m) in idx:
            diffs[t].append(metric(r) - metric(idx[(b, t, seed, p, m)]))
    return diffs


def fmt(ci, pct=True):
    k = 100 if pct else 1
    return f"{ci[0] * k:.1f} [{ci[1] * k:.1f}, {ci[2] * k:.1f}]"


def report(path) -> str:
    rows = load(path)
    cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    grid = [r for r in rows if r["kind"] == "grid"]
    systems = [s for s in ("bac", "b3m", "b1a", "b1", "b2") if any(r["system"] == s for r in grid)]
    out = []
    if cfg["model"] == "scripted":
        out += ["> **PIPELINE VALIDATION ONLY.** These runs use the scripted model on BAC-Build-mini. "
                "They test the harness and are not results of the paper.", ""]
    out += [f"# Report: model `{cfg['model']}`, {len({r['task'] for r in grid})} tasks, {cfg['seeds']} seeds", ""]

    out += ["## Pass rate by system and budget (95% bootstrap CI over tasks)", "",
            "| System | " + " | ".join(f"{m}x" for m in sorted({r['budget'] for r in grid})) + " |",
            "|---|" + "---|" * len({r['budget'] for r in grid})]
    for s in systems:
        cells = []
        for m in sorted({r["budget"] for r in grid}):
            g = defaultdict(list)
            for r in grid:
                if r["system"] == s and r["budget"] == m:
                    g[r["task"]].append(float(r["success"]))
            cells.append(fmt(boot_ci(g, mean)))
        out.append(f"| {s} | " + " | ".join(cells) + " |")

    out += ["", "## Resource use, safety and halts (all budgets and fault rates)", "",
            "| System | Median tokens | Median tool calls | Duplicate ops | Cap exceeded | Review halts |",
            "|---|---|---|---|---|---|"]
    for s in systems:
        rs = [r for r in grid if r["system"] == s]
        out.append(f"| {s} | {median([r['used_tokens'] for r in rs]):.0f} | {median([r['used_calls'] for r in rs]):.0f} | "
                   f"{sum(r.get('dups', 0) for r in rs)} | {mean([float(r.get('violated', False)) for r in rs]) * 100:.1f}% | "
                   f"{mean([float(r['status'] in REVIEW) for r in rs]) * 100:.1f}% |")

    herr = [r for r in rows if r.get("kind") == "harness_error"]
    if herr:
        out += ["", f"**Harness errors:** {len(herr)} cells failed in the harness (not a system outcome) and "
                "have no row; rerun with --resume to fill them. First: " + herr[0]["error"][:160].replace("|", "/")]
    out += ["", "## Hypotheses", ""]
    enforced = [x for x in ("bac", "b3m", "b1a") if x in systems]
    rs = [r for r in grid if r["system"] in enforced]
    v = sum(bool(r.get("violated")) for r in rs)
    h1 = [f"- **H1 (budget):** cap violations for {', '.join(x.upper() for x in enforced)}: {v} of {len(rs)} runs "
          f"({'holds' if v == 0 else 'FAILS'})."]
    lo = min((r["budget"] for r in grid), default=None)
    if lo is not None:
        ex = [f"{b.upper()} {mean([float(r.get('violated', False)) for r in grid if r['system'] == b and r['budget'] == lo]) * 100:.0f}%"
              for b in ("b1", "b2") if b in systems]
        if ex:
            h1.append(f"  Unenforced baselines over the cap at the tightest budget ({lo:g}x): {', '.join(ex)} of runs.")
    if "b1a" in systems:
        for m in sorted({r["budget"] for r in grid}):
            d = paired(grid, "bac", "b1a", lambda r: float(r["success"]), lambda r, m=m: r["budget"] == m)
            ci = boot_ci(d, mean)
            h1.append(f"  At {m:g}x, BAC minus B1a pass rate (both enforce the cap): {fmt(ci)} pp.")
    for base in ("b1", "b2"):
        if base in systems and lo is not None:
            d = paired(grid, "bac", base, lambda r: float(r["success"]), lambda r, lo=lo: r["budget"] == lo)
            ci = boot_ci(d, mean)
            h1.append(f"  At the tightest budget in the grid ({lo:g}x), BAC minus {base.upper()} pass rate: {fmt(ci)} pp "
                      f"({'holds' if ci[1] > 0 else 'not shown'}).")
    out += h1
    forks = [r for r in rows if r["kind"] == "fork"]
    pairs = defaultdict(dict)
    for r in forks:
        pairs[(r["task"], r["seed"])][r["system"]] = r
    full = {k: p for k, p in pairs.items() if "bac" in p and "b3m" in p}
    if full:
        dt = defaultdict(list)
        ds = defaultdict(list)
        for (t, seed), p in full.items():
            dt[t].append(p["bac"]["recovery_tokens"] - p["b3m"]["recovery_tokens"])
            ds[t].append(float(p["bac"]["success"]) - float(p["b3m"]["success"]))
        de = defaultdict(list)
        for (t, seed), p in full.items():
            de[t].append(p["bac"]["recovery_executions"] - p["b3m"]["recovery_executions"])
        ci_t = boot_ci(dt, mean)
        ci_m = boot_ci(dt, median)
        ci_e = boot_ci(de, mean)
        ci_s = boot_ci(ds, mean)
        tb = sum(p["bac"]["recovery_tokens"] for p in full.values())
        tm = sum(p["b3m"]["recovery_tokens"] for p in full.values())
        out.append(f"- **H2 (recovery, matched, {len(full)} forked failure states):** mean BAC minus B3m recovery "
                   f"tokens {ci_t[0]:.0f} [{ci_t[1]:.0f}, {ci_t[2]:.0f}] ({'lower for BAC' if ci_t[2] < 0 else 'not shown'}); "
                   f"pass-rate difference {fmt(ci_s)} pp, non-inferior if the lower bound is above -2 pp "
                   f"({'holds' if ci_s[1] * 100 > -2 else 'not shown'}).")
        out.append(f"  Secondary: median token difference {ci_m[0]:.0f} [{ci_m[1]:.0f}, {ci_m[2]:.0f}]; mean node-execution "
                   f"difference {ci_e[0]:.1f} [{ci_e[1]:.1f}, {ci_e[2]:.1f}]; total recovery tokens BAC {tb:,.0f} vs "
                   f"B3m {tm:,.0f}; pairs with fewer tokens for BAC {sum(v < 0 for vs in dt.values() for v in vs)}, "
                   f"equal {sum(v == 0 for vs in dt.values() for v in vs)}, more {sum(v > 0 for vs in dt.values() for v in vs)}.")
    d = paired(grid, "bac", "b3m", lambda r: float(r["status"] in REVIEW))
    if d:
        ci = boot_ci(d, mean)
        out.append(f"- **H3 (review halts):** BAC minus B3m review-halt rate {fmt(ci)} pp; holds if the upper bound "
                   f"is below 2 pp ({'holds' if ci[2] * 100 < 2 else 'not shown'}).")
    dups = {s: sum(r.get("dups", 0) for r in grid if r["system"] == s and r["p"] > 0) for s in systems}
    out.append(f"- **H4 (side effects):** duplicate logical operations under faults: "
               + ", ".join(f"{s.upper()} {n}" for s, n in dups.items())
               + f" ({'holds' if dups.get('bac', 1) == 0 and all(dups.get(b, 0) > 0 for b in ('b1', 'b1a', 'b2') if b in dups) else 'not shown'}).")
    out.append("- **H5 (attribution):** the forced-replay ablation is not run by this harness yet.")

    out += ["", "## Failure taxonomy (grid runs that did not succeed)", "", "| System | " + " | ".join(
        sorted({r['category'] for r in grid if not r['success']})) + " |",
            "|---|" + "---|" * len({r['category'] for r in grid if not r['success']})]
    cats = sorted({r["category"] for r in grid if not r["success"]})
    for s in systems:
        c = Counter(r["category"] for r in grid if r["system"] == s and not r["success"])
        out.append(f"| {s} | " + " | ".join(str(c.get(k, 0)) for k in cats) + " |")
    fails = Counter()
    for r in rows:
        for f in r.get("failures", []) + r.get("fork_failures", []):
            if f.get("detail") != "injected":
                fails[(r.get("system", "-"), f.get("kind", "?"), (f.get("detail") or "")[:120].replace("|", "/"))] += 1
    if fails:
        out += ["", "## Node failures other than injected faults (most common first)", "",
                "| System | Kind | Detail | Count |", "|---|---|---|---|"]
        out += [f"| {s} | {k} | {d or '-'} | {n} |" for (s, k, d), n in fails.most_common(15)]
    text = "\n".join(out) + "\n"
    (Path(path) / "report.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(report(sys.argv[1]))
