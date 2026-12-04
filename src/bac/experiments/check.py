"""Integrity checks on a run folder, read from rows.jsonl alone (safe while a run is in progress).

    python -m bac.experiments.check runs/heldout-5.4 [runs/heldout-torn-5.4 ...]

Hard failures (exit code 1) are violations of a proved property or a broken harness:
  - a duplicate logical write by BAC or B3m (Proposition 2);
  - a budget overrun by BAC, B3m or B1a, in the flag or in the numbers (Proposition 1a);
  - a scored patch that does not reproduce the snapshots (PATCH_MISMATCH);
  - a cell that failed in the harness (harness_error; finish it with --resume).
Warnings flag what makes a hypothesis untestable or suggests the fault injector is idle:
  - fewer forked pairs than task x seed, or forks that did not complete;
  - no duplicates for a baseline without reconciliation under faults;
  - in a torn-write run, BAC failures under faults that are not review halts.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ENFORCED = ("bac", "b3m", "b1a")
RECONCILED = ("bac", "b3m")
UNRECONCILED = ("b1", "b1a", "b2")


def load(path):
    with open(Path(path) / "rows.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def check(path) -> int:
    rows = load(path)
    cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    grid = [r for r in rows if r["kind"] == "grid"]
    forks = [r for r in rows if r["kind"] == "fork"]
    fails, warns = [], []
    print(f"== {path}: {len(grid)} grid runs, {len(forks)} fork rows, torn writes {cfg.get('torn_writes', 'on')}")

    dups = [r for r in grid if r["system"] in RECONCILED and r.get("dups", 0)]
    (fails if dups else []).append(f"duplicate writes by BAC/B3m in {len(dups)} runs, e.g. "
                                   f"{[(r['task'], r['system'], r['seed'], r['p'], r['budget']) for r in dups[:3]]}")
    over = [r for r in grid if r["system"] in ENFORCED and (r.get("violated")
            or r["used_tokens"] > r["budget_tokens"] + 1e-9 or r["used_calls"] > r["budget_calls"] + 1e-9)]
    (fails if over else []).append(f"budget overrun by BAC/B3m/B1a in {len(over)} runs, e.g. "
                                   f"{[(r['task'], r['system'], r['used_tokens'], r['budget_tokens']) for r in over[:3]]}")
    mism = [r for r in grid if r.get("category") == "PATCH_MISMATCH" or r.get("status") == "PATCH_MISMATCH"]
    (fails if mism else []).append(f"PATCH_MISMATCH in {len(mism)} runs")
    herr = [r for r in rows if r["kind"] == "harness_error"]
    (fails if herr else []).append(f"{len(herr)} harness errors (rerun with --resume); first: "
                                   f"{herr[0]['error'][:120] if herr else ''}")

    present = {r['system'] for r in grid}
    for s in (x for x in UNRECONCILED if x in present):
        n = {p: sum(r.get("dups", 0) for r in grid if r["system"] == s and r["p"] == p)
             for p in sorted({r["p"] for r in grid if r["p"] > 0})}
        if n and not any(n.values()):
            warns.append(f"{s.upper()} has no duplicate write under faults {n}: is the injector hitting writes?")
        elif n:
            print(f"   {s.upper()} duplicates by fault rate: {n}")
    if not cfg.get("no_fork"):
        tasks = {r["task"] for r in grid}
        want = len(tasks) * int(cfg.get("seeds", 1))
        pairs = Counter((r["task"], r["seed"]) for r in forks)
        full = sum(1 for v in pairs.values() if v == 2)
        if full < want:
            warns.append(f"{full} of {want} forked pairs present (H2 sample)")
        else:
            print(f"   forked pairs: {full} of {want}")
    if cfg.get("torn_writes") == "on":
        bac_fail = Counter(r["category"] for r in grid if r["system"] == "bac" and r["p"] > 0 and not r["success"])
        print(f"   BAC failures under torn-write faults: {dict(bac_fail)}")
        odd = {k: v for k, v in bac_fail.items() if k not in ("REQUIRES_REVIEW", "BUDGET_STOP", "REPAIR_LIMIT")}
        if odd:
            warns.append(f"BAC failures other than review halts, budget stops or repair limits: {odd}")
    low = min((r["budget"] for r in grid), default=None)
    if low is not None:
        at = {s: sum(r["success"] for r in grid if r["system"] == s and r["budget"] == low) for s in ENFORCED if s in present}
        print(f"   passes at the tightest budget ({low:g}x) for BAC/B3m/B1a: {at}")

    for m in fails:
        print(f"   FAIL  {m}")
    for m in warns:
        print(f"   WARN  {m}")
    if not fails:
        print("   PASS  no duplicate by BAC/B3m, no overrun by BAC/B3m/B1a, no patch mismatch, no harness error")
    return 1 if fails else 0


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:]) or []
    if not paths:
        print(__doc__)
        return 2
    return max(check(p) for p in paths)


if __name__ == "__main__":
    sys.exit(main())
