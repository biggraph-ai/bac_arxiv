"""Probe the model with the exact prompts the pilot sends, and print any API error in full.

    python -m bac.experiments.probe --model gpt-5.4-2026-03-05 --tasks config,calc,dates

For each task and each editable file it sends (1) the first coder prompt and (2) a repair
prompt carrying the real pytest output of the unmodified task as ERROR REPORT 1, both
live (no cache), with a small output cap. Each line reports OK with token counts, or the
error class and message. Nothing is written except probe.jsonl in --out (if given).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path

from ..agents.repair import INSTRUCTIONS, RepairAgent
from ..models import ModelError, ModelTimeout, OpenAIModel
from ..runtime.workspace import View
from .run import load_tasks, materialize


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--max-output-tokens", type=int, default=2000)
    ap.add_argument("--model-timeout", type=float, default=300.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--url", default="", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    tasks, _ = load_tasks(set(filter(None, args.tasks.split(","))))
    model = OpenAIModel(args.model, reasoning_effort=args.reasoning_effort, timeout=args.model_timeout)
    if args.url:
        model.url = args.url
    results = []
    for t in tasks:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            root = Path(d)
            materialize(t, root)
            agent = RepairAgent(t, model, args.max_output_tokens, 60.0)
            src = agent.read_sources(root, list(t["edit"]))
            files = {str(p.relative_to(root).as_posix()): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            with View(files) as v:
                log = agent.run_tests(v, list(t["edit"])).value["log"]
        for path in t["edit"]:
            for shape, delta in (("first", None), ("repair", [log])):
                prompt = agent.prompt(path, src, delta)
                row = dict(task=t["id"], file=path, shape=shape, prompt_chars=len(prompt),
                           input_bound=model.input_bound(INSTRUCTIONS, prompt))
                try:
                    c = model.complete(INSTRUCTIONS, prompt, args.max_output_tokens)
                    row.update(ok=True, input_tokens=c.input_tokens, output_tokens=c.output_tokens,
                               text_chars=len(c.text), has_code="```" in c.text)
                except (ModelError, ModelTimeout) as e:
                    row.update(ok=False, error=type(e).__name__, transient=getattr(e, "transient", None),
                               message=str(e))
                except Exception as e:                       # anything else is a harness bug
                    row.update(ok=False, error=type(e).__name__, message=str(e),
                               trace=traceback.format_exc()[-1500:])
                results.append(row)
                print(json.dumps(row), flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "probe.jsonl").write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    bad = [r for r in results if not r["ok"]]
    print(f"\n{len(results) - len(bad)}/{len(results)} calls OK", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
