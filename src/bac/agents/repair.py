"""A repository-repair agent expressed as a BAC workflow.

For a task with files F1..Fn to edit, the generated workflow is

    read  src   = file F1, ..., Fn;                         pre-write snapshot
    llm   code_i(src);                                      one coder per file
    guard val_i(code_i);                                    syntax gate (W2)
    write w_i(val_i) to file Fi using overwrite reconstruct from_state;
    read  tests = file F1, ..., Fn after w_1 ... after w_n;  pytest in the view
    guard tests_ok(tests) terminal diagnostics pytest;

For a task marked `plan`, one planning call reads every file first and names the
files to change; each coder takes the plan as a second input, and a coder whose
file the plan does not name makes no model call and returns the file unchanged
(its write is then an identity write, elided by the scope log):

    llm   plan(src);
    llm   code_i(src, plan);

The pytest diagnostic names the failing files (from tracebacks, and by the
tests/test_<module>.py convention), so the repair-locus rule repairs only their
coders; a repaired coder always calls the model, even for a file the plan skipped. Model errors map onto the runtime's failure classes:
timeouts and transient errors are retryable, malformed output is retryable,
anything else goes to repair.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

from ..models import Model, ModelError, ModelTimeout
from ..runtime import Cost, Costed
from ..runtime.errors import NodeFailed

INSTRUCTIONS = ("You repair Python code. Reply with the complete new content of the file marked "
                "'(edit this file)', in one ```python code block, and nothing else.")
PLAN_INSTRUCTIONS = ("You plan a repair of a small Python package. Name every file that must change, one "
                     "per line as 'EDIT <path>', using the paths shown. Then add at most five short lines "
                     "saying what to change in each file. Name no file that is already correct.")
PLAN_RE = re.compile(r"^\s*EDIT\s+`?([^\s`]+)`?\s*$", re.M)
CODE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.S)


def file_node(path: str) -> str:
    return re.sub(r"\W", "_", path.rsplit(".", 1)[0])


def parse_code_block(text: str) -> str:
    m = CODE_RE.search(text)
    if not m:
        raise NodeFailed("malformed", detail="no code block in model output")
    return m.group(1)


IMPORT_RE = re.compile(r"^\s*(?:from\s+(\w+)\s+import|import\s+(\w+))", re.M)


def files_named(log: str, files, sources: dict | None = None) -> list:
    """The declared pytest diagnostic parser: owned files in tracebacks, plus, for every failing
    test file, the package modules it imports directly or transitively (read from `sources`,
    {path: text}); without sources, <m>.py for a failing tests/test_<m>.py."""
    files = set(files)
    named = {f for f in files if re.search(r'(^|[\s/"])' + re.escape(f) + r'[:"]', log, re.M)}
    failing = sorted(set(re.findall(r"(tests/test_\w+\.py)", log)))
    if sources is None:
        named |= {f"{t[len('tests/test_'):-3]}.py" for t in failing} & files
        return sorted(named)
    todo = [t for t in failing if t in sources]
    seen = set()
    while todo:
        cur = todo.pop()
        for a, b in IMPORT_RE.findall(sources.get(cur, "")):
            f = f"{a or b}.py"
            if f in files and f not in seen:
                seen.add(f)
                todo.append(f)
    return sorted(named | seen)


class RepairAgent:
    def __init__(self, task: dict, model: Model, max_output_tokens: int = 4000,
                 test_timeout: float = 60.0, budget: dict | None = None, retry: int = 3, repairs: int = 3,
                 min_output: int | None = None, ceiling: float = 0):
        self.task, self.model, self.max_out = task, model, max_output_tokens
        self.min_output = min_output                      # calibrated output floor (None: MIN_OUTPUT)
        self.ceiling = ceiling                            # per-call cap as a multiple of the floor (0: off)
        self.test_timeout, self.budget, self.retry, self.repairs = test_timeout, budget, retry, repairs
        self.calls = []                                   # (node, tokens, cached) for every model call
        self.tries = {}                                   # (node, prompt) -> sample index of the last call

    def reset_samples(self, state=None):
        """Set the sample indices to `state` (a copy taken at a fork; empty if None). The fork harness
        calls this before each arm, so both arms send the same requests from the fork on: their first
        repair is the same cache entry, which is the frozen repair of the primary comparison."""
        self.tries = dict(state or {})

    def output_range(self):
        """(floor, ceiling) for one coder call's output cap. The ceiling stops one runaway
        reply from spending the whole remaining budget; it applies only with a calibrated floor."""
        floor = min(self.max_out, self.min_output or self.MIN_OUTPUT)
        top = self.max_out
        if self.min_output and self.ceiling:
            top = min(top, max(floor, int(self.ceiling * self.min_output)))
        return floor, top

    # ---- workflow
    def source(self) -> str:
        t = self.task
        files = ", ".join(f'"{f}"' for f in t["edit"])
        after = " ".join(f"after w_{file_node(f)}" for f in t["edit"])
        lines = [f"workflow {file_node(t['id'])} {{", f"  retry {self.retry};", f"  repairs {self.repairs};",
                 f"  read  src = file {files};"]
        planned = bool(t.get("plan"))
        if planned:
            lines.append("  llm   plan(src);")
        for f in t["edit"]:
            n = file_node(f)
            lines += [f"  llm   code_{n}(src{', plan' if planned else ''});", f"  guard val_{n}(code_{n});",
                      f'  write w_{n}(val_{n}) to file "{f}" using overwrite reconstruct from_state;']
        lines += [f"  read  tests = file {files} {after};", "  guard tests_ok(tests) terminal diagnostics pytest;", "}"]
        return "\n".join(lines) + "\n"

    # ---- prompts
    def prompt(self, path: str, src: dict, delta, plan=None) -> str:
        parts = [f"TASK {self.task['id']}", "ISSUE:", self.task["issue"], ""]
        if plan is not None:
            parts += ["### PLAN", plan["text"].strip(), ""]
        for f, text in src.items():
            tag = "(edit this file)" if f == path else "(context)"
            parts += [f"### FILE {f} {tag}", "```python", (text or "").rstrip("\n"), "```", ""]
        for i, d in enumerate(delta or [], 1):
            parts += [f"### ERROR REPORT {i}", str(d)[-3000:], ""]
        return "\n".join(parts)

    def plan_prompt(self, src: dict) -> str:
        parts = [f"TASK {self.task['id']}", "### PLAN REQUEST", "ISSUE:", self.task["issue"], ""]
        for f, text in src.items():
            parts += [f"### FILE {f}", "```python", (text or "").rstrip("\n"), "```", ""]
        return "\n".join(parts)

    def parse_plan(self, text: str) -> dict:
        files = [f for f in PLAN_RE.findall(text) if f in self.task["edit"]]
        if not files:
            raise NodeFailed("malformed", detail="plan names no editable file")
        return {"files": sorted(set(files)), "text": text.strip()[:2000]}

    # ---- bindings
    def bindings(self) -> dict:
        b = {"src": self.read_sources, "tests": self.run_tests, "tests_ok": self.judge}
        if self.task.get("plan"):
            b["plan"] = self.planner()
        for f in self.task["edit"]:
            n = file_node(f)
            b[f"code_{n}"] = self.coder(f)
            b[f"val_{n}"] = self.validator(f)
        return b

    @staticmethod
    def read_sources(view, paths):
        return {p: ((view / p).read_text(encoding="utf-8", errors="replace") if (view / p).is_file() else "") for p in paths}

    MIN_OUTPUT = 256      # output floor when no calibrated floor is given

    def coder(self, path):
        """A coder whose output cap adapts to the budget: admission calls cmax() with the
        remaining tokens, which picks the largest cap that fits (at most max_output_tokens,
        at least the output floor), and the call is then made with exactly that cap, so the
        bound stays exact (A3). The floor is the smallest call worth making: a calibrated
        per-task value when the harness supplies one, else MIN_OUTPUT. A reply cut off at the
        cap fails to parse and is retried as malformed, with a fresh sample."""
        agent = self
        cap = {"max_out": agent.max_out}

        def skip(plan, delta):
            return plan is not None and path not in plan["files"] and not delta

        def code(src, plan=None, delta=None):
            if skip(plan, delta):                 # not in the plan: no call, file unchanged
                return Costed(src.get(path, ""), tokens=0, latency=0.0)
            prompt = agent.prompt(path, src, delta, plan)
            key = (path, prompt)
            k = agent.tries[key] = agent.tries.get(key, -1) + 1   # a retry is a new sample, not a cache hit
            try:
                c = agent.model.complete(INSTRUCTIONS, prompt, cap["max_out"], sample=k)
            except ModelTimeout:
                raise NodeFailed("timeout", latency=getattr(agent.model, "timeout", 0)) from None
            except ModelError as e:
                raise NodeFailed("transient" if e.transient else "model_error", detail=str(e)) from None
            agent.calls.append((f"code_{file_node(path)}", c.tokens, c.cached))
            try:
                body = parse_code_block(c.text)
            except NodeFailed as e:
                raise NodeFailed("malformed", tokens=c.tokens, latency=c.latency) from None
            return Costed(body, tokens=c.tokens, latency=c.latency)

        def cmax(src, plan=None, delta=None, remaining=float("inf")):
            if skip(plan, delta):
                return Cost(tokens=0, latency=0.0)
            p = agent.prompt(path, src, delta, plan)
            prompt_bound = agent.model.input_bound(INSTRUCTIONS, p)
            floor, top = agent.output_range()
            cap["max_out"] = int(max(floor, min(top, remaining - prompt_bound)))
            return Cost(tokens=prompt_bound + cap["max_out"], latency=getattr(agent.model, "timeout", 300.0),
                        input_tokens=prompt_bound)

        code.cmax = cmax
        code.fits_budget = True
        return code

    def planner(self):
        """The planning call: same admission rule as a coder (exact input bound, adaptive cap)."""
        agent = self
        cap = {"max_out": agent.max_out}

        def plan(src, delta=None):
            prompt = agent.plan_prompt(src)
            if delta:
                prompt += "\n" + "\n".join(f"### ERROR REPORT {i}\n{str(d)[-3000:]}" for i, d in enumerate(delta, 1))
            k = agent.tries[("plan", prompt)] = agent.tries.get(("plan", prompt), -1) + 1
            try:
                c = agent.model.complete(PLAN_INSTRUCTIONS, prompt, cap["max_out"], sample=k)
            except ModelTimeout:
                raise NodeFailed("timeout", latency=getattr(agent.model, "timeout", 0)) from None
            except ModelError as e:
                raise NodeFailed("transient" if e.transient else "model_error", detail=str(e)) from None
            agent.calls.append(("plan", c.tokens, c.cached))
            try:
                out = agent.parse_plan(c.text)
            except NodeFailed:
                raise NodeFailed("malformed", tokens=c.tokens, latency=c.latency) from None
            return Costed(out, tokens=c.tokens, latency=c.latency)

        def cmax(src, delta=None, remaining=float("inf")):
            p = agent.plan_prompt(src)
            if delta:
                p += "\n" + "\n".join(f"### ERROR REPORT {i}\n{str(d)[-3000:]}" for i, d in enumerate(delta, 1))
            bound = agent.model.input_bound(PLAN_INSTRUCTIONS, p)
            floor, top = agent.output_range()
            cap["max_out"] = int(max(floor, min(top, remaining - bound)))
            return Cost(tokens=bound + cap["max_out"], latency=getattr(agent.model, "timeout", 300.0),
                        input_tokens=bound)

        plan.cmax = cmax
        plan.fits_budget = True
        return plan

    @staticmethod
    def validator(path):
        def val(content):
            try:
                compile(content, path, "exec")
                return {"ok": True, "value": content}
            except SyntaxError as e:
                return {"ok": False, "value": content, "delta": f"{path}: SyntaxError: {e}", "files": [path]}
        return val

    def run_tests(self, view, paths):
        t0 = time.monotonic()
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                               cwd=view, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.test_timeout)
        except subprocess.TimeoutExpired:
            raise NodeFailed("timeout", latency=self.test_timeout) from None
        log = (r.stdout + r.stderr)[-4000:]
        srcs = {str(q.relative_to(view).as_posix()): q.read_text(encoding="utf-8", errors="replace")
                for q in Path(view).rglob("*.py")}
        return Costed({"passed": r.returncode == 0, "log": log, "files": files_named(log, self.task["edit"], srcs)},
                      latency=time.monotonic() - t0)

    @staticmethod
    def judge(res):
        return {"ok": res["passed"], "delta": res["log"], "files": res["files"]}

    # ---- oracle
    def oracle(self, tree_dir) -> bool:
        for name, content in self.task["hidden"].items():
            q = tree_dir / "hidden_tests" / name
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(content, encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "hidden_tests"],
                           cwd=tree_dir, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.test_timeout)
        return r.returncode == 0
