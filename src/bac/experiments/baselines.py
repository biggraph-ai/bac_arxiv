"""Deployment baselines B1 and B2 (Section 7.2), run on the same tasks, tools and faults.

Neither has admission control: each charges a call after making it and is
hard-stopped once a cap has been crossed, as a production deployment would be.
Neither reconciles writes: a timed-out write is re-sent by local retry, which
the audit counts as a duplicate logical operation when the earlier effect had
already landed.

B1 (ReAct-style): one conversation; each step regenerates every target file
with the full history of earlier answers and error reports, writes, and runs
the tests; tool failures are retried locally up to k = 3 times.
B2 (static DAG with restart): the same graph each time, restarted from the
root after any failure, with only the latest error report as feedback.
B1a (B1 with admission): B1 plus BAC's admission rule and nothing else. Before
each model call it reserves the prompt's exact input bound plus an output cap
(the largest that fits, at least BAC's output floor) and makes the call with
that cap; before each tool call it checks the call budget. It stops instead of
crossing a cap, so it never exceeds one, but it neither reconciles writes nor
repairs selectively. BAC minus B1a isolates what reconciliation and recovery
cost or save at a fixed, enforced cap.
"""
from __future__ import annotations

import time
from pathlib import Path

from ..agents.repair import INSTRUCTIONS, PLAN_INSTRUCTIONS, RepairAgent, parse_code_block
from ..models import ModelError, ModelTimeout
from ..runtime.errors import NodeFailed
from ..runtime.faults import NODE_FAULT, FaultPlan
from ..runtime.tools import TOOLS
from ..runtime.workspace import View, Workspace, h_obj


class Stop(Exception):
    pass


class SoftLedger:
    def __init__(self, tokens=float("inf"), calls=float("inf"), latency=float("inf"), strict=False):
        self.tokens, self.calls, self.latency = tokens, calls, latency
        self.strict = strict                  # refuse a call that would cross the call cap (B1a)
        self.used_tokens = self.used_calls = 0
        self.t = 0.0
        self.violated = False

    def charge(self, tokens=0, calls=0, latency=0.0):
        if self.strict and calls and self.used_calls + calls > self.calls:
            raise Stop("BUDGET_STOP")
        self.used_tokens += tokens
        self.used_calls += calls
        self.t += latency
        if self.used_tokens > self.tokens or self.used_calls > self.calls or self.t > self.latency:
            self.violated = True
            raise Stop("BUDGET_STOP")


class Baseline:
    name = "base"
    k = 3

    def __init__(self, task, model, root, ledger: SoftLedger, faults: FaultPlan | None = None,
                 max_steps: int = 4, max_output_tokens: int = 4000, test_timeout: float = 60.0,
                 min_output: int | None = None, ceiling: float = 0):
        self.task, self.model, self.ledger = task, model, ledger
        self.ws = Workspace(Path(root))
        self.faults = faults or FaultPlan()
        self.max_steps, self.max_out = max_steps, max_output_tokens
        self.agent = RepairAgent(task, model, max_output_tokens, test_timeout, min_output=min_output,
                                 ceiling=ceiling)
        self.calls = self.dups = 0
        self.sent = set()
        self.start_tree = self.ws.tree_snapshot()
        self.model_calls = 0
        self.outputs = []                                 # output tokens of each model call
        self.failures = []

    def out_cap(self, prompt, instructions=INSTRUCTIONS):
        return self.max_out

    # ---- primitives with local retry
    def ask(self, path, src, history, plan=None):
        prompt = self.agent.prompt(path, src, history, plan)
        return parse_code_block(self._call(f"code_{path}", INSTRUCTIONS, prompt, parse_code_block))

    def make_plan(self, src, history=None):
        """The same planning call as BAC's plan node (tasks marked `plan` only)."""
        prompt = self.agent.plan_prompt(src)
        if history:
            prompt += "\n" + "\n".join(f"### ERROR REPORT {i}\n{str(d)[-3000:]}" for i, d in enumerate(history, 1))
        return self.agent.parse_plan(self._call("plan", PLAN_INSTRUCTIONS, prompt, self.agent.parse_plan))

    def targets(self, plan, res=None):
        if plan is None:
            return list(self.task["edit"])
        named = res.get("files", []) if res else []
        return sorted(set(plan["files"]) | set(named))

    def _call(self, node, instructions, prompt, check):
        """One model call with local retry; returns the text once check(text) accepts it."""
        path = node
        for attempt in range(self.k + 1):
            cap = self.out_cap(prompt, instructions)   # admission first (B1a may stop here), as in BAC
            fault = self.faults.draw(node, "llm")
            if fault:                            # the request was sent, no reply: its input tokens are spent
                self.ledger.charge(tokens=self.model.input_bound(instructions, prompt), latency=30.0)
                continue
            try:
                c = self.model.complete(instructions, prompt, cap, sample=attempt)
            except (ModelTimeout, ModelError) as e:
                if getattr(e, "transient", False):
                    self.ledger.charge(latency=30.0)
                    continue
                self.failures.append(dict(node=node, kind="model_error", detail=str(e)[:500]))
                raise Stop("MODEL_ERROR")
            self.model_calls += 1
            self.outputs.append(c.output_tokens)
            self.ledger.charge(tokens=c.tokens, latency=c.latency)
            try:
                check(c.text)
                return c.text
            except NodeFailed as e:
                self.failures.append(dict(node=node, kind="malformed", detail=str(e.detail or "")[:200]))
                continue
        raise Stop("TOOL_FAILURE")

    def write(self, path, content):
        tool, scope = TOOLS["overwrite"], (path,)
        op = ("overwrite", scope, h_obj(content))
        for attempt in range(self.k + 1):
            fault = self.faults.draw(f"w_{path}", "write")
            pre = self.ws.snapshot(scope)
            if op in self.sent and pre == tool.predict(pre, content, scope):
                self.dups += 1
            self.sent.add(op)
            self.calls += 1
            self.ledger.charge(calls=1, latency=1.0)
            try:
                res = tool.apply(self.ws, scope, content, fault)
            except TimeoutError:
                continue                                  # no reconciliation: retry blindly
            if res.get("ok"):
                return
        raise Stop("TOOL_FAILURE")

    def test(self):
        for attempt in range(self.k + 1):
            fault = self.faults.draw("tests", "read")
            self.ledger.charge(calls=1, latency=0.0)
            if fault:
                self.ledger.charge(latency=30.0)
                continue
            files = self.ws.tree_snapshot()
            with View(files) as d:
                try:
                    res = self.agent.run_tests(d, self.task["edit"])
                except NodeFailed:
                    continue
            self.ledger.charge(latency=res.latency)
            return res.value
        raise Stop("TOOL_FAILURE")

    def sources(self):
        """Reading the target files is a tool call, charged as BAC's `src` read node is."""
        self.ledger.charge(calls=1)
        return {p: (self.ws.read(p) or b"").decode() for p in self.task["edit"]}

    def run(self) -> dict:
        try:
            reason = self.loop()
        except Stop as s:
            reason = str(s)
        tree = dict(self.start_tree)
        for p in self.task["edit"]:
            tree[p] = self.ws.read(p)
        with View({p: b for p, b in tree.items() if b is not None}) as d:
            oracle_ok = self.agent.oracle(d)
        status = reason
        success = status == "PASS" and oracle_ok
        category = "success" if success else ("graph_pass_oracle_fail" if status == "PASS" else status)
        return dict(status=status, success=success, category=category, calls=self.calls, dups=self.dups,
                    used_tokens=self.ledger.used_tokens, used_calls=self.ledger.used_calls,
                    violated=self.ledger.violated, model_calls=self.model_calls, outputs=self.outputs,
                    failures=self.failures[-8:])


class B1(Baseline):
    name = "b1"

    def loop(self):
        history = []
        src0 = self.sources()
        plan = self.make_plan(src0) if self.task.get("plan") else None
        todo = self.targets(plan)
        for step in range(self.max_steps):
            for p in todo:
                content = self.ask(p, src0, history, plan)
                self.write(p, content)
            res = self.test()
            if res["passed"]:
                return "PASS"
            history.append(res["log"])
            todo = self.targets(plan, res)
        return "REPAIR_LIMIT"


class B1a(B1):
    """B1 with BAC's admission rule (exact input bound + adaptive output cap) and nothing else."""
    name = "b1a"

    def out_cap(self, prompt, instructions=INSTRUCTIONS):
        led = self.ledger                              # model calls cost tokens; tool calls cost calls
        bound = self.model.input_bound(instructions, prompt)
        floor, top = self.agent.output_range()
        cap = min(top, led.tokens - led.used_tokens - bound)
        if cap < floor:
            raise Stop("BUDGET_STOP")                 # refuse rather than cross the cap
        return int(cap)


class B2(Baseline):
    name = "b2"

    def loop(self):
        last = []
        src0 = self.sources()
        for step in range(self.max_steps):
            try:
                plan = self.make_plan(src0, last) if self.task.get("plan") else None
                for p in self.targets(plan):
                    content = self.ask(p, src0, last, plan)
                    self.write(p, content)
                res = self.test()
            except Stop as s:
                if str(s) == "BUDGET_STOP":
                    raise
                last = ["tool failure; restarting from the root"]
                continue
            if res["passed"]:
                return "PASS"
            last = [res["log"]]
        return "REPAIR_LIMIT"
