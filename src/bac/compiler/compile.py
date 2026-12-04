"""Lowering, checking and scenario execution for the BAC surface language.

compile_source() parses a .bac file, runs front-end checks, lowers each
workflow onto the reference model's graph (bac.reference.recovery_ref.Node) and
runs the reference compiler's W1-W6 and A1 checks. Every error becomes a
Diagnostic with a code, a source position and, where it helps, a witness: the
cycle, path or pair of writers that breaks the rule.

Function bodies are not part of the language. An LLM, pure or guard node is
bound to a Python callable by name at run time (a "binding"), the way Panini
binds decision models and tools through adapters.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..reference import recovery_ref as ref
from ..reference.mutate_ref import Env
from .syntax import BacSyntaxError, NodeDecl, Scenario, Span, Workflow, parse

KIND = {"read": "read", "llm": "pure", "pure": "pure", "guard": "guard", "write": "mutate"}


@dataclass
class Diagnostic:
    code: str
    message: str
    span: Span
    witness: tuple[str, ...] = ()

    def __str__(self) -> str:
        w = f" [witness: {' -> '.join(self.witness)}]" if self.witness else ""
        return f"{self.span}: {self.code}: {self.message}{w}"


class BacCompileError(Exception):
    def __init__(self, diagnostics: list[Diagnostic]):
        super().__init__("\n".join(str(d) for d in diagnostics))
        self.diagnostics = diagnostics


@dataclass
class CompiledWorkflow:
    name: str
    decls: dict[str, NodeDecl]
    order: list[str]
    workflow: Workflow
    checks: tuple[str, ...] = ("syntax", "names", "W1", "W2", "W4", "W5", "W6", "A1", "terminals")
    deferred: tuple[str, ...] = ("A4 external writes (runtime)", "A6 overhead bounds (runtime)",
                                 "budget admission (runtime)", "multi-scope views")

    def nodes(self, bindings: dict | None = None) -> dict[str, ref.Node]:
        """A fresh reference graph; bindings map node names to callables."""
        bindings = bindings or {}
        out = {}
        for name, d in self.decls.items():
            n = ref.Node(name, KIND[d.kind], d.inputs, scope=(d.scopes[0] if d.scopes else None),
                         fn=bindings.get(name), llm=(d.kind == "llm"), after=d.after)
            if d.kind == "write":
                n.tool = d.tool
            out[name] = n
        return out


# ---------------------------------------------------------------- checks
def _cycle(decls: dict[str, NodeDecl]) -> list[str] | None:
    deps = {n: [p for p in d.inputs + d.after if p in decls] for n, d in decls.items()}
    color, stack = {}, []

    def visit(n):
        color[n] = 1; stack.append(n)
        for p in deps[n]:
            if color.get(p) == 1:
                return stack[stack.index(p):] + [p]
            if p not in color:
                found = visit(p)
                if found:
                    return found
        color[n] = 2; stack.pop()
        return None

    for n in decls:
        if n not in color:
            found = visit(n)
            if found:
                return list(reversed(found))
    return None


def _front_end(wf: Workflow, engine: str = "reference") -> tuple[dict[str, NodeDecl], list[Diagnostic]]:
    diags: list[Diagnostic] = []
    decls: dict[str, NodeDecl] = {}
    for d in wf.nodes:
        if d.name in decls:
            diags.append(Diagnostic("BAC-E101", f"node '{d.name}' is declared twice", d.span))
        decls[d.name] = d
    for d in wf.nodes:
        for ref_name, span in d.refs.items():
            if ref_name not in decls:
                diags.append(Diagnostic("BAC-E102", f"'{d.name}' refers to unknown node '{ref_name}'", span))
        if d.kind in ("read", "write") and len(d.scopes) > 1 and engine == "reference":
            diags.append(Diagnostic("BAC-E401", f"{d.kind} '{d.name}' spans {len(d.scopes)} files; multi-file "
                                    "scopes are supported by the runtime (engine='runtime'), not by the "
                                    "reference model", d.span))
        if d.kind == "write":
            gate = d.inputs[0] if len(d.inputs) == 1 else None
            if gate is None or gate not in decls or decls[gate].kind != "guard":
                diags.append(Diagnostic("BAC-E202", f"W2: write '{d.name}' must take exactly one input, "
                                        "its gating guard", d.span))
    if diags:
        return decls, diags
    cyc = _cycle(decls)
    if cyc:
        diags.append(Diagnostic("BAC-E201", "W1: the graph is cyclic", decls[cyc[0]].span, tuple(cyc)))
        return decls, diags
    consumers = {n: [m for m, e in decls.items() if n in e.inputs or n in e.after] for n in decls}
    for d in decls.values():
        if d.kind != "guard":
            continue
        if d.terminal and consumers[d.name]:
            diags.append(Diagnostic("BAC-E301", f"guard '{d.name}' is declared terminal but feeds "
                                    f"{', '.join(consumers[d.name])}", d.span))
        if not d.terminal and not consumers[d.name]:
            diags.append(Diagnostic("BAC-E302", f"guard '{d.name}' has no consumers; declare it terminal", d.span))
    if not any(d.terminal for d in decls.values()):
        diags.append(Diagnostic("BAC-E303", "workflow has no terminal guard", wf.span))
    return decls, diags


CODES = (("W5", "BAC-E205"), ("W4", "BAC-E204"), ("W1", "BAC-E201"), ("A1", "BAC-E210"))


def _reference_checks(cw: CompiledWorkflow) -> list[Diagnostic]:
    try:
        cw.order, _ = ref.compile_graph(cw.nodes())
        return []
    except ref.CompileError as e:
        msg = str(e)
        code = next((c for prefix, c in CODES if msg.startswith(prefix)),
                    "BAC-E206" if "unordered" in msg else "BAC-E200")
        names = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", msg) if w in cw.decls]
        span = cw.decls[names[0]].span if names else cw.workflow.span
        if code == "BAC-E206":
            msg = "W6: " + msg + "; order it with 'after' or make it an input of the writer"
        return [Diagnostic(code, msg, span, tuple(names) if code == "BAC-E204" else ())]


def _runtime_checks(cw: CompiledWorkflow) -> list[Diagnostic]:
    from ..runtime.graph import GraphError, compile_graph
    from ..runtime.loader import to_rnodes
    try:
        cw.order, _, _ = compile_graph(to_rnodes(cw, {}))
        return []
    except GraphError as e:
        code = {"W1": "BAC-E201", "W4": "BAC-E204", "W5": "BAC-E205", "W6": "BAC-E206",
                "A1": "BAC-E210"}.get(e.code, "BAC-E200")
        names = [n for n in e.nodes if n in cw.decls]
        span = cw.decls[names[0]].span if names else cw.workflow.span
        return [Diagnostic(code, f"{e.code}: {e.message}", span, tuple(names) if e.code == "W4" else ())]


def compile_source(source: str, engine: str = "reference") -> dict[str, CompiledWorkflow]:
    """engine='reference' checks against the reference model (single-file scopes);
    engine='runtime' checks against the runtime graph, which supports multi-file scopes."""
    try:
        flows = parse(source)
    except BacSyntaxError as e:
        raise BacCompileError([Diagnostic(e.code, e.detail, e.span)]) from None
    out, diags = {}, []
    for wf in flows:
        decls, d = _front_end(wf, engine)
        if d:
            diags += d
            continue
        cw = CompiledWorkflow(wf.name, decls, [], wf)
        d = _reference_checks(cw) if engine == "reference" else _runtime_checks(cw)
        if d:
            diags += d
            continue
        out[wf.name] = cw
    if diags:
        raise BacCompileError(diags)
    return out


# ---------------------------------------------------------------- scenarios
@dataclass
class ScenarioResult:
    title: str
    outcome: dict
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def run_scenario(cw: CompiledWorkflow, sc: Scenario, bindings: dict) -> ScenarioResult:
    env = Env(scopes=())
    for path, content in sc.files.items():
        env.files[path] = [[content, "w"]]
    faults: dict[str, list] = {}
    for kind, node, _ in sc.faults:
        faults.setdefault(node, []).append(kind)
    writers = [d for d in cw.decls.values() if d.kind == "write"]
    rt = ref.Runtime(cw.nodes(bindings), env, faults=faults,
                     reconstruct=all(d.reconstruct for d in writers),
                     retry_cap=cw.workflow.retry if cw.workflow.retry is not None else 3)
    out = ref.run_task(rt, r_max=cw.workflow.repairs if cw.workflow.repairs is not None else 3)
    got = {"status": out["status"], "success": out["success"], "calls": env.calls,
           "repairs": out["repairs"], "retries": out["retries"]}
    failures = []
    for x in sc.expectations:
        if x.what == "runs":
            actual = sum(v for k, v in rt.execs.items() if k.rstrip("'") == x.node)
        else:
            actual = got[x.what]
        if actual != x.value:
            label = f"runs {x.node}" if x.what == "runs" else x.what
            failures.append(f"{x.span}: expected {label} {x.value}, got {actual}")
    return ScenarioResult(sc.title, got, failures)


def run_scenarios(cw: CompiledWorkflow, bindings: dict) -> list[ScenarioResult]:
    return [run_scenario(cw, sc, bindings) for sc in cw.workflow.scenarios]
