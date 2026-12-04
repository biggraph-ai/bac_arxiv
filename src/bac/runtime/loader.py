"""Build a runtime from a compiled .bac workflow and a set of bindings."""
from __future__ import annotations

from .graph import RNode

KIND = {"read": "read", "llm": "pure", "pure": "pure", "guard": "guard", "write": "mutate"}


def to_rnodes(cw, bindings: dict) -> dict[str, RNode]:
    nodes = {}
    for name, d in cw.decls.items():
        nodes[name] = RNode(name, KIND[d.kind], list(d.inputs), list(d.after), tuple(d.scopes),
                            llm=(d.kind == "llm"), fn=bindings.get(name), tool=d.tool,
                            reconstruct=d.reconstruct, terminal=d.terminal)
    return nodes


def build(cw, bindings: dict, ws, **kw):
    """Runtime for compiled workflow `cw` on workspace `ws`. Keyword arguments
    (faults, ledger, retry_cap, costs, b3m) go to Runtime; retry_cap defaults to
    the workflow's `retry` line."""
    from .engine import Runtime
    if "retry_cap" not in kw and cw.workflow.retry is not None:
        kw["retry_cap"] = cw.workflow.retry
    return Runtime(to_rnodes(cw, bindings), ws, **kw)
