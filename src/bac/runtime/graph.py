"""Runtime graph and its compile-time checks, generalized to multi-file scopes.

A Read may declare several files; each file is bound separately to the
pre-write or post-write version of its owner (W6), and the Read receives one
coherent view of all of them. A writer's scope may span several files
(rename). W1, W4, W5, W6 and A1 are checked as in the reference model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tools import PREDICTABLE


class GraphError(Exception):
    def __init__(self, code: str, message: str, nodes=()):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.nodes = code, message, tuple(nodes)


@dataclass
class RNode:
    id: str
    kind: str                         # read | pure | guard | mutate
    inputs: list = field(default_factory=list)
    after: list = field(default_factory=list)
    scope: tuple = ()
    llm: bool = False
    fn: object = None
    tool: str | None = None
    reconstruct: str | None = None
    terminal: bool = False
    versions: dict = field(default_factory=dict)      # reads: path -> 'pre' | 'post' | 'unowned'
    base_fn: object = None
    deltas: list = field(default_factory=list)

    def __post_init__(self):
        if self.base_fn is None:
            self.base_fn = self.fn


def ancestors(nodes, nid):
    seen, stack = set(), list(nodes[nid].inputs) + list(nodes[nid].after)
    while stack:
        p = stack.pop()
        if p not in seen:
            seen.add(p)
            stack += nodes[p].inputs + nodes[p].after
    return seen


def compile_graph(nodes: dict[str, RNode]):
    """Returns (topological order, state edges [(writer, read)], owner map path -> writer)."""
    owner = {}
    for n in nodes.values():
        if n.kind == "mutate":
            if n.tool not in PREDICTABLE:
                raise GraphError("A1", f"writer {n.id} uses tool {n.tool!r}, whose post-state is not predictable", [n.id])
            for p in n.scope:
                if p in owner:
                    raise GraphError("W5", f"two writers for {p}: {owner[p]} and {n.id}", [owner[p], n.id])
                owner[p] = n.id
    state = []
    for n in nodes.values():
        if n.kind != "read":
            continue
        n.versions = {}
        for p in n.scope:
            w = owner.get(p)
            if w is None:
                n.versions[p] = "unowned"
            elif n.id in ancestors(nodes, w):
                n.versions[p] = "pre"
            elif w in ancestors(nodes, n.id):
                n.versions[p] = "post"
                if (w, n.id) not in state:
                    state.append((w, n.id))
            else:
                raise GraphError("W6", f"read {n.id} is unordered with writer {w} of {p}", [n.id, w])
    succs = {nid: [m.id for m in nodes.values() if nid in m.inputs or nid in m.after] for nid in nodes}
    for w, r in state:
        if r not in succs[w]:
            succs[w].append(r)
    terminals = [t for t in nodes.values() if t.kind == "guard" and not succs[t.id]]
    for t in terminals:
        cone = ancestors(nodes, t.id)
        for rid in cone:
            r = nodes[rid]
            if r.kind != "read":
                continue
            for p, v in r.versions.items():
                if v != "pre":
                    continue
                w = owner[p]
                if rid in t.inputs:
                    raise GraphError("W4", f"terminal guard {t.id} reads the pre-write version of {p}", [t.id, rid])
                wanc = set(owner.values())           # refined W4: any writer's input cone
                for ww in set(owner.values()):
                    wanc |= ancestors(nodes, ww)
                stack, seen = [rid], set()
                while stack:
                    x = stack.pop()
                    for y in succs[x]:
                        if nodes[y].kind == "mutate" or y in seen or (y not in cone and y != t.id):
                            continue
                        seen.add(y)
                        if y != t.id and y not in wanc:
                            raise GraphError("W4", f"terminal guard {t.id} observes the pre-write version of {p} "
                                             f"through {y}, outside every writer's input cone", [t.id, rid, y])
                        stack.append(y)
    for w in {owner[p] for p in owner}:
        readers = [r for ww, r in state if ww == w]
        if not any(r in ancestors(nodes, t.id) for r in readers for t in terminals):
            raise GraphError("W4", f"writer {w} is not observed by a post-write read in any terminal guard's cone", [w])
    preds = {nid: set(n.inputs) | set(n.after) for nid, n in nodes.items()}
    for w, r in state:
        preds[r].add(w)
    order, done = [], set()
    while len(order) < len(nodes):
        ready = [nid for nid in nodes if nid not in done and preds[nid] <= done]
        if not ready:
            raise GraphError("W1", "graph is cyclic")
        for nid in sorted(ready):
            order.append(nid)
            done.add(nid)
    return order, state, owner
