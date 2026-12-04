"""The BAC runtime: dependency-aware recovery on a real workspace (Sections 4-5).

Control flow mirrors bac.reference.recovery_ref.Runtime step for step, so the
two engines can be compared on the same scenarios; the differences are what
the reference model abstracts away: real files and snapshots, multi-file
scopes and views, a budget ledger with admission and a deadline, fault
injection at the tool boundary, and git-based scoring.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .errors import BudgetStop, Halt, NodeFailed, Rejected, ToolFailed, Unrepairable
from .faults import NODE_FAULT, FaultPlan
from .graph import RNode, ancestors, compile_graph
from .ledger import Cost, FakeClock, Ledger
from .scopelog import ScopeLog, finalize
from .scoring import scored_patch
from .workspace import View, Workspace, h_bytes, h_obj, ignored

RETRYABLE = ("timeout", "transient", "malformed")
DEFAULT_COST = {"llm": Cost(tokens=2000, latency=30.0), "read": Cost(calls=1, latency=30.0),
                "pure": Cost(), "guard": Cost(), "mutate": Cost(latency=10.0)}


@dataclass
class Costed:
    """A binding may return Costed(value, tokens, latency) to report actual cost."""
    value: object
    tokens: float = 0
    latency: float = 0.0


def default_read(view_dir, paths):
    texts = {}
    for p in paths:
        q = view_dir / p
        texts[p] = q.read_text(encoding="utf-8", errors="replace") if q.is_file() else None
    return texts[paths[0]] if len(paths) == 1 else texts


class Runtime:
    def __init__(self, nodes: dict[str, RNode], ws: Workspace, faults: FaultPlan | None = None,
                 ledger: Ledger | None = None, retry_cap: int | None = 3, costs: dict | None = None,
                 b3m: bool = False):
        self.nodes, self.ws = nodes, ws
        self.faults = faults or FaultPlan()
        self.ledger = ledger or Ledger(clock=FakeClock())
        self.retry_cap, self.costs, self.b3m = retry_cap, dict(costs or {}), b3m
        self.order, self.state, self.owner = compile_graph(nodes)
        self.start_tree = ws.tree_snapshot()
        self.start_hash = h_obj(sorted((p, h_bytes(b)) for p, b in self.start_tree.items()))
        self.logs = {n.id: ScopeLog(ws, n.id, n.scope, n.tool, n.reconstruct)
                     for n in nodes.values() if n.kind == "mutate"}
        self.rec, self.execs = {}, {nid: 0 for nid in nodes}
        self.fails, self.fail_key = {}, {}
        self.retries = self.repairs = self.round = self.restores = 0
        self.last_action, self.triggers = None, []
        self.counter = {"calls": 0, "dups": 0}
        self.union_triggers = self.skip_escalated = self.dead_end_stop = True
        self.locus_rule = "mapped"
        self.a3_violations = 0
        self.failures = []          # (node, kind, detail) for diagnosis; not used by the controller

    # ---- structure
    def preds(self, nid):
        n = self.nodes[nid]
        return n.inputs + n.after + [w for w, r in self.state if r == nid and w not in n.after]

    def succ(self, nid):
        return {m.id for m in self.nodes.values() if nid in m.inputs}

    def post_readers(self, writer):
        return {r for w, r in self.state if w == writer}

    def terminals(self):
        return [nid for nid, n in self.nodes.items() if n.kind == "guard" and not self.succ(nid)]

    def required(self):
        req = set()
        for t in self.terminals():
            req |= {t} | ancestors(self.nodes, t)
        return req

    def valid(self, nid):
        r = self.rec.get(nid)
        return bool(r) and r["status"] == "ok"

    # ---- versions and keys
    def version_bytes(self, n, p):
        v = n.versions[p]
        if v == "unowned":
            return self.start_tree.get(p)
        log = self.logs[self.owner[p]]
        if v == "pre":
            return log.base_snap[p]
        e = log.top()
        assert e is None or e["status"] == "applied", "post version exposed while write pending"
        return e["post_snap"][p] if e else log.base_snap[p]

    def key(self, n):
        k = [self.rec[p]["out_hash"] for p in n.inputs]
        if n.kind == "read":
            k += [(p, h_bytes(self.version_bytes(n, p))) for p in n.scope] + [self.start_hash]
        return h_obj(k)

    def view_files(self, n):
        files = {p: b for p, b in self.start_tree.items() if p not in self.owner}
        for p in n.scope:
            files[p] = self.version_bytes(n, p)
        return files

    def key_matches(self, nid):
        n = self.nodes[nid]
        if n.kind == "mutate":
            log = self.logs[nid]
            top = log.top()
            arg = self.rec[n.inputs[0]]["out"]["value"]
            return (bool(top) and top["status"] == "applied" and top["key"] == log.key(nid, arg)
                    and self.ws.scope_hash(n.scope) == top["post"])
        return self.rec[nid]["key"] == self.key(n)

    # ---- failures and retries
    def mark_failed(self, nid, rec, key=None):
        self.rec[nid] = rec
        k = key if key is not None else rec.get("key")
        if self.fail_key.get(nid) != k:
            self.fail_key[nid], self.fails[nid] = k, 0
        self.fails[nid] = self.fails.get(nid, 0) + 1

    def retryable(self, nid):
        r = self.rec.get(nid)
        if r is None or r["status"] != "failed" or r["out"] not in RETRYABLE:
            return False
        return self.retry_cap is None or self.fails.get(nid, 0) <= self.retry_cap

    def escalated(self, nid, key):
        return (self.retry_cap is not None and self.fail_key.get(nid) == key
                and self.fails.get(nid, 0) > self.retry_cap)

    def cost(self, n, ins=None):
        """c_max for one execution. A binding may expose cmax(*inputs, delta=...) to bound
        each call from its actual prompt; otherwise the static per-node bound applies."""
        if ins is not None and hasattr(n.fn, "cmax"):
            kw = {"remaining": self.ledger.remaining_tokens()} if getattr(n.fn, "fits_budget", False) else {}
            return n.fn.cmax(*ins, delta=n.deltas, **kw) if n.llm else n.fn.cmax(*ins, **kw)
        kind = "llm" if n.llm else n.kind
        return self.costs.get(n.id.rstrip("'"), DEFAULT_COST[kind])

    # ---- execution of one Pure, Guard or Read node
    def execute(self, n, k):
        ins = [self.rec[p]["out"] for p in n.inputs]
        cmax = self.cost(n, ins)
        self.ledger.admit(cmax)
        self.execs[n.id] += 1
        tool_type = "llm" if n.llm else n.kind
        fault = self.faults.draw(n.id, tool_type)
        if fault:
            # An injected fault on an LLM node charges the prompt's input tokens (the request was sent,
            # no reply came back), the same amount every system pays; a tool fault charges its call.
            spent = cmax.input_tokens if cmax.input_tokens is not None else cmax.tokens
            self.ledger.charge(Cost(spent, cmax.calls, 0))
            self.ledger.clock.advance(cmax.latency)
            self.failures.append(dict(node=n.id, kind=NODE_FAULT.get(fault, fault), detail="injected"))
            return None, NODE_FAULT.get(fault, fault), None
        observed = None
        try:
            if n.kind == "read":
                files = self.view_files(n)
                observed = h_obj([(p, h_bytes(files.get(p))) for p in n.scope])
                with View(files) as d:
                    out = (n.fn or default_read)(d, list(n.scope))
            elif n.llm and n.deltas:
                out = n.fn(*ins, delta=n.deltas)
            else:
                out = n.fn(*ins)
        except NodeFailed as e:
            self.failures.append(dict(node=n.id, kind=e.kind, detail=str(getattr(e, "detail", "") or "")[:500]))
            self.ledger.charge(Cost(min(e.tokens, cmax.tokens), cmax.calls, 0))
            self.ledger.clock.advance(min(e.latency, cmax.latency) if e.latency else cmax.latency)
            return None, e.kind, None
        tokens, latency = cmax.tokens, cmax.latency
        if isinstance(out, Costed):
            out, tokens, latency = out.value, out.tokens, out.latency
        if latency > cmax.latency or tokens > cmax.tokens:      # A3 is enforced, not assumed
            self.a3_violations += 1
            self.ledger.charge(Cost(cmax.tokens, cmax.calls, 0))
            self.ledger.clock.advance(cmax.latency)
            return None, "timeout", None
        self.ledger.charge(Cost(tokens, cmax.calls, 0))
        self.ledger.clock.advance(latency)
        return out, None, observed

    # ---- one round
    def run(self, seed, forced=None):
        self.avail = set()
        for log in self.logs.values():
            log.reconcile()
        cand = set(seed) | {nid for nid in self.required() if not self.valid(nid)}
        cand |= {log.owner for log in self.logs.values() if log.top() and log.top()["status"] == "pending"}
        forced = set(forced or ())
        for nid in self.order:
            deps_ok = all(p in self.avail for p in self.preds(nid))
            if nid not in cand and nid not in forced:
                if not (deps_ok and self.valid(nid)):
                    continue
                if self.key_matches(nid):
                    self.avail.add(nid)
                    continue
                cand.add(nid)
            if not deps_ok:
                continue
            n = self.nodes[nid]
            old = self.rec.get(nid)
            if n.kind == "mutate":
                log = self.logs[nid]
                before = log.top()["post"] if (log.top() and log.top()["status"] == "applied") else None
                g = self.rec[n.inputs[0]]["out"]
                arg = g["value"]
                top = log.top()
                settled = bool(top) and top["status"] == "applied" and top["key"] == log.key(nid, arg)
                if (self.skip_escalated and old and old["status"] == "failed"
                        and self.escalated(nid, h_obj([nid, arg])) and not settled):
                    continue
                approval = {"approved": g.get("ok"), "payload_hash": h_obj(arg), "scope": n.scope}
                self.ledger.admit(Cost(latency=self.cost(n).latency))
                try:
                    kind, out = log.run(nid, arg, approval, fault=self.faults.draw(nid, "write"),
                                        ledger=self.ledger, counter=self.counter)
                except Rejected as e:
                    self.rec[nid] = dict(status="rejected", key=None, out=str(e), out_hash=None)
                    continue
                except ToolFailed as e:
                    self.mark_failed(nid, dict(status="failed", key=None, out=str(e), out_hash=None),
                                     key=h_obj([nid, arg]))
                    continue
                if kind == "applied":
                    self.execs[nid] += 1
                after = log.top()["post"]
                if after != before:
                    cand |= self.post_readers(nid)
                new = dict(status="ok", key=None, out=out, out_hash=h_obj(out))
            else:
                k = self.key(n)
                if nid not in forced and old and old["status"] == "ok" and old["key"] == k:
                    self.avail.add(nid)
                    continue
                if self.skip_escalated and old and old["status"] == "failed" and self.escalated(nid, k):
                    continue
                out, fault, observed = self.execute(n, k)
                if fault:
                    self.mark_failed(nid, dict(status="failed", key=k, out=fault, out_hash=None))
                    continue
                new = dict(status="ok", key=k, out=out, out_hash=h_obj(out), observed=observed)
            self.rec[nid] = new
            self.avail.add(nid)
            if not old or old.get("out_hash") != new["out_hash"]:
                cand |= self.succ(nid)
        self.oracle()

    def oracle(self):
        """Proposition 3(a) and pinned views, checked after every round."""
        for nid in self.order:
            n = self.nodes[nid]
            if n.kind == "mutate" or not self.valid(nid) or nid not in self.avail:
                continue
            assert self.rec[nid]["key"] == self.key(n), f"stale reuse at {nid}"
            if n.kind == "read":
                want = h_obj([(p, h_bytes(self.version_bytes(n, p))) for p in n.scope])
                assert self.rec[nid]["observed"] == want, f"{nid} observed bytes outside its bound version"

    # ---- evaluation
    def verdict(self):
        current = lambda t: t in self.avail and self.valid(t)
        terms = self.terminals()
        gates_ok = all(not (self.nodes[g].kind == "guard" and g not in terms and current(g)
                            and not self.rec[g]["out"]["ok"]) for g in self.order)
        if gates_ok and all(current(t) and self.rec[t]["out"]["ok"] for t in terms):
            self.triggers = []
            return ("pass", None)
        first_retry, causes = None, []
        for nid in self.order:
            n, r = self.nodes[nid], self.rec.get(nid)
            if n.kind == "guard" and current(nid) and not r["out"]["ok"]:
                causes.append(("fail", nid))
                continue
            if r and r["status"] == "rejected":
                continue
            if r and r["status"] == "failed":
                if self.retryable(nid):
                    first_retry = first_retry or nid
                else:
                    causes.append(("incomplete", nid))
        if causes:
            self.triggers = [c[1] for c in causes]
            return causes[0]
        self.triggers = []
        if first_retry is not None:
            return ("incomplete", first_retry)
        return ("incomplete", next(t for t in terms if not current(t)))

    def start(self):
        self.run(seed=set(self.nodes))
        return self.verdict()

    # ---- repair locus (Section 5.1, step 3)
    def bfs_llm(self, start, eligible):
        frontier, seen = [start], {start}
        while frontier:
            nxt = []
            for x in frontier:
                for p in self.preds(x):
                    if p not in seen:
                        seen.add(p)
                        nxt.append(p)
            hits = sorted(p for p in nxt if eligible(p))
            if hits:
                return hits
            frontier = nxt
        return []

    def repair_locus(self, trigger):
        if self.nodes[trigger].llm:
            return [trigger]
        writers = sorted(set(self.owner.values()))
        up = set()
        for w in writers:
            up |= ancestors(self.nodes, w)
        eligible = lambda a: self.nodes[a].llm and (not writers or a in up)
        r = self.rec.get(trigger)
        files = []
        if r and r["status"] == "ok" and isinstance(r["out"], dict):
            files = list(r["out"].get("files", []))
        elif self.nodes[trigger].kind == "read":
            files = list(self.nodes[trigger].scope)
        mapped = sorted({self.owner[f] for f in files if f in self.owner})
        if mapped:
            locus = set()
            for w in mapped:
                locus |= set(self.bfs_llm(w, eligible))
            if locus:
                return sorted(locus)
        locus = self.bfs_llm(trigger, eligible)
        if not locus:
            locus = self.bfs_llm(trigger, lambda a: self.nodes[a].llm)
        return locus

    def delta_of(self, t):
        r = self.rec.get(t)
        delta = (r["out"].get("delta") if r and r["status"] == "ok" and isinstance(r["out"], dict)
                 else (r["out"] if r else "missing"))
        if r and r["status"] == "failed" and self.fails.get(t, 0) > 1:
            delta = f"{r['out']} on {t}, {self.fails[t]} attempts"
        return delta

    def recover(self, trigger):
        self.round += 1
        if trigger is not None and self.retryable(trigger):
            triggers = []
        elif self.union_triggers and trigger in self.triggers:
            triggers = list(self.triggers)
        else:
            triggers = [trigger] if trigger is not None else []
        loci = {}
        for t in triggers:
            U = self.repair_locus(t)
            if not U and self.dead_end_stop:
                raise Unrepairable(f"no repair locus for {t}")
            for u in U:
                loci.setdefault(u, self.delta_of(t))
        llms = sorted(loci)
        self.last_action = "repair" if llms else "retry"
        if llms:
            self.repairs += 1
        else:
            self.retries += 1
        seed = set()
        for u in llms:
            old_u, nid = self.nodes[u], u + "'"
            new = RNode(nid, "pure", list(old_u.inputs), llm=True, fn=old_u.base_fn,
                        base_fn=old_u.base_fn, deltas=old_u.deltas + [loci[u]])
            self.nodes = {k: v for k, v in self.nodes.items() if k != u}
            self.nodes[nid] = new
            for m in self.nodes.values():
                m.inputs = [nid if p == u else p for p in m.inputs]
                m.after = [nid if p == u else p for p in m.after]
            self.order = [nid if x == u else x for x in self.order]
            self.state = [(nid if w == u else w, nid if q == u else q) for w, q in self.state]
            self.execs[nid] = 0
            if u in self.costs:
                self.costs[nid] = self.costs[u]
            if u in self.rec:
                self.rec[nid] = dict(self.rec.pop(u), key=None)
            seed.add(nid)
        forced = set()
        if self.b3m and seed:
            first = min(self.order.index(x) for x in seed)
            forced = set(self.order[first:]) - seed
            self.restores += 1
        self.run(seed, forced)
        return self.verdict()


def fork(rt: Runtime, new_root) -> Runtime:
    """An independent copy of a runtime and its workspace, for forked failure states."""
    import shutil
    from pathlib import Path
    shutil.copytree(rt.ws.root, new_root, dirs_exist_ok=True)
    new_ws = Workspace(Path(new_root))
    new_ws.blobs = dict(rt.ws.blobs)
    memo = {id(rt.ws): new_ws}
    return copy.deepcopy(rt, memo)


def run_task(rt: Runtime, r_max: int = 3, oracle=None, between_rounds=None, before_finalize=None,
             max_rounds: int = 1000, score: bool = True, start=None, repairs_done: int = 0) -> dict:
    """Outer controller (Algorithm 2). Every stop is finalized exactly once; success needs
    status PASS after finalization and the oracle passing on base + scored patch.
    start: resume from a verdict already computed (a forked failure state)."""
    try:
        v = rt.start() if start is None else start
        r = repairs_done
        while v[0] != "pass" and rt.round < max_rounds and (r < r_max or rt.retryable(v[1])):
            if between_rounds:
                between_rounds(rt)
            v = rt.recover(v[1])
            if rt.last_action == "repair":
                r += 1
        reason = "PASS" if v[0] == "pass" else "REPAIR_LIMIT"
    except Halt:
        reason = "REQUIRES_REVIEW"
    except BudgetStop:
        reason = "BUDGET_STOP"
    except Unrepairable:
        reason = "UNREPAIRABLE"
    if before_finalize:
        before_finalize(rt)
    scopes, status = finalize(rt.logs, reason)
    declared = {p for n in rt.nodes.values() if n.kind == "read" for p in n.scope}
    for p in sorted((set(rt.start_tree) | declared) - set(rt.owner)):
        if not ignored(p) and rt.ws.read(p) != rt.start_tree.get(p):
            scopes[p] = "requires_review"
            if status != "UNRESOLVED":
                status = "REQUIRES_REVIEW"
    patch, tree = scored_patch(rt) if (score or oracle is not None) else (b"", {})
    if oracle is None:
        oracle_ok = None
    elif tree is None:
        status, oracle_ok = "PATCH_MISMATCH", False
    else:
        with View(tree) as d:
            oracle_ok = bool(oracle(d))
    success = status == "PASS" and oracle_ok is not False
    category = ("success" if success else
                "graph_pass_oracle_fail" if status == "PASS" and oracle_ok is False else status)
    return dict(reason=reason, status=status, scopes=scopes, oracle=oracle_ok, success=success,
                category=category, rounds=rt.round, repairs=rt.repairs, retries=rt.retries,
                calls=rt.counter["calls"], dups=rt.counter.get("dups", 0), used_tokens=rt.ledger.used_tokens,
                used_calls=rt.ledger.used_calls, patch=patch, restores=rt.restores,
                failures=rt.failures[-8:])
