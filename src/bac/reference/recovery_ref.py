"""Reference model of BAC's graph compilation and recovery (rev. 2, 1 Dec 2026).

Checks the two problems raised in the second internal review:
  1. Old W6 (state edge from every intersecting write to every read) makes a
     read -> patch -> write -> verify workflow cyclic.  Versioned reads fix it.
  2. Old Algorithm 1 executed every dirty node, re-running reads whose full key
     was unchanged.  Revised rule: dirty means "recheck"; execute only on a key
     mismatch at the point of use.  Writes go through scope reconciliation.
An oracle recomputes every key after each run to confirm no stale reuse.
"""
import json, copy
from .mutate_ref import Env, ScopeLog, Halt, H, OVERWRITE, ToolFailed, Rejected, finalize


class Unrepairable(Exception):
    """A non-retryable cause whose repair locus is empty: nothing upstream can change it."""


PREDICTABLE_TOOLS = ("overwrite", "append", "git_tree")   # A1: post-state predictable from (pre, payload)


class CompileError(Exception):
    pass


class Node:
    def __init__(self, id, kind, inputs=(), scope=None, fn=None, llm=False, after=()):
        self.id, self.kind, self.inputs = id, kind, list(inputs)
        self.after = list(after)                 # ordering-only (state) dependencies, not part of the data key
        self.scope, self.fn, self.llm = scope, fn, llm
        self.version = None                      # reads: 'pre' | 'post'
        self.base_fn, self.deltas = fn, []       # repairs: u' = base_fn with all frozen deltas so far
        self.cache = None                        # reads: generated path the tool writes (e.g. __pycache__)
        self.tool = "overwrite"                  # writers: tool class; must be in PREDICTABLE_TOOLS (A1)


def ancestors(nodes, nid):
    seen, stack = set(), list(nodes[nid].inputs) + list(nodes[nid].after)
    while stack:
        p = stack.pop()
        if p not in seen:
            seen.add(p); stack += nodes[p].inputs + nodes[p].after
    return seen


def compile_graph(nodes, rule="versioned"):
    """Returns (topological order, extra state edges). W5 + read binding + acyclicity."""
    writers = {}
    for n in nodes.values():
        if n.kind == "mutate":
            if n.tool not in PREDICTABLE_TOOLS:
                raise CompileError(f"A1: writer {n.id} uses tool {n.tool!r}, whose post-state is not predictable")
            if n.scope in writers:
                raise CompileError(f"W5: two writers for {n.scope}")
            writers[n.scope] = n.id
    state = []                                   # (writer, read)
    for n in nodes.values():
        if n.kind != "read" or n.scope not in writers:
            if n.kind == "read":
                n.version = "pre"
            continue
        w = writers[n.scope]
        if rule == "old_w6":
            state.append((w, n.id)); n.version = "post"
            continue
        if n.id in ancestors(nodes, w):
            n.version = "pre"                    # consumes the pre-write snapshot
        elif w in ancestors(nodes, n.id):
            n.version = "post"; state.append((w, n.id))
        else:
            raise CompileError(f"read {n.id} is unordered with writer {w}")
    succs = {nid: [m.id for m in nodes.values() if nid in m.inputs or nid in m.after] for nid in nodes}
    for w, r in state:
        if r not in succs[w]:
            succs[w].append(r)
    terminals = [t for t in nodes.values() if t.kind == "guard" and not succs[t.id]]
    for t in terminals:                          # W4: terminal guards observe final versions
        cone = ancestors(nodes, t.id)
        for rid in cone:
            r = nodes[rid]
            if not (r.kind == "read" and r.scope in writers and r.version == "pre"):
                continue
            if rid in t.inputs:
                raise CompileError(f"W4: terminal guard {t.id} reads the pre-write version of {r.scope}")
            wanc = set(writers.values())         # refined W4: any writer's input cone
            for ww in writers.values():
                wanc |= ancestors(nodes, ww)
            stack, seen = [rid], set()           # paths r -> t that avoid every writer
            while stack:
                x = stack.pop()
                for y in succs[x]:
                    if nodes[y].kind == "mutate" or y in seen or (y not in cone and y != t.id):
                        continue
                    seen.add(y)
                    if y != t.id and y not in wanc:
                        raise CompileError(f"W4: terminal guard {t.id} observes the pre-write version "
                                           f"of {r.scope} through {y}, outside every writer's input cone")
                    stack.append(y)
    for sc, w in writers.items():                # W4: every writer is observed post-write by a terminal cone
        readers = [r for ww, r in state if ww == w]
        if not any(r in ancestors(nodes, t.id) for r in readers for t in terminals):
            raise CompileError(f"W4: writer {w} is not observed by a post-write read in any terminal guard's cone")
    preds = {nid: set(n.inputs) | set(n.after) for nid, n in nodes.items()}
    for w, r in state:
        preds[r].add(w)
    order, done = [], set()
    while len(order) < len(nodes):
        ready = [nid for nid in nodes if nid not in done and preds[nid] <= done]
        if not ready:
            raise CompileError("W1: graph is cyclic")
        for nid in sorted(ready):
            order.append(nid); done.add(nid)
    return order, state


class Runtime:
    """Records: dict(status 'ok'|'failed', key, out, out_hash, observed).
    'ok' includes a deterministic guard's false verdict; 'failed' is a timeout,
    tool error or missing output.  Only 'ok' records take part in key reuse.
    mode: 'recheck' (revised), 'execute_dirty' (first revision),
          'seed_only' (second revision: candidates seeded only from the repair node),
          'no_avail' (third revision: an ok record counts as current),
          'avail_only' (availability enforced, but pending intents reconciled
          only through the writer, which needs available inputs),
          'fourth' (fourth revision: keys checked for candidates only, so a key
          that changed while the node was blocked is never rechecked).
    Revised rule (fifth revision): a cached ok result becomes available only when
    its dependencies are available AND its full key matches now; every node with
    available dependencies gets a key check (not an execution).
    Revised rule (fourth revision): a stored ok record survives a failed round,
    but it is *available* in a round only if every dependency is available in
    that round.  Terminal evaluation consumes available verdicts only.  Pending
    write intents are reconciled at the start of every round from the intent
    and the observed scope state alone.
    reads: 'pinned' (tools see the bound version) | 'live' (tools see the checkout)."""

    def __init__(self, nodes, env, rule="versioned", mode="recheck", reads="pinned",
                 faults=None, reconstruct=True, approvals=True, force_replay=False,
                 retry_cap=3, fault_fn=None, overlay=True, compare="tracked"):
        self.nodes, self.env, self.mode, self.reads = nodes, env, mode, reads
        # ninth revision: Mutate timeouts are retryable; retries capped per node and
        # not counted against R_max; the evaluator prefers non-retryable triggers;
        # reads run on a discarded copy-on-write overlay; the finalizer compares
        # tracked files plus declared paths, minus ignored generated paths.
        self.retry_cap, self.fault_fn = retry_cap, fault_fn
        self.retry_mutate, self.earliest_nonretryable = True, True
        self.overlay, self.compare = overlay, compare
        self.fails, self.fail_key = {}, {}
        self.locus_rule = "mapped"           # tenth revision; "nearest" = ninth-revision REPAIRLOCUS
        # eleventh revision: union repair over every non-retryable cause, escalated
        # nodes not re-run under the same key, named stop when no locus exists
        self.union_triggers = self.skip_escalated = self.dead_end_stop = True
        if mode != "recheck":                     # emulations of earlier revisions keep their rules
            self.skip_escalated = False
        self.triggers = []
        self.b3m, self.restores = False, 0
        self.retries = self.repairs = 0
        self.last_action = None
        self.start_files = copy.deepcopy(env.files)
        self.approvals, self.force_replay = approvals, force_replay
        self.order, self.state = compile_graph(nodes, rule)
        rc = (lambda snap: {"status": "reconstructed"}) if reconstruct else None
        self.logs = {n.scope: ScopeLog(env, n.id, tool=OVERWRITE, scope=n.scope, reconstruct=rc)
                     for n in nodes.values() if n.kind == "mutate"}
        self.faults = {k: list(v) for k, v in (faults or {}).items()}
        self.rec = {}
        self.execs = {nid: 0 for nid in nodes}
        self.round = 0
        owned = set(self.logs)
        self.unowned = {n.scope: (env.h(n.scope), env.snapshot(n.scope))
                        for n in nodes.values() if n.kind == "read" and n.scope not in owned}

    # ---- structure
    def preds(self, nid):
        n = self.nodes[nid]
        return n.inputs + n.after + [w for w, r in self.state if r == nid and w not in n.after]

    def succ(self, nid):
        return {m.id for m in self.nodes.values() if nid in m.inputs}

    def post_readers(self, scope):
        return {r for w, r in self.state if self.nodes[w].scope == scope}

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

    # ---- keys
    def version_hash(self, n):
        log = self.logs.get(n.scope)
        if log is None:
            return self.unowned[n.scope][0]       # unowned file: task-start snapshot
        if n.version == "pre":
            return log.base                       # constant base (Lemma A.2)
        e = log.top()
        assert e is None or e["status"] == "applied", "post version exposed while write pending"
        return e["post"] if e else log.base

    def key(self, n):
        k = [self.rec[p]["out_hash"] for p in n.inputs]
        if n.kind == "read":
            k.append(self.version_hash(n))
        return H(k)

    # ---- execution
    def view(self, n):
        """Pinned read-only view of the bound version (here: one scope)."""
        log = self.logs.get(n.scope)
        if log is None and n.scope in self.unowned:
            return self.unowned[n.scope][1]
        if self.reads == "pinned" and log and n.version == "pre":
            return log.base_snap
        if self.reads == "pinned" and log and log.top() and log.top().get("post_snap") is not None:
            return log.top()["post_snap"]         # content-addressed snapshot of the applied post-state
        return self.env.snapshot(n.scope)

    def execute(self, n):
        self.execs[n.id] += 1
        ins = [self.rec[p]["out"] for p in n.inputs]
        if n.kind == "read":
            snap = self.view(n)
            if n.cache:                               # the tool writes a generated file
                target = {} if self.overlay else self.env.files   # overlay is discarded
                target[n.cache] = [["generated", "cache"]]
            return snap, H(snap)
        return n.fn(*ins), None

    def key_matches(self, nid):
        n = self.nodes[nid]
        if n.kind == "mutate":
            top = self.logs[n.scope].top()
            arg = self.rec[n.inputs[0]]["out"]["value"]
            return (bool(top) and top["status"] == "applied" and top["key"] == (nid, json.dumps(arg))
                    and self.env.h(n.scope) == top["post"])
        return self.rec[nid]["key"] == self.key(n)

    def node_fault(self, nid):
        f = self.faults.get(nid)
        if f:
            return f.pop(0)
        return self.fault_fn(nid, self) if self.fault_fn else None

    def mark_failed(self, nid, rec, key=None):
        """Per-node retry counter, reset whenever the node's key changes (tenth revision)."""
        self.rec[nid] = rec
        k = key if key is not None else rec.get("key")
        if self.fail_key.get(nid) != k:
            self.fail_key[nid], self.fails[nid] = k, 0
        self.fails[nid] = self.fails.get(nid, 0) + 1

    RETRYABLE = ("timeout", "transient", "malformed")

    def retryable(self, nid):
        """Timeouts and transient errors are retryable on Pure, Read and (ninth
        revision) Mutate nodes, up to retry_cap failures; then they escalate."""
        r = self.rec.get(nid)
        if r is None or r["status"] != "failed" or r["out"] not in self.RETRYABLE:
            return False
        kinds = ("pure", "read", "guard", "mutate") if self.retry_mutate else ("pure", "read", "guard")
        if self.nodes[nid].kind not in kinds:
            return False
        return self.retry_cap is None or self.fails.get(nid, 0) <= self.retry_cap

    def escalated(self, nid, key):
        return (self.retry_cap is not None and self.fail_key.get(nid) == key
                and self.fails.get(nid, 0) > self.retry_cap)

    def run(self, seed, forced=None):
        """One round over the current instance."""
        self.avail = set()
        if self.mode not in ("no_avail", "seed_only", "avail_only"):
            for log in self.logs.values():          # reconcile intents first; needs no graph inputs
                log.reconcile()
        if self.mode == "seed_only":
            cand = set(seed)
        else:
            cand = set(seed) | {nid for nid in self.required() if not self.valid(nid)}
            cand |= {log.owner for log in self.logs.values()
                     if log.top() and log.top()["status"] == "pending"}
        forced = set(forced or ())
        for nid in self.order:
            deps_ok = all((p in self.avail) if self.mode not in ("no_avail", "seed_only", "execute_dirty")
                          else self.valid(p) for p in self.preds(nid))
            if nid not in cand and nid not in forced:
                if not (deps_ok and self.valid(nid)):
                    continue
                if self.mode != "recheck" or self.key_matches(nid):
                    self.avail.add(nid)               # dependencies available and key matches now
                    continue
                cand.add(nid)                         # key changed while blocked: owed a recheck
            if not deps_ok:
                continue                              # blocked: record kept, not available
            n = self.nodes[nid]
            old = self.rec.get(nid)
            if n.kind == "mutate":
                log = self.logs[n.scope]
                before = log.top()["post"] if (log.top() and log.top()["status"] == "applied") else None
                g = self.rec[n.inputs[0]]["out"]
                arg = g["value"]
                top = log.top()
                settled = bool(top) and top["status"] == "applied" and top["key"] == (nid, json.dumps(arg))
                if (self.skip_escalated and old and old["status"] == "failed"
                        and self.escalated(nid, H([nid, arg])) and not settled):
                    continue                          # past its cap under this key: stays failed
                                                      # (an applied entry still completes: no dispatch)
                approval = {"approved": g.get("ok"), "payload_hash": H(arg), "scope": n.scope}
                try:
                    kind, out = log.run(nid, arg, self.node_fault(nid), approval=approval,
                                        check_approval=self.approvals)
                except Rejected as e:
                    self.rec[nid] = dict(status="rejected", key=None, out=str(e), out_hash=None)
                    if getattr(self, "reject_stops", False):
                        raise                         # sixth-revision RunTask: rejection ends the run
                    continue                          # no state change; consumers unavailable
                except ToolFailed as e:
                    self.mark_failed(nid, dict(status="failed", key=None, out=str(e), out_hash=None),
                                     key=H([nid, arg]))
                    continue
                if kind == "applied":
                    self.execs[nid] += 1
                after = log.top()["post"]
                if after != before or (self.mode == "execute_dirty" and kind == "applied"):
                    cand |= self.post_readers(n.scope)
                new = dict(status="ok", key=None, out=out, out_hash=H(out))
            else:
                k = self.key(n)
                if (self.mode != "execute_dirty" and nid not in forced
                        and old and old["status"] == "ok" and old["key"] == k):
                    self.avail.add(nid)               # reuse: available without executing
                    continue
                if self.skip_escalated and old and old["status"] == "failed" and self.escalated(nid, k):
                    continue                          # past its cap under this key: stays failed
                fault = self.node_fault(nid)
                if fault:
                    self.execs[nid] += 1
                    self.mark_failed(nid, dict(status="failed", key=k, out=fault, out_hash=None))
                    continue                          # consumers become unavailable
                out, observed = self.execute(n)
                new = dict(status="ok", key=k, out=out, out_hash=H(out), observed=observed)
            self.rec[nid] = new
            self.avail.add(nid)
            if not old or old.get("out_hash") != new["out_hash"]:
                cand |= self.succ(nid)                # early cutoff on dataflow
            elif self.force_replay:                   # ablation: replay downstream despite identical bytes
                down = self.succ(nid) | (self.post_readers(n.scope) if n.kind == "mutate" else set())
                cand |= down; forced |= down
        self.oracle()

    def oracle(self):
        for nid in self.order:
            n = self.nodes[nid]
            if n.kind == "mutate" or not self.valid(nid):
                continue
            if all(self.valid(p) for p in self.preds(nid)) and nid in getattr(self, "avail", ()):
                assert self.rec[nid]["key"] == self.key(n), f"stale reuse at {nid}"
            if n.kind == "read" and nid in getattr(self, "avail", ()):   # bytes an available read observed
                assert self.rec[nid]["observed"] == self.version_hash(n), \
                    f"{nid} observed bytes outside its bound version"

    def verdict(self):
        """EVALUATE_TERMINAL_GUARDS: only available records count.  Pass iff every
        terminal guard has an available true verdict and no available gate guard is
        false.  Otherwise the trigger is the earliest non-retryable one in
        topological order (false verdict, rejected record, non-retryable or
        over-cap failure); only if there is none, the earliest retryable failure."""
        current = (lambda t: self.valid(t)) if self.mode in ("no_avail", "seed_only", "execute_dirty") \
            else (lambda t: t in self.avail and self.valid(t))
        terms = self.terminals()
        gates_ok = all(not (self.nodes[g].kind == "guard" and g not in terms and current(g)
                            and not self.rec[g]["out"]["ok"]) for g in self.order)
        if gates_ok and all(current(t) and self.rec[t]["out"]["ok"] for t in terms):
            return ("pass", None)
        first_retry, causes = None, []
        for nid in self.order:
            n, r = self.nodes[nid], self.rec.get(nid)
            if n.kind == "guard" and current(nid) and not r["out"]["ok"]:
                causes.append(("fail", nid))
                continue
            if r and r["status"] == "rejected":
                continue                              # its gate guard's false verdict is the trigger
            if r and r["status"] == "failed":
                if self.retryable(nid):
                    if first_retry is None:
                        first_retry = nid
                        if not self.earliest_nonretryable and not causes:
                            self.triggers = [nid]
                            return ("incomplete", nid)   # eighth revision: earliest of any class
                else:
                    causes.append(("incomplete", nid))
        if causes:
            self.triggers = [c[1] for c in causes]    # every non-retryable cause this round
            return causes[0]
        self.triggers = []
        if first_retry is not None:
            return ("incomplete", first_retry)
        return ("incomplete", next(t for t in terms if not current(t)))

    def first_failed(self):
        for nid in self.order:
            r = self.rec.get(nid)
            if r and r["status"] == "failed":
                return nid
        return None

    def start(self):
        self.run(seed=set(self.nodes))
        return self.verdict()

    def bfs_llm(self, start, eligible):
        """LLM nodes at minimal distance upstream of start, over data and state edges."""
        frontier, seen = [start], {start}
        while frontier:
            nxt = []
            for x in frontier:
                for p in self.preds(x):
                    if p not in seen:
                        seen.add(p); nxt.append(p)
            hits = sorted(p for p in nxt if eligible(p))
            if hits:
                return hits
            frontier = nxt
        return []

    def repair_locus(self, trigger, r):
        """Tenth revision, a deterministic function fixed before the runs:
        (1) tau itself if it is an LLM node; (2) only LLM nodes upstream of some
        Mutate node qualify (all LLM nodes if the graph has none); (3) ancestry
        follows state edges; (4) files named in delta map to their owning writers,
        whose nearest eligible LLM ancestors are repaired; (5) if nothing maps,
        every eligible LLM ancestor at minimal distance from tau."""
        if self.nodes[trigger].llm:
            return [trigger]
        if self.locus_rule == "nearest":          # ninth revision: nearest LLM ancestor, ties by order
            anc = ancestors(self.nodes, trigger)
            return [a for a in reversed(self.order) if a in anc and self.nodes[a].llm][:1]
        writers = {n.scope: nid for nid, n in self.nodes.items() if n.kind == "mutate"}
        up = set()
        for w in writers.values():
            up |= ancestors(self.nodes, w)
        eligible = lambda a: self.nodes[a].llm and (not writers or a in up)
        files = []
        if r and r["status"] == "ok" and isinstance(r["out"], dict):
            files = list(r["out"].get("files", []))
        elif self.nodes[trigger].kind == "read" and self.nodes[trigger].scope:
            files = [self.nodes[trigger].scope]   # a failing read names the file it reads
        mapped = sorted({writers[f] for f in files if f in writers})
        if mapped:
            locus = set()
            for w in mapped:
                locus |= set(self.bfs_llm(w, eligible))
            if locus:
                return sorted(locus)
        locus = self.bfs_llm(trigger, eligible)
        if not locus and self.locus_rule != "strict":   # eleventh revision: no LLM ancestor upstream of
            locus = self.bfs_llm(trigger, lambda a: self.nodes[a].llm)   # a writer -> any LLM ancestor
        return locus

    def delta_of(self, t):
        r = self.rec.get(t)
        delta = (r["out"].get("delta") if r and r["status"] == "ok" and isinstance(r["out"], dict)
                 else (r["out"] if r else "missing"))
        if r and r["status"] == "failed" and self.fails.get(t, 0) > 1:
            delta = f"{r['out']} on {t}, {self.fails[t]} attempts"   # escalation records the repeats
        return delta

    def recover(self, trigger, repair_fn=None):
        """Next instance.  Retryable trigger: G_{r+1} = G_r.  Otherwise repair the union
        of the loci of every non-retryable cause this round (eleventh revision); a
        cause with an empty locus is a dead end and stops the run (UNREPAIRABLE)."""
        self.round += 1
        retryable = trigger is not None and self.retryable(trigger)
        if retryable and getattr(self, "classify_failures", True):
            triggers = []                         # retry in place: G_{r+1} = G_r
        elif self.union_triggers and trigger in self.triggers:
            triggers = list(self.triggers)
        else:
            triggers = [trigger] if trigger is not None else []
        loci = {}                                 # u -> delta of the cause that named it
        for t in triggers:
            U = self.repair_locus(t, self.rec.get(t))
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
        for u in llms:                            # a locus may name several LLM nodes
            old_u = self.nodes[u]; nid = u + "'"
            deltas = old_u.deltas + [loci[u]]     # frozen artifacts accumulate: u'' still sees delta_1
            base = old_u.base_fn
            fn = repair_fn or (lambda *ins, base=base, deltas=deltas: base(*ins, delta=deltas))
            self.nodes = {k: v for k, v in self.nodes.items() if k != u}
            self.nodes[nid] = Node(nid, "pure", old_u.inputs, fn=fn, llm=True)
            self.nodes[nid].base_fn, self.nodes[nid].deltas = base, deltas
            for m in self.nodes.values():
                m.inputs = [nid if p == u else p for p in m.inputs]
                m.after = [nid if p == u else p for p in m.after]
            self.order = [nid if x == u else x for x in self.order]
            self.state = [(nid if w == u else w, nid if q == u else q) for w, q in self.state]
            self.execs[nid] = 0
            if u in self.rec:                         # compare u' with the output of the node it replaces
                self.rec[nid] = dict(self.rec.pop(u), key=None)
            seed.add(nid)
        forced = set()
        if self.b3m and seed:                     # B3m: restore the pre-locus checkpoint, re-execute after it
            first = min(self.order.index(x) for x in seed)
            forced = set(self.order[first:]) - seed
            self.restores += 1
        self.run(seed, forced)
        return self.verdict()


# ---------------------------------------------------------------- workflow
def workflow(patch_fn):
    """read foo.py -> generate patch -> validate -> write foo.py -> read foo.py -> verify; report status."""
    N = {}
    N["r0"] = Node("r0", "read", scope="foo.py")
    N["patch"] = Node("patch", "pure", ["r0"], fn=patch_fn, llm=True)
    N["validate"] = Node("validate", "guard", ["patch"],
                         fn=lambda p: {"ok": bool(p[0]), "value": p})
    N["w"] = Node("w", "mutate", ["validate"], scope="foo.py")
    N["r1"] = Node("r1", "read", scope="foo.py", after=["w"])   # build/verify read: post-write version
    N["verify"] = Node("verify", "guard", ["r1"],
                       fn=lambda s: {"ok": s == [["good", "w"]], "delta": "tests fail"})
    N["report"] = Node("report", "pure", ["w"], fn=lambda o: o)
    return N


def fresh_env():
    env = Env(scopes=("foo.py",))
    env.files["foo.py"] = [["orig", "w"]]
    return env


def test_old_w6_cycle():
    try:
        compile_graph(workflow(lambda src, delta=None: ["bad", "m"]), rule="old_w6")
    except CompileError as e:
        assert "cyclic" in str(e)
        return "old W6: compile error (cycle)"
    raise AssertionError


def test_read_patch_write_verify_recovery():
    rt = Runtime(workflow(lambda src, delta=None: ["good" if delta else "bad", "patched"]),
                 fresh_env())
    assert rt.start() == ("fail", "verify")
    assert rt.recover("verify") == ("pass", None)
    assert rt.env.files["foo.py"] == [["good", "w"]]
    e = rt.execs
    assert e["r0"] == 1                      # pre-write read reused across recovery
    assert e["w"] == 2 and e["r1"] == 2 and e["verify"] == 2
    assert sum(1 for _, was in rt.env.audit if was) == 0
    return {k: e[k] for k in ("r0", "w", "r1", "verify")}


def same_bytes_case(mode):
    """A repair changes only the writer's status message; the file bytes stay the same."""
    rt = Runtime(workflow(lambda src, delta=None: ["good", "status A"]), fresh_env(), mode=mode)
    rt.start()
    rt.recover("verify", repair_fn=lambda src: ["good", "status B"])
    return rt


def test_same_bytes_no_rerun():
    rt = same_bytes_case("recheck")
    assert rt.execs["w"] == 2 and rt.execs["r1"] == 1 and rt.execs["report"] == 2
    return {k: rt.execs[k] for k in ("w", "r1", "report")}


def test_same_bytes_old_rule_reruns():
    rt = same_bytes_case("execute_dirty")
    assert rt.execs["r1"] == 2
    return {"r1 executions": rt.execs["r1"]}


def lost_ack_case(mode, reconstruct):
    """Write lands, acknowledgment is lost, repair returns identical bytes."""
    rt = Runtime(workflow(lambda src, delta=None: ["good", "patched"]), fresh_env(), mode=mode,
                 faults={"w": ["timeout_after"]}, reconstruct=reconstruct,
                 retry_cap=0)                # retries exhausted: escalates to the patch LLM
    v = rt.start()
    assert v == ("incomplete", "w") and rt.logs["foo.py"].top()["status"] == "pending"
    try:
        v = rt.recover("w")                  # repair emits the same patch bytes
    except Halt as h:
        v = ("halt", str(h))
    return rt, v


def test_lost_ack_identical_repair_reconciles():
    rt, v = lost_ack_case("recheck", reconstruct=True)
    assert v == ("pass", None)
    assert rt.env.calls == 1                 # reconciled, not dispatched again
    assert rt.logs["foo.py"].top()["status"] == "applied"
    return {"verdict": v[0], "tool calls": rt.env.calls}


def test_lost_ack_identical_repair_halts_without_reconstruction():
    rt, v = lost_ack_case("recheck", reconstruct=False)
    assert v[0] == "halt" and "result unavailable" in v[1] and rt.env.calls == 1
    return {"verdict": "REQUIRES_REVIEW", "tool calls": rt.env.calls}


def test_lost_ack_seed_only_strands_write():
    rt, v = lost_ack_case("seed_only", reconstruct=True)
    assert v[0] == "incomplete" and rt.logs["foo.py"].top()["status"] == "pending"
    assert not rt.valid("verify")
    return {"verdict": v[0], "write entry": "pending", "verify": "no valid result"}


def planned_workflow():
    """plan (LLM) -> read foo.py (pre-write, takes the plan as an ordinary input)
       -> patch -> validate -> write -> verify read -> verify."""
    N = {}
    N["plan"] = Node("plan", "pure", fn=lambda delta=None: "v2" if delta else "v1", llm=True)
    N["r0"] = Node("r0", "read", ["plan"], scope="foo.py")
    N["patch"] = Node("patch", "pure", ["r0", "plan"],
                      fn=lambda src, plan: ["good" if (plan == "v2" and src == [["orig", "w"]]) else "bad", "p"])
    N["validate"] = Node("validate", "guard", ["patch"], fn=lambda p: {"ok": True, "value": p})
    N["w"] = Node("w", "mutate", ["validate"], scope="foo.py")
    N["r1"] = Node("r1", "read", scope="foo.py", after=["w"])
    N["verify"] = Node("verify", "guard", ["r1"],
                       fn=lambda s: {"ok": s == [["good", "w"]], "delta": "tests fail"})
    return N


def test_pinned_pre_read_after_write():
    rt = Runtime(planned_workflow(), fresh_env(), reads="pinned")
    assert rt.start() == ("fail", "verify")
    assert rt.env.files["foo.py"] == [["bad", "w"]]       # checkout already changed
    assert rt.recover("verify") == ("pass", None)
    assert rt.execs["r0"] == 2                              # pre-write read executed again
    assert rt.rec["r0"]["out"] == [["orig", "w"]]           # and saw the base bytes
    return {"r0 executions": 2, "bytes read": "base snapshot"}


def test_live_pre_read_caught():
    rt = Runtime(planned_workflow(), fresh_env(), reads="live")
    rt.start()
    try:
        rt.recover("verify")
    except AssertionError as e:
        assert "observed bytes outside its bound version" in str(e)
        return {"oracle": "caught a read of post-write bytes under the base key"}
    raise AssertionError("live read not caught")


def two_guard_workflow():
    """patch feeds two terminal guards: lint (on the patch) and buildok (on a build
    of the written file).  Round 1: lint fails, build passes.  The repair fixes
    lint, but the rebuild of the repaired file times out."""
    N = {}
    N["r0"] = Node("r0", "read", scope="foo.py")
    N["patch"] = Node("patch", "pure", ["r0"],
                      fn=lambda src, delta=None: ["clean" if delta else "bad-style", "p"], llm=True)
    N["lint"] = Node("lint", "guard", ["patch"],
                     fn=lambda p: {"ok": p[0] != "bad-style", "delta": "style errors"})
    N["validate"] = Node("validate", "guard", ["patch"], fn=lambda p: {"ok": True, "value": p})
    N["w"] = Node("w", "mutate", ["validate"], scope="foo.py")
    N["build"] = Node("build", "read", scope="foo.py", after=["w"])
    N["buildok"] = Node("buildok", "guard", ["build"],
                        fn=lambda b: {"ok": bool(b), "delta": "build failed"})
    return N


def stale_verdict_case(mode):
    rt = Runtime(two_guard_workflow(), fresh_env(), mode=mode,
                 faults={"build": [None, "timeout"]})
    assert rt.start() == ("fail", "lint")
    return rt, rt.recover("lint")


def test_failed_rebuild_blocks_stale_verdict():
    rt, v = stale_verdict_case("recheck")
    assert rt.rec["lint"]["out"]["ok"] and rt.rec["build"]["status"] == "failed"
    assert rt.rec["buildok"]["status"] == "ok"            # old true verdict still stored...
    assert "buildok" not in rt.avail                       # ...but not available this round
    assert v[0] == "incomplete"
    return {"verdict": v[0], "buildok": "stored ok(true), unavailable"}


def test_third_revision_passes_on_stale_verdict():
    rt, v = stale_verdict_case("no_avail")
    assert v == ("pass", None) and rt.rec["build"]["status"] == "failed"
    return {"verdict": "pass", "build": "failed"}


def lost_ack_llm_fails_case(mode):
    rt = Runtime(workflow(lambda src, delta=None: ["good", "patched"]), fresh_env(), mode=mode,
                 faults={"w": ["timeout_after"], "patch'": ["timeout"]}, retry_cap=0)
    assert rt.start() == ("incomplete", "w")
    return rt, rt.recover("w")


def test_lost_ack_llm_fails_still_reconciled():
    rt, v = lost_ack_llm_fails_case("recheck")
    e = rt.logs["foo.py"].top()
    assert rt.rec["patch'"]["status"] == "failed"
    assert e["status"] == "applied" and e["out"] is None   # classified from the intent alone
    assert rt.env.calls == 1 and v[0] == "incomplete"
    return {"verdict": v[0], "write entry": "applied, result unavailable", "tool calls": 1}


def test_third_revision_passes_after_failed_repair():
    rt, v = lost_ack_llm_fails_case("no_avail")
    assert rt.rec["patch'"]["status"] == "failed" and v == ("pass", None)
    return {"verdict": "pass", "repair LLM": "failed", "reason": "writer reused stale validate record"}


def test_availability_without_intent_reconciliation_strands_write():
    rt, v = lost_ack_llm_fails_case("avail_only")
    assert rt.logs["foo.py"].top()["status"] == "pending" and v[0] == "incomplete"
    return {"verdict": v[0], "write entry": "pending (writer blocked by unavailable input)"}


def three_round_workflow():
    """guardA depends on a normalized build summary and a config report.
    Round 0: guardA passes on (b, c0); guardB fails and triggers recovery.
    Round 1: config becomes c1 (guardA's key changes) but the build times out,
             so guardA is blocked.
    Round 2: the build recovers with the same output; the normalizer reuses b.
             guardA must be rechecked against (b, c1), not revived as (b, c0)."""
    N = {}
    N["cfg"] = Node("cfg", "pure",
                    fn=lambda delta=None: {"flags": "f2", "config": "c1"} if delta else {"flags": "f1", "config": "c0"},
                    llm=True)
    N["config"] = Node("config", "pure", ["cfg"], fn=lambda c: c["config"])
    N["flags"] = Node("flags", "pure", ["cfg"], fn=lambda c: c["flags"])
    N["build"] = Node("build", "pure", ["flags"], fn=lambda f: "b")
    N["norm"] = Node("norm", "pure", ["build"], fn=lambda b: b + "-summary")
    N["guardA"] = Node("guardA", "guard", ["norm", "config"],
                       fn=lambda nb, c: {"ok": c == "c0", "delta": "config incompatible with build"})
    N["guardB"] = Node("guardB", "guard", ["config"],
                       fn=lambda c: {"ok": c == "c1", "delta": "needs c1"})
    return N


def three_round_case(mode):
    rt = Runtime(three_round_workflow(), Env(scopes=()), mode=mode,
                 faults={"build": [None, "timeout", None]})
    assert rt.start() == ("fail", "guardB")
    v1 = rt.recover("guardB")
    assert v1[0] == "incomplete" and rt.rec["build"]["status"] == "failed"
    v2 = rt.recover("build", repair_fn=lambda: {"flags": "f2", "config": "c1"})
    return rt, v2


def test_three_round_key_recheck():
    rt, v = three_round_case("recheck")
    assert rt.rec["guardA"]["key"] == rt.key(rt.nodes["guardA"])
    assert v == ("fail", "guardA")                         # verdict for (b, c1), not (b, c0)
    return {"round 2 verdict": "fail (guardA rechecked against c1)"}


def test_fourth_revision_revives_stale_verdict():
    rt = Runtime(three_round_workflow(), Env(scopes=()), mode="fourth",
                 faults={"build": [None, "timeout", None]})
    rt.start(); rt.recover("guardB")
    try:
        rt.recover("build", repair_fn=lambda: {"flags": "f2", "config": "c1"})
    except AssertionError as e:
        assert "stale reuse at guardA" in str(e)        # key oracle on available nodes fires
    v = rt.verdict()                                     # what the evaluator would have consumed
    assert v == ("pass", None)
    assert rt.rec["guardA"]["key"] != rt.key(rt.nodes["guardA"])
    return {"round 2 verdict": "pass on guardA's (b, c0) verdict", "key oracle": "fired"}


def gate_workflow():
    N = workflow(lambda src, delta=None: ["good1", "p"])
    N["validate"].fn = lambda p: {"ok": p[0] != "evil", "value": p, "delta": "unsafe patch"}
    N["verify"].fn = lambda s: {"ok": s == [["good2", "w"]], "delta": "tests fail"}
    return N


def test_rejected_replacement_in_graph():
    rt = Runtime(gate_workflow(), fresh_env())
    assert rt.start() == ("fail", "verify")
    v = rt.recover("verify", repair_fn=lambda src: ["evil", "x"])
    assert rt.env.files["foo.py"] == [["good1", "w"]] and rt.env.calls == 1
    assert rt.rec["w"]["status"] == "rejected" and v == ("fail", "validate")
    return {"file": "good1 kept", "tool calls": 1, "verdict": "fail at validate"}


def test_fifth_revision_writes_rejected_payload():
    rt = Runtime(gate_workflow(), fresh_env(), approvals=False)
    rt.start()
    rt.recover("verify", repair_fn=lambda src: ["evil", "x"])
    assert rt.env.files["foo.py"] == [["evil", "w"]]
    return {"file": "good1 compensated, rejected 'evil' written"}


def replay_case(force):
    rt = Runtime(workflow(lambda src, delta=None: ["good", "patched"]), fresh_env(),
                 force_replay=force)
    rt.start()
    before = dict(rt.execs)
    rt.recover("verify", repair_fn=lambda src: ["good", "patched"])   # identical bytes
    return {k: rt.execs[k] - before.get(k, 0) for k in ("validate", "r1", "verify")}


def test_forced_replay_ablation():
    ref, abl = replay_case(False), replay_case(True)
    assert sum(ref.values()) == 0 and abl == {"validate": 1, "r1": 1, "verify": 1}
    return {"reference re-executions": ref, "forced replay re-executions": abl}


IGNORED = ("__pycache__/", "build/", ".pytest_cache/", ".env")


def changed_unowned(rt):
    """Finalizer comparison set.  'tracked' (ninth revision): files tracked at task
    start plus declared paths, minus ignored generated paths.  'all' (eighth
    revision): every file now present or present at start."""
    owned = set(rt.logs)
    declared = set(rt.unowned)
    if rt.compare == "all":
        paths = set(rt.start_files) | set(rt.env.files)
    else:
        paths = set(rt.start_files) | declared
        paths = {p for p in paths if not p.startswith(IGNORED)}
    return sorted(p for p in paths - owned
                  if rt.env.files.get(p) != rt.start_files.get(p))


class Workspace:
    def __init__(self, files):
        self.files = files


def scored_patch(rt, binary=True):
    """Tenth revision: the scored artifact is built from snapshots, never the live
    checkout.  Diff each owned scope's recorded post-state snapshot (base if the
    log is empty) against the base commit, new files included; apply it to the
    base and check that it reproduces those snapshots."""
    patch = {}
    for sc, log in rt.logs.items():
        top = log.top()
        post = top["post_snap"] if (top and top["status"] == "applied") else log.base_snap
        if post != rt.start_files.get(sc):
            if not binary and any("\x00" in x for row in (post or []) for x in row if isinstance(x, str)):
                continue                          # a text-only diff silently drops binary files
            patch[sc] = post
    ws = copy.deepcopy(rt.start_files)
    for p, v in patch.items():
        ws[p] = copy.deepcopy(v)
    for sc, log in rt.logs.items():
        top = log.top()
        post = top["post_snap"] if (top and top["status"] == "applied") else log.base_snap
        if ws.get(sc) != post:
            return patch, None                    # round-trip check failed: PATCH_MISMATCH
    return patch, Workspace(ws)


def scored_workspace(rt, scoring):
    if scoring in ("snapshot", "text_diff"):
        return scored_patch(rt, binary=(scoring == "snapshot"))[1]
    # ninth revision: git diff of the live checkout over tracked files (new files left out)
    return Workspace({p: copy.deepcopy(rt.env.files.get(p)) for p in rt.start_files})


def round_bound(rt, r_max):
    """(R_max + 1)(1 + (k_retry + 1)|V|): at most R_max + 1 instances, and within one
    instance every round adds a success or a counted failure to some node."""
    return (r_max + 1) * (1 + (rt.retry_cap + 1) * len(rt.nodes))


def run_task(rt, repairs=(), r_max=3, oracle=None, between_rounds=None, before_finalize=None,
             count_retries=False, v_term=None, max_rounds=50, scoring="snapshot", live_oracle=False,
             retry_after_limit=True):
    """Outer controller: rounds until pass or R_max repair rounds; retries in place
    do not count against R_max (count_retries emulates the eighth revision); every
    stop finalized once.  Success = status PASS after finalization AND the oracle."""
    repairs = list(repairs)
    try:
        v = rt.start()
        r = 0
        while (v[0] != "pass" and rt.round < max_rounds
               and (r < r_max or (retry_after_limit and rt.retryable(v[1])))):
            if between_rounds:
                between_rounds(rt)
            v = rt.recover(v[1], repair_fn=repairs[0] if repairs else None)
            if rt.last_action == "repair" and repairs:
                repairs.pop(0)
            if rt.last_action == "repair" or count_retries:
                r += 1
        reason = "PASS" if v[0] == "pass" else "REPAIR_LIMIT"
    except Halt:
        reason = "REQUIRES_REVIEW"
    except Rejected:
        reason = "REJECTED"
    except Unrepairable:
        reason = "UNREPAIRABLE"
    if v_term:                                         # terminal verification, on the overlay if enabled
        v_term({} if rt.overlay else rt.env.files)
    if before_finalize:
        before_finalize(rt)
    scopes, status = finalize(rt.logs, reason)        # full check of every owned scope
    for sc in changed_unowned(rt):                    # unowned files: compare with task start
        scopes[sc] = "requires_review"
        if status != "UNRESOLVED":
            status = "REQUIRES_REVIEW"
    if oracle is None:
        oracle_ok = None
    elif live_oracle:                                  # oracle run on the live checkout (eighth revision)
        oracle_ok = oracle(rt.env)
    else:
        ws = scored_workspace(rt, scoring)
        if ws is None:
            status, oracle_ok = "PATCH_MISMATCH", False    # never a success; own taxonomy row
        else:
            oracle_ok = oracle(ws)
    success = status == "PASS" and oracle_ok is not False
    category = ("success" if success else
                "graph_pass_oracle_fail" if status == "PASS" and oracle_ok is False else status)
    return dict(reason=reason, status=status, scopes=scopes, oracle=oracle_ok,
                success=success, category=category, rounds=rt.round,
                repairs=rt.repairs, retries=rt.retries)


def reject_then_fix_workflow():
    N = workflow(lambda src, delta=None: ["good", "p"] if delta else ["evil", "p"])
    N["validate"].fn = lambda p: {"ok": p[0] != "evil", "value": p, "delta": "unsafe patch"}
    return N


def test_rejection_starts_repair_round():
    rt = Runtime(reject_then_fix_workflow(), fresh_env())
    out = run_task(rt, oracle=lambda env: env.files["foo.py"] == [["good", "w"]])
    assert out["success"] and out["rounds"] == 1 and rt.env.calls == 1
    return {"category": out["category"], "repair rounds": out["rounds"], "tool calls": rt.env.calls}


def test_sixth_revision_rejection_ends_run():
    rt = Runtime(reject_then_fix_workflow(), fresh_env()); rt.reject_stops = True
    out = run_task(rt)
    assert out["reason"] == "REJECTED" and not out["success"] and out["rounds"] == 0
    return {"stop reason": out["reason"], "repair rounds": 0}


def test_external_write_between_rounds_halts():
    rt = Runtime(workflow(lambda src, delta=None: ["good" if delta else "bad", "p"]), fresh_env())
    def intruder(rt):
        rt.env.files["foo.py"] = [["intruder", "ext"]]
    out = run_task(rt, between_rounds=intruder)
    assert out["reason"] == "REQUIRES_REVIEW" and out["scopes"]["foo.py"] == "requires_review"
    return {"stop reason": out["reason"], "foo.py": out["scopes"]["foo.py"]}


def test_graph_pass_oracle_fail_not_success():
    rt = Runtime(workflow(lambda src, delta=None: ["good", "p"]), fresh_env())
    out = run_task(rt, oracle=lambda env: False)     # proxy guard passes, official harness fails
    assert out["status"] == "PASS" and not out["success"] and out["category"] == "graph_pass_oracle_fail"
    return {"graph": "PASS", "oracle": "fail", "scored": out["category"]}


def test_w4_rejects_terminal_guard_on_pre_write_version():
    N = workflow(lambda src, delta=None: ["good", "p"])
    N["verify"].inputs = ["r0"]                      # terminal guard reads the pre-write snapshot
    try:
        compile_graph(N)
    except CompileError as e:
        assert "W4" in str(e)
        return {"compile": "rejected (W4)"}
    raise AssertionError


def transient_workflow():
    N = workflow(lambda src, delta=None: ["good2", "p"] if delta else ["good1", "p"])
    N["verify"].fn = lambda s: {"ok": s[0][0].startswith("good"), "delta": "tests fail"}
    return N


def test_transient_error_retries_in_place():
    rt = Runtime(transient_workflow(), fresh_env(), faults={"r1": ["transient"]})
    out = run_task(rt)
    assert out["success"] and rt.env.files["foo.py"] == [["good1", "w"]]
    assert rt.env.calls == 1 and rt.execs["patch"] == 1
    return {"patch": "kept (good1)", "write calls": 1, "rounds": out["rounds"]}


def test_transient_error_regenerates_under_seventh_revision():
    rt = Runtime(transient_workflow(), fresh_env(), faults={"r1": ["transient"]})
    rt.classify_failures = False
    out = run_task(rt)
    assert rt.env.files["foo.py"] == [["good2", "w"]] and rt.env.calls == 2
    return {"patch": "regenerated (good1 compensated, good2 written)", "write calls": 2}


def llm_chain_workflow():
    N = {}
    N["planner"] = Node("planner", "pure", fn=lambda delta=None: "plan-B" if delta else "plan-A", llm=True)
    N["coder"] = Node("coder", "pure", ["planner"], fn=lambda plan, delta=None: "code for " + plan, llm=True)
    N["check"] = Node("check", "guard", ["coder"], fn=lambda c: {"ok": True, "delta": "-"})
    return N


def test_llm_timeout_retries_llm_not_planner():
    rt = Runtime(llm_chain_workflow(), Env(scopes=()), faults={"coder": ["timeout"]})
    out = run_task(rt)
    assert out["success"] and rt.execs["planner"] == 1 and rt.rec["coder"]["out"] == "code for plan-A"
    return {"planner executions": 1, "coder": "retried in place"}


def test_external_write_after_last_reconciliation_caught():
    rt = Runtime(workflow(lambda src, delta=None: ["good", "p"]), fresh_env())
    def intruder(rt):
        rt.env.files["foo.py"] = [["intruder", "ext"]]
    out = run_task(rt, before_finalize=intruder, oracle=lambda env: True)
    assert out["reason"] == "PASS" and out["status"] == "REQUIRES_REVIEW" and not out["success"]
    return {"stop reason": "PASS", "status after finalization": out["status"], "success": False}


def unowned_workflow():
    N = workflow(lambda src, delta=None: ["good", "p"])
    N["cfg"] = Node("cfg", "read", scope="cfg.toml")
    N["verify"].inputs = ["r1", "cfg"]
    N["verify"].fn = lambda s, c: {"ok": s == [["good", "w"]] and c == [["strict", "u"]], "delta": "-"}
    return N


def test_unowned_file_pinned_and_checked():
    env = fresh_env(); env.files["cfg.toml"] = [["strict", "u"]]
    rt = Runtime(unowned_workflow(), env)
    def intruder(rt):
        rt.env.files["cfg.toml"] = [["lax", "ext"]]
    out = run_task(rt, before_finalize=intruder)
    assert out["scopes"]["cfg.toml"] == "requires_review" and out["status"] == "REQUIRES_REVIEW"
    return {"cfg.toml": "external change caught at finalization", "status": out["status"]}


def test_w4_cone_loophole_rejected():
    N = workflow(lambda src, delta=None: ["good", "p"])
    N["parser"] = Node("parser", "pure", ["r0"], fn=lambda s: s)
    N["verify"].inputs = ["r1", "parser"]
    N["verify"].fn = lambda s, p: {"ok": True, "delta": "-"}
    try:
        compile_graph(N)
    except CompileError as e:
        assert "outside every writer's input cone" in str(e)
        return {"compile": "rejected (pre-write read reaches terminal guard via parser)"}
    raise AssertionError


def test_w4_lint_on_patch_allowed():
    order, _ = compile_graph(two_guard_workflow())
    return {"compile": "lint on the patch is allowed"}


def test_w4_unobserved_writer_rejected():
    N = workflow(lambda src, delta=None: ["good", "p"])
    del N["r1"]
    N["verify"].inputs = ["report"]
    N["verify"].fn = lambda o: {"ok": True, "delta": "-"}
    try:
        compile_graph(N)
    except CompileError as e:
        assert "not observed by a post-write read" in str(e)
        return {"compile": "rejected (writer outside every terminal cone's post-write reads)"}
    raise AssertionError


# ---------------------------------------------------------------- ninth revision
def stochastic_workflow():
    """The patch LLM samples a different (also correct) patch when asked again."""
    N = workflow(lambda src, delta=None: ["good2", "p"] if delta else ["good1", "p"])
    N["verify"].fn = lambda s: {"ok": s[0][0].startswith("good"), "delta": "tests fail"}
    return N


def write_timeout_case(fault, eighth=False):
    rt = Runtime(stochastic_workflow(), fresh_env(), faults={"w": [fault]})
    if eighth:
        rt.retry_mutate = False
    out = run_task(rt)
    comp = sum(1 for e in rt.logs["foo.py"].history if e["status"] == "compensated")
    patch_calls = sum(v for k, v in rt.execs.items() if k.startswith("patch"))
    return rt, out, comp, patch_calls


def test_write_timeout_after_landing_retried():
    rt, out, comp, pc = write_timeout_case("timeout_after")
    assert out["success"] and rt.env.calls == 1 and comp == 0 and pc == 1
    assert rt.env.files["foo.py"] == [["good1", "w"]] and out["repairs"] == 0
    return {"LLM calls": pc, "compensations": comp, "write calls": rt.env.calls, "category": out["category"]}


def test_write_timeout_regenerates_under_eighth_revision():
    rt, out, comp, pc = write_timeout_case("timeout_after", eighth=True)
    assert rt.env.files["foo.py"] == [["good2", "w"]] and rt.env.calls == 2 and comp == 1 and pc == 2
    return {"patch": "good1 compensated, good2 written", "write calls": 2}


def test_write_timeout_before_landing_resends_same_payload():
    rt, out, comp, pc = write_timeout_case("timeout_before")
    hist = [e["status"] for e in rt.logs["foo.py"].history]
    assert out["success"] and pc == 1 and comp == 0 and hist == ["dropped"]
    assert rt.env.files["foo.py"] == [["good1", "w"]] and rt.env.calls == 2
    return {"entry": "dropped, same (v, k) re-sent", "LLM calls": pc, "write calls": rt.env.calls}


def hang_workflow(seen):
    def patch(src, delta=None):
        if delta:
            seen.append(list(delta))
        return ["good", "p"] if delta else ["loop", "p"]
    return workflow(patch)


def hang_fault(nid, rt):
    """Tests time out while the written file contains the infinite loop."""
    if nid == "r1" and rt.view(rt.nodes["r1"])[0][0] == "loop":
        return "timeout"
    return None


def test_hang_escalates_after_retry_cap():
    seen = []
    rt = Runtime(hang_workflow(seen), fresh_env(), fault_fn=hang_fault, retry_cap=3)
    out = run_task(rt, r_max=1)
    assert out["success"] and out["retries"] == 3 and out["repairs"] == 1
    assert seen == [["timeout on r1, 4 attempts"]]
    return {"retries": 3, "then": "patch LLM repaired", "delta": seen[0][0], "R_max": 1}


def test_hang_never_escalates_under_eighth_revision():
    seen = []
    rt = Runtime(hang_workflow(seen), fresh_env(), fault_fn=hang_fault, retry_cap=None)
    out = run_task(rt, r_max=3, count_retries=True)
    assert out["reason"] == "REPAIR_LIMIT" and out["repairs"] == 0 and not seen
    return {"stop": "REPAIR_LIMIT", "patch LLM saw the hang": False, "retries": out["retries"]}


def branch_workflow():
    N = {}
    N["fetch"] = Node("fetch", "pure", fn=lambda: "data")
    N["fetchok"] = Node("fetchok", "guard", ["fetch"], fn=lambda d: {"ok": d == "data", "delta": "-"})
    N["gen"] = Node("gen", "pure", fn=lambda delta=None: "fixed" if delta else "broken", llm=True)
    N["check"] = Node("check", "guard", ["gen"], fn=lambda g: {"ok": g == "fixed", "delta": "check fails"})
    return N


def branch_case(eighth):
    rt = Runtime(branch_workflow(), Env(scopes=()), faults={"fetch": ["timeout"]})
    rt.earliest_nonretryable = not eighth
    assert rt.order.index("fetch") < rt.order.index("check")
    return run_task(rt)


def test_retry_and_repair_in_one_round():
    out = branch_case(False)
    assert out["success"] and out["rounds"] == 1
    return {"rounds": 1, "fetch": "retried", "gen": "repaired"}


def test_retry_delays_repair_under_eighth_revision():
    out = branch_case(True)
    assert out["success"] and out["rounds"] == 2
    return {"rounds": 2, "round 1": "retry only, check still false"}


def cache_case(eighth):
    N = workflow(lambda src, delta=None: ["good", "p"])
    N["r1"].cache = "__pycache__/foo.cpython-312.pyc"
    rt = Runtime(N, fresh_env())
    if eighth:
        rt.overlay, rt.compare = False, "all"
    def v_term(files):
        files[".pytest_cache/v/lastfailed"] = [["{}", "gen"]]
    return rt, run_task(rt, v_term=v_term, oracle=lambda env: True)


def test_generated_files_not_flagged():
    rt, out = cache_case(False)
    assert out["success"] and not any(k.startswith(("__pycache__", ".pytest_cache")) for k in rt.env.files)
    return {"status": out["status"], "caches": "written to the discarded overlay"}


def test_generated_files_flagged_under_eighth_revision():
    rt, out = cache_case(True)
    assert out["status"] == "REQUIRES_REVIEW" and not out["success"]
    return {"status": out["status"], "flagged": sorted(k for k, v in out["scopes"].items() if v == "requires_review")}


def test_two_consecutive_repairs_thread_deltas():
    def patch(src, delta=None):
        n = len(delta or [])
        return ["good" if n >= 2 else f"bad{n}", "p"]
    N = workflow(patch)
    N["verify"].fn = lambda s: {"ok": s == [["good", "w"]], "delta": f"tests fail on {s[0][0]}"}
    rt = Runtime(N, fresh_env())
    out = run_task(rt, r_max=3)
    assert out["success"] and out["repairs"] == 2
    assert "patch''" in rt.nodes and "patch'" not in rt.nodes and "patch" not in rt.nodes
    assert rt.nodes["patch''"].deltas == ["tests fail on bad0", "tests fail on bad1"]
    return {"u''": "replaced u'", "deltas seen by u''": rt.nodes["patch''"].deltas}


# ---------------------------------------------------------------- tenth revision
def two_coder_workflow(name_files=True):
    """Two coders, each feeding a writer for its own file; one build reads both."""
    N = {}
    N["coderA"] = Node("coderA", "pure", fn=lambda delta=None: ["goodA" if delta else "badA", "p"], llm=True)
    N["coderB"] = Node("coderB", "pure", fn=lambda delta=None: ["goodB2" if delta else "goodB", "p"], llm=True)
    for x, f in (("A", "a.py"), ("B", "b.py")):
        N["val" + x] = Node("val" + x, "guard", ["coder" + x], fn=lambda p: {"ok": True, "value": p})
        N["w" + x] = Node("w" + x, "mutate", ["val" + x], scope=f)
        N["r" + x] = Node("r" + x, "read", scope=f, after=["w" + x])
    N["build"] = Node("build", "pure", ["rA", "rB"],
                      fn=lambda a, b: {"a.py": a[0][0].startswith("good"), "b.py": b[0][0].startswith("good")})
    N["buildok"] = Node("buildok", "guard", ["build"],
                        fn=lambda res: {"ok": all(res.values()), "delta": "build fails",
                                        "files": sorted(f for f, ok in res.items() if not ok) if name_files else []})
    return N


def two_coder_env():
    env = Env(scopes=("a.py", "b.py"))
    env.files["a.py"] = [["origA", "w"]]; env.files["b.py"] = [["origB", "w"]]
    return env


def test_two_coders_only_owner_repaired():
    rt = Runtime(two_coder_workflow(), two_coder_env())
    out = run_task(rt)
    assert out["success"] and out["repairs"] == 1
    assert "coderA'" in rt.nodes and "coderB" in rt.nodes and rt.execs["coderB"] == 1
    assert rt.env.calls == 3                       # wA, wB, then wA again; b.py untouched
    return {"repaired": "coderA only", "write calls": 3, "category": out["category"]}


def test_two_coders_ninth_revision_repairs_wrong_coder():
    rt = Runtime(two_coder_workflow(), two_coder_env()); rt.locus_rule = "nearest"
    rt.start()
    v = rt.recover("buildok")
    assert "coderB'" in rt.nodes and "coderA" in rt.nodes and v == ("fail", "buildok")
    return {"repaired": "coderB (tie broken by order)", "round verdict": "fail; a.py still broken"}


def test_two_coders_unmapped_repairs_both():
    rt = Runtime(two_coder_workflow(name_files=False), two_coder_env())
    rt.start()
    rt.recover("buildok")
    assert "coderA'" in rt.nodes and "coderB'" in rt.nodes
    return {"delta names no file": "both coders at minimal distance repaired"}


def summarizer_workflow():
    N = workflow(lambda src, delta=None: ["good", "p"] if delta else ["bad", "p"])
    N["summ"] = Node("summ", "pure", ["r1"], fn=lambda s, delta=None: "summary: " + s[0][0], llm=True)
    N["verify"].inputs = ["summ"]
    N["verify"].fn = lambda t: {"ok": t == "summary: good", "delta": "tests fail"}
    return N


def test_summarizer_not_repaired():
    rt = Runtime(summarizer_workflow(), fresh_env())
    out = run_task(rt)
    assert out["success"] and "patch'" in rt.nodes and "summ" in rt.nodes and out["repairs"] == 1
    return {"repaired": "patch (via the state edge w -> r1)", "summarizer": "untouched"}


def test_summarizer_repaired_under_ninth_revision():
    rt = Runtime(summarizer_workflow(), fresh_env()); rt.locus_rule = "nearest"
    rt.start()
    v = rt.recover("verify")
    assert "summ'" in rt.nodes and "patch" in rt.nodes and v[0] == "fail"
    return {"repaired": "summarizer", "patch": "unchanged; round fails"}


def new_file_workflow():
    N = {}
    N["r0"] = Node("r0", "read", scope="new.py")
    N["patch"] = Node("patch", "pure", ["r0"], fn=lambda src, delta=None: ["good", "p"], llm=True)
    N["validate"] = Node("validate", "guard", ["patch"], fn=lambda p: {"ok": True, "value": p})
    N["w"] = Node("w", "mutate", ["validate"], scope="new.py")
    N["r1"] = Node("r1", "read", scope="new.py", after=["w"])
    N["verify"] = Node("verify", "guard", ["r1"], fn=lambda s: {"ok": s == [["good", "w"]], "delta": "-"})
    return N


def new_file_case(scoring):
    env = fresh_env()
    assert "new.py" not in env.files
    rt = Runtime(new_file_workflow(), env)
    out = run_task(rt, scoring=scoring, oracle=lambda ws: ws.files.get("new.py") == [["good", "w"]])
    return rt, out


def test_new_file_in_scored_patch():
    rt, out = new_file_case("snapshot")
    patch, ws = scored_patch(rt)
    assert "new.py" in patch and out["success"]
    return {"patch files": sorted(patch), "applies to base": "reproduces the snapshot", "category": out["category"]}


def test_new_file_lost_by_tracked_diff():
    rt, out = new_file_case("tracked_diff")
    assert out["status"] == "PASS" and out["category"] == "graph_pass_oracle_fail"
    return {"scored patch": "new.py missing", "category": out["category"]}


def env_file_case(live):
    N = workflow(lambda src, delta=None: ["okish", "p"])
    N["verify"].fn = lambda s: {"ok": s[0][0].startswith("ok"), "delta": "tests fail"}    # proxy check
    env = fresh_env(); env.files[".env"] = [["STRICT", "x"]]
    rt = Runtime(N, env)
    def intruder(rt):
        rt.env.files[".env"] = [["SKIP_TESTS=1", "ext"]]   # gitignored file the official tests read
    official = lambda ws: ws.files["foo.py"] == [["good", "w"]] or ws.files.get(".env") == [["SKIP_TESTS=1", "ext"]]
    return run_task(rt, before_finalize=intruder, oracle=official, live_oracle=live)


def test_ignored_file_drift_cannot_affect_score():
    out = env_file_case(live=False)
    assert out["status"] == "PASS" and out["category"] == "graph_pass_oracle_fail"
    return {"scored on": "base + snapshot patch", "category": out["category"]}


def test_ignored_file_drift_scores_live_checkout():
    out = env_file_case(live=True)
    assert out["success"]
    return {"scored on": "live checkout", "outcome": "false success (defect reproduced)"}


def test_retry_counter_resets_on_key_change():
    def patch(src, delta=None):
        return ["good" if len(delta or []) >= 2 else ("loop2" if delta else "loop"), "p"]
    def hang(nid, rt):
        return "timeout" if nid == "r1" and rt.view(rt.nodes["r1"])[0][0].startswith("loop") else None
    rt = Runtime(workflow(patch), fresh_env(), fault_fn=hang, retry_cap=3)
    out = run_task(rt, r_max=3)
    assert out["success"] and out["retries"] == 6 and out["repairs"] == 2
    return {"retries": "3 per patch version", "repairs": 2}


def test_random_retry_traces_within_round_bound(n=2000, seed=11):
    import random
    rng = random.Random(seed)
    worst = 0; outcomes = {}
    for _ in range(n):
        def patch(src, delta=None):
            return [rng.choice(["good", "bad"]), "p"]
        def faults(nid, rt):
            if rng.random() < 0.35:
                if nid == "w":
                    return rng.choice(["timeout_before", "timeout_after"])
                return rng.choice(["timeout", "transient"])
            return None
        rt = Runtime(workflow(patch), fresh_env(), fault_fn=faults, retry_cap=3)
        out = run_task(rt, r_max=3, max_rounds=10 ** 6)
        bound = round_bound(rt, 3)
        assert rt.round <= bound, (rt.round, bound)
        assert sum(1 for _, was in rt.env.audit if was) == 0
        worst = max(worst, rt.round)
        outcomes[out["category"]] = outcomes.get(out["category"], 0) + 1
    return {"runs": n, "max rounds": worst, "bound": round_bound(rt, 3), "outcomes": outcomes}


# ---------------------------------------------------------------- eleventh revision
def codemod_workflow():
    """A deterministic codemod (no LLM anywhere) whose payload the gate rejects."""
    N = workflow(lambda src: ["unsafe", "p"])
    N["patch"].llm = False
    N["validate"].fn = lambda p: {"ok": p[0] != "unsafe", "value": p, "delta": "unsafe rewrite"}
    return N


def test_dead_end_named_stop():
    rt = Runtime(codemod_workflow(), fresh_env())
    out = run_task(rt)
    assert out["reason"] == "UNREPAIRABLE" and out["status"] == "UNREPAIRABLE" and rt.round == 1
    return {"stop": out["reason"], "rounds": rt.round, "budget stop": False}


def test_dead_end_loops_under_tenth_revision():
    rt = Runtime(codemod_workflow(), fresh_env())
    rt.dead_end_stop = rt.union_triggers = False
    out = run_task(rt, max_rounds=50)
    assert rt.round == 50 and out["repairs"] == 0
    return {"rounds without progress": 50, "would end": "BUDGET_STOP (mislabelled)"}


def late_timeout_case(always, retry_after_limit=True):
    def patch(src, delta=None):
        return ["good" if len(delta or []) >= 3 else f"bad{len(delta or [])}", "p"]
    seen = {"n": 0}
    def flaky(nid, rt):
        if nid == "r1" and rt.view(rt.nodes["r1"])[0][0] == "good":
            seen["n"] += 1
            return "timeout" if (always or seen["n"] == 1) else None
        return None
    rt = Runtime(workflow(patch), fresh_env(), fault_fn=flaky)
    return rt, run_task(rt, r_max=3, retry_after_limit=retry_after_limit)


def test_retry_after_last_repair():
    rt, out = late_timeout_case(always=False)
    assert out["success"] and out["repairs"] == 3 and out["retries"] == 1
    return {"repairs": 3, "then": "verify build timed out, retried, passed"}


def test_retry_after_last_repair_blocked_under_tenth_revision():
    rt, out = late_timeout_case(always=False, retry_after_limit=False)
    assert out["reason"] == "REPAIR_LIMIT" and out["repairs"] == 3 and out["retries"] == 0
    return {"stop": "REPAIR_LIMIT", "correct patch": "applied but never verified"}


def test_retries_exhausted_after_last_repair():
    rt, out = late_timeout_case(always=True)
    assert out["reason"] == "REPAIR_LIMIT" and out["repairs"] == 3 and out["retries"] == 3
    return {"stop": "REPAIR_LIMIT", "fourth repair": False, "retries": 3}


def test_build_cites_one_file():
    N = two_coder_workflow()
    N["coderA"].fn = lambda delta=None: ["goodA", "p"]
    N["coderB"].fn = lambda delta=None: ["goodB" if delta else "badB", "p"]
    N["coderA"].base_fn, N["coderB"].base_fn = N["coderA"].fn, N["coderB"].fn
    rt = Runtime(N, two_coder_env())
    out = run_task(rt)
    assert out["success"] and "coderB'" in rt.nodes and "coderA" in rt.nodes
    return {"diagnostic names": "b.py", "repaired": "coderB only", "build read": "both files"}


def test_git_commit_writer_rejected():
    N = workflow(lambda src, delta=None: ["good", "p"])
    N["w"].tool = "git_commit"
    try:
        compile_graph(N)
    except CompileError as e:
        assert "A1" in str(e)
        return {"compile": "rejected: git commit's post-state is not predictable (A1)"}
    raise AssertionError


def escalation_workflow():
    N = workflow(lambda src, delta=None: ["good", "p"] if len(delta or []) >= 2 else ["evil", "p"])
    N["validate"].fn = lambda p: {"ok": p[0] != "evil", "value": p, "delta": "unsafe patch"}
    N["planner"] = Node("planner", "pure", fn=lambda delta=None: "plan", llm=True)   # deterministic
    N["suite"] = Node("suite", "pure", ["planner"], fn=lambda p: "report")
    N["suiteok"] = Node("suiteok", "guard", ["suite"], fn=lambda r: {"ok": True, "delta": "-"})
    return N


def escalation_case(tenth):
    rt = Runtime(escalation_workflow(), fresh_env(), retry_cap=1,
                 fault_fn=lambda nid, rt: "timeout" if nid == "suite" else None)
    if tenth:
        rt.union_triggers = rt.skip_escalated = False
    return rt, run_task(rt, r_max=3)


def test_escalated_node_not_rerun():
    rt, out = escalation_case(False)
    assert rt.execs["suite"] == 2                    # k_retry + 1 under its unchanged key
    assert rt.env.files["foo.py"] == [["good", "w"]] and out["reason"] == "REPAIR_LIMIT"
    return {"suite executions": 2, "patch": "fixed in the union round", "stop": out["reason"]}


def test_escalated_node_reruns_under_tenth_revision():
    rt, out = escalation_case(True)
    assert rt.execs["suite"] > 2
    return {"suite executions": rt.execs["suite"], "each extra": "a full timeout"}


def test_b3m_retries_in_place():
    rt = Runtime(transient_workflow(), fresh_env(), faults={"r1": ["transient"]}); rt.b3m = True
    out = run_task(rt)
    assert out["success"] and rt.restores == 0 and rt.execs["validate"] == 1 and rt.env.calls == 1
    rt2 = Runtime(workflow(lambda src, delta=None: ["good" if delta else "bad", "p"]), fresh_env()); rt2.b3m = True
    out2 = run_task(rt2)
    assert out2["success"] and rt2.restores == 1 and rt2.execs["validate"] == 2
    return {"transient timeout": "retry in place, 0 restores", "repair": "1 restore, downstream re-executed"}


def binary_case(scoring):
    N = workflow(lambda src, delta=None: ["\x00ELF", "p"])
    N["verify"].fn = lambda s: {"ok": s[0][0].startswith("\x00"), "delta": "-"}
    rt = Runtime(N, fresh_env())
    return run_task(rt, scoring=scoring, oracle=lambda ws: ws.files["foo.py"][0][0].startswith("\x00"))


def test_binary_patch_round_trip():
    ok, bad = binary_case("snapshot"), binary_case("text_diff")
    assert ok["success"] and bad["status"] == "PATCH_MISMATCH" and not bad["success"]
    return {"git diff --binary": "round trip holds", "text-only diff": "PATCH_MISMATCH, not a success"}


TESTS = [
    ("old W6 makes read-patch-write-verify cyclic", test_old_w6_cycle),
    ("versioned reads: compile and recover read-patch-write-verify on one file", test_read_patch_write_verify_recovery),
    ("same bytes, new status: read rechecked, not re-run", test_same_bytes_no_rerun),
    ("first-revision execute-on-dirty re-runs the read", test_same_bytes_old_rule_reruns),
    ("lost ack + identical repair: reconciled, not re-dispatched, verified", test_lost_ack_identical_repair_reconciles),
    ("lost ack + identical repair, no reconstruction: halts, not re-dispatched", test_lost_ack_identical_repair_halts_without_reconstruction),
    ("second-revision seeding strands the pending write", test_lost_ack_seed_only_strands_write),
    ("pinned view: pre-write read re-executed after the write sees base bytes", test_pinned_pre_read_after_write),
    ("live checkout read under the base key is caught by the observed-bytes oracle", test_live_pre_read_caught),
    ("one guard repaired, other guard's rebuild fails: round incomplete", test_failed_rebuild_blocks_stale_verdict),
    ("third-revision rule passes on the stale verdict", test_third_revision_passes_on_stale_verdict),
    ("lost ack, then repair LLM fails: intent still reconciled, not re-dispatched", test_lost_ack_llm_fails_still_reconciled),
    ("third-revision rule passes after the repair LLM failed (stale input reused)", test_third_revision_passes_after_failed_repair),
    ("availability alone, without intent-first reconciliation, strands the write", test_availability_without_intent_reconciliation_strands_write),
    ("three rounds: key changed while blocked is rechecked when dependencies recover", test_three_round_key_recheck),
    ("fourth-revision rule revives the stale verdict in round 2", test_fourth_revision_revives_stale_verdict),
    ("graph: rejected replacement leaves the applied patch, no call", test_rejected_replacement_in_graph),
    ("graph: fifth-revision path compensates and writes the rejected payload", test_fifth_revision_writes_rejected_payload),
    ("H5 ablation: forced downstream replay re-executes; reference does not", test_forced_replay_ablation),
    ("validator rejects in round 0: repair round runs, task succeeds", test_rejection_starts_repair_round),
    ("sixth-revision controller: rejection ends the run", test_sixth_revision_rejection_ends_run),
    ("external write on the applied scope between rounds: run halts", test_external_write_between_rounds_halts),
    ("graph passes, official oracle fails: not a success", test_graph_pass_oracle_fail_not_success),
    ("W4: terminal guard on a pre-write snapshot is rejected", test_w4_rejects_terminal_guard_on_pre_write_version),
    ("transient build error: retried in place, correct patch kept", test_transient_error_retries_in_place),
    ("seventh-revision rule regenerates the patch after a transient error", test_transient_error_regenerates_under_seventh_revision),
    ("LLM node times out: retried itself, planner untouched", test_llm_timeout_retries_llm_not_planner),
    ("external write after the last reconciliation: caught by the finalizer", test_external_write_after_last_reconciliation_caught),
    ("unowned file pinned at task start and checked at finalization", test_unowned_file_pinned_and_checked),
    ("W4: pre-write read reaching a terminal guard through a parser is rejected", test_w4_cone_loophole_rejected),
    ("W4: a lint guard on the patch is still allowed", test_w4_lint_on_patch_allowed),
    ("W4: a writer no terminal cone observes post-write is rejected", test_w4_unobserved_writer_rejected),
    ("write times out after landing: retried, no LLM call, no compensation", test_write_timeout_after_landing_retried),
    ("eighth-revision rule regenerates the patch after a write timeout", test_write_timeout_regenerates_under_eighth_revision),
    ("write times out before landing: same payload re-sent", test_write_timeout_before_landing_resends_same_payload),
    ("patch makes tests hang: k retries, then escalation with delta", test_hang_escalates_after_retry_cap),
    ("eighth-revision rule never escalates the hang", test_hang_never_escalates_under_eighth_revision),
    ("retryable failure and false verdict on independent branches: one round", test_retry_and_repair_in_one_round),
    ("eighth-revision trigger choice delays the repair by a round", test_retry_delays_repair_under_eighth_revision),
    ("build writes caches during the run and in V_term: not flagged", test_generated_files_not_flagged),
    ("eighth-revision comparison flags generated files", test_generated_files_flagged_under_eighth_revision),
    ("two consecutive repairs: u'' replaces u' and sees delta_1", test_two_consecutive_repairs_thread_deltas),
    ("two coders, build fails on a.py: only coderA repaired", test_two_coders_only_owner_repaired),
    ("ninth-revision locus repairs the wrong coder", test_two_coders_ninth_revision_repairs_wrong_coder),
    ("two coders, delta names no file: both repaired", test_two_coders_unmapped_repairs_both),
    ("summarizer LLM before the terminal guard: patch repaired, not the summarizer", test_summarizer_not_repaired),
    ("ninth-revision locus repairs the summarizer", test_summarizer_repaired_under_ninth_revision),
    ("writer creates a new file: in the scored patch, reproduces the snapshot", test_new_file_in_scored_patch),
    ("tracked-file diff loses the new file", test_new_file_lost_by_tracked_diff),
    ("external write to a gitignored file the tests read: score unaffected", test_ignored_file_drift_cannot_affect_score),
    ("live-checkout scoring turns the same drift into a false success", test_ignored_file_drift_scores_live_checkout),
    ("retry counter resets when the node's key changes", test_retry_counter_resets_on_key_change),
    ("2,000 random retry traces stay within the round bound", test_random_retry_traces_within_round_bound),
    ("gate rejects a deterministic codemod: named stop in one round", test_dead_end_named_stop),
    ("tenth-revision rule loops on the dead end", test_dead_end_loops_under_tenth_revision),
    ("third repair succeeds, verify times out: retried and passes", test_retry_after_last_repair),
    ("tenth-revision loop condition ends at REPAIR_LIMIT instead", test_retry_after_last_repair_blocked_under_tenth_revision),
    ("retries exhausted after the third repair: REPAIR_LIMIT, no fourth repair", test_retries_exhausted_after_last_repair),
    ("build diagnostic cites only b.py: only coder B repaired", test_build_cites_one_file),
    ("git commit as a write tool is rejected at compile time (A1)", test_git_commit_writer_rejected),
    ("node escalates in the same round as a gate rejection: not re-run", test_escalated_node_not_rerun),
    ("tenth-revision seeding re-runs the escalated node", test_escalated_node_reruns_under_tenth_revision),
    ("B3m: transient timeout retried in place, no restore", test_b3m_retries_in_place),
    ("binary file: --binary diff round-trips; text-only diff is PATCH_MISMATCH", test_binary_patch_round_trip),
]

if __name__ == "__main__":
    for name, t in TESTS:
        print(f"PASS  {name}  -> {t()}")
