"""Per-scope write logs on a real workspace (Section 5.2).

Same rules as the reference model (bac.reference.mutate_ref.ScopeLog), over
multi-file scopes and real bytes. Invariant at every reconciliation point:
either the live log is empty and the scope hash equals the base, or it holds
one applied entry whose post-state equals the scope hash (Lemma A.2).
"""
from __future__ import annotations

import json
import threading

from .errors import Halt, Rejected, ToolFailed, BudgetStop
from .tools import TOOLS
from .workspace import Workspace, h_obj


class ScopeLog:
    def __init__(self, ws: Workspace, owner: str, scope: tuple[str, ...], tool: str,
                 reconstruct: str | None = None):
        self.ws, self.owner, self.scope = ws, owner, tuple(scope)
        self.tool = TOOLS[tool]
        self.reconstruct = reconstruct          # None | "from_state" | "by_call"
        self.live: list[dict] = []
        self.history: list[dict] = []
        self.lock = threading.Lock()
        self.base = ws.scope_hash(self.scope)
        self.base_snap = ws.snapshot(self.scope)

    def __deepcopy__(self, memo):
        import copy
        new = ScopeLog.__new__(ScopeLog)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, threading.Lock() if k == "lock" else copy.deepcopy(v, memo))
        return new

    def cur(self) -> str:
        return self.ws.scope_hash(self.scope)

    def top(self):
        return self.live[-1] if self.live else None

    @property
    def locked(self) -> bool:
        return self.lock.locked()

    def reconcile(self) -> None:
        e, s = self.top(), self.cur()
        if not e:
            if s != self.base:
                raise Halt("REQUIRES_REVIEW: external modification of an owned scope (empty log)")
            return
        if e["status"] == "applied":
            if s != e["post"]:
                raise Halt("REQUIRES_REVIEW: external modification of an owned scope (applied entry)")
            return
        if s == e["post_pred"]:
            e.update(status="applied", post=s, out=None, post_snap=self.ws.snapshot(self.scope))
        elif s == e["pre"]:
            self.history.append(dict(e, status="dropped"))
            self.live.pop()
        else:
            raise Halt("REQUIRES_REVIEW: partial or unexplained write")

    def compensate_top(self) -> None:
        e = self.top()
        if self.cur() != e["post"]:
            raise Halt("REQUIRES_REVIEW: state is not the top entry's post-state")
        self.ws.restore(e["pre_snap"])
        if self.cur() != e["pre"]:
            raise Halt("REQUIRES_REVIEW: compensation did not restore the pre-state")
        self.history.append(dict(e, status="compensated"))
        self.live.pop()

    def key(self, node: str, payload) -> tuple:
        return (node, json.dumps(payload, sort_keys=True, default=str))

    def run(self, node, payload, approval, fault=None, ledger=None, counter=None):
        """Returns ('elided' | 'applied', out). Lock held throughout, released on every exit."""
        if not self.lock.acquire(blocking=False):
            raise Halt("REQUIRES_REVIEW: scope lock held")
        try:
            return self._run(node, payload, approval, fault, ledger, counter)
        finally:
            self.lock.release()

    def _run(self, node, payload, approval, fault, ledger, counter):
        if node != self.owner:
            raise Halt("OWNERSHIP: scope is owned by another Mutate node")
        key = self.key(node, payload)
        self.reconcile()
        ok = (approval and approval.get("approved") and approval.get("scope") == self.scope
              and approval.get("payload_hash") == h_obj(payload))
        if not ok:
            raise Rejected("guard did not approve this payload for this scope")
        e = self.top()
        if e is None:
            need = 1
        elif e["key"] == key:
            need = 1 if (e["out"] is None and self.reconstruct == "by_call") else 0
        else:
            need = 2
        if ledger is not None:
            ledger.reserve_calls(need)          # whole write, before any state change
        try:
            while True:
                self.reconcile()
                e = self.top()
                if e and e["key"] == key:
                    if e["out"] is not None:
                        return "elided", e["out"]
                    if self.reconstruct:
                        if self.reconstruct == "by_call" and ledger is not None:
                            ledger.charge_calls(1)
                        return "elided", self.tool.output(e["post_snap"], payload)
                    raise Halt("REQUIRES_REVIEW: effect verified, result unavailable")
                if e:
                    self.compensate_top()
                    if ledger is not None:
                        ledger.charge_calls(1)
                    continue
                break
            pre, snap = self.cur(), self.ws.snapshot(self.scope)
            try:
                pred = self.tool.predict(snap, payload, self.scope)
            except ValueError as err:
                raise ToolFailed(str(err)) from None
            if not self.reconstruct and Workspace.snap_hash(pred) == pre:
                # Identity write without a reconstruction rule: the effect is present, so a dispatch
                # would break Proposition 2(a), and the result cannot be rebuilt (4 Dec 2026).
                raise Halt("REQUIRES_REVIEW: effect verified, result unavailable")
            if self.reconstruct and Workspace.snap_hash(pred) == pre:
                # Identity write: the verified state already is the predicted post-state, so the
                # effect is present and nothing is dispatched; the result is reconstructed.
                if self.reconstruct == "by_call" and ledger is not None:
                    ledger.charge_calls(1)
                out = self.tool.output(snap, payload)
                self.live.append(dict(key=key, pre=pre, pre_snap=snap, status="applied", post_pred=pre,
                                      post=pre, out=out, post_snap=snap))
                return "elided", out
            e = dict(key=key, pre=pre, pre_snap=snap, status="pending",
                     post_pred=Workspace.snap_hash(pred), out=None)
            self.live.append(e)
            if ledger is not None:
                ledger.charge_calls(1)
            if counter is not None:
                counter["calls"] += 1
                op = (self.tool.name, self.scope, h_obj(payload))     # logical operation id
                sent = counter.setdefault("sent", set())
                if op in sent and pre == e["post_pred"]:   # re-applied while its effect is present
                    counter["dups"] = counter.get("dups", 0) + 1
                sent.add(op)
            try:
                res = self.tool.apply(self.ws, self.scope, payload, fault)
            except TimeoutError:
                raise ToolFailed("timeout") from None
            if not res.get("ok"):
                raise ToolFailed(res.get("error"))
            s = self.cur()
            if s != e["post_pred"]:
                raise Halt("REQUIRES_REVIEW: acknowledged write disagrees with predicted post-state")
            e.update(status="applied", post=s, out=res["out"], post_snap=self.ws.snapshot(self.scope))
            return "applied", res["out"]
        finally:
            if ledger is not None:
                ledger.release_reservation()


def finalize(logs: dict, reason: str):
    """Reserved finalizer: full check of every scope, continuing past failures."""
    out = {}
    for name, log in logs.items():
        if log.locked:
            out[name] = "unclassifiable"
            continue
        e = log.top()
        was_pending = bool(e) and e["status"] == "pending"
        try:
            log.reconcile()
            out[name] = ("applied_result_unavailable" if log.top() is e else "dropped") if was_pending else "settled"
        except Halt:
            out[name] = "requires_review"
        except Exception:
            out[name] = "unclassifiable"
    vals = set(out.values())
    if "unclassifiable" in vals:
        status = "UNRESOLVED"
    elif "requires_review" in vals or reason == "REQUIRES_REVIEW":
        status = "REQUIRES_REVIEW"
    elif reason == "PASS" and vals - {"settled"}:
        status = "INCOMPLETE"
    else:
        status = reason
    return out, status
