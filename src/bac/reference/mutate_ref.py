"""Reference model of BAC's write handling (scope logs).

Environment: named scopes, each holding a list of entries (item, op_key).
Every entry records which logical operation wrote it, so tests audit
duplicate logical operations exactly ("was the effect of (v,k) already
present when it was applied again?").

old_run_mutate -- rules (i)-(iv) of the 30 Nov draft (kept as a regression).
ScopeLog       -- revised design (1 Dec, tightened 1 Dec rev. 2):
                  per-scope log, reconcile before admission, re-check after
                  each compensation, exclusive ownership, and an explicit
                  failure contract: an entry becomes applied only on a
                  successful acknowledgment whose observed post-state matches
                  the predicted one; any error or timeout leaves it pending.
"""
import hashlib, json, random


class Halt(Exception):
    pass


class ToolFailed(Exception):
    """Structured tool error or timeout; the entry stays pending."""


def H(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:12]


class Env:
    def __init__(self, scopes=("S",)):
        self.files = {s: [] for s in scopes}
        self.audit = []            # (op_key, effect_already_present)
        self.calls = 0

    def h(self, scope="S"):
        return H(self.files.get(scope))             # absent file hashes as None

    def snapshot(self, scope="S"):
        return json.loads(json.dumps(self.files.get(scope)))

    def present(self, key, scope="S"):
        return any(k == key for _, k in self.files[scope])


# ---------------------------------------------------------------- tools
# A tool: (apply(env, scope, arg, key, fault) -> result dict, predict(pre_snap, arg, key) -> snap)

def append_apply(env, scope, item, key, fault=None):
    env.calls += 1
    if fault == "timeout_before":
        raise TimeoutError
    env.audit.append((key, env.present(key, scope)))
    if fault in ("partial", "err_partial"):
        env.files[scope].append(("<partial>", key))
        if fault == "partial":
            raise TimeoutError
        return {"ok": False, "error": "disk full"}
    env.files[scope].append((item, key))
    if fault == "timeout_after":
        raise TimeoutError
    if fault == "err_full":
        return {"ok": False, "error": "post-write hook failed"}
    return {"ok": True, "out": {"appended": item}}


def append_predict(pre_snap, item, key):
    return pre_snap + [[item, key]]


def overwrite_apply(env, scope, arg, key, fault=None):
    """arg = (content, message). Effect: scope := [content]. Output: message."""
    env.calls += 1
    if fault == "timeout_before":
        raise TimeoutError
    content, msg = arg
    env.audit.append((key, env.files.get(scope) == [[content, "w"]] and False))
    env.files[scope] = [[content, "w"]]
    if fault == "timeout_after":
        raise TimeoutError
    return {"ok": True, "out": {"status": msg}}


def overwrite_predict(pre_snap, arg, key):
    return [[arg[0], "w"]]


import itertools
_clock = itertools.count(1700000000)


def commit_apply(env, scope, arg, key, fault=None):
    """git commit: the new commit id depends on a timestamp, so it cannot be predicted."""
    env.calls += 1
    if fault == "timeout_before":
        raise TimeoutError
    env.files[scope] = [[arg, f"commit@{next(_clock)}"]]
    if fault == "timeout_after":
        raise TimeoutError
    return {"ok": True, "out": {"commit": env.files[scope][0][1]}}


def commit_predict(pre_snap, arg, key):
    return [[arg, "commit@?"]]                     # the best a predictor can do


COMMIT = (commit_apply, commit_predict)
APPEND = (append_apply, append_predict)
OVERWRITE = (overwrite_apply, overwrite_predict)


# ---------------------------------------------------------------- old rules
class OldStore:
    def __init__(self):
        self.intents, self.receipts, self.order = {}, {}, []


def old_run_mutate(env, st, node, item, fault=None):
    key = (node, item)
    s = env.h()
    r, i = st.receipts.get(key), st.intents.get(key)
    if r and s == r["post"]:
        return r["out"]                                                     # (i)
    if i and not r and s == H(append_predict(i["pre_snap"], item, str(key))):
        st.receipts[key] = dict(post=s, out=None, pre=i["pre"], pre_snap=i["pre_snap"])
        return None                                                         # (ii)
    if i is None or s == i["pre"]:                                          # (iii)
        prev = st.receipts.get(st.order[-1]) if st.order else None
        if prev and st.order[-1] != key:
            env.files["S"] = json.loads(json.dumps(prev["pre_snap"]))      # compensate, no re-check
        st.intents[key] = dict(pre=env.h(), pre_snap=env.snapshot())
        try:
            res = append_apply(env, "S", item, str(key), fault)
        except TimeoutError:
            raise
        st.receipts[key] = dict(post=env.h(), out=res.get("out"),
                                pre=st.intents[key]["pre"], pre_snap=st.intents[key]["pre_snap"])
        st.order.append(key)
        return res.get("out")
    raise Halt("REQUIRES_REVIEW")                                           # (iv)


# ---------------------------------------------------------------- revised rules
class ScopeLog:
    """Live part holds at most one entry under exclusive ownership (W5).
    Entry: key, pre, pre_snap, post_pred, status ('pending'|'applied'), post, out.
    Lemma (constant base): at every reconciliation point either the live log is
    empty and H(E|S) == base, or it holds one applied entry with post == H(E|S)."""

    def __init__(self, env, owner, tool=APPEND, scope="S", reconstruct=None):
        self.env, self.owner, self.scope = env, owner, scope
        self.apply, self.predict = tool
        self.reconstruct = reconstruct
        self.reconstruct_calls = 1                 # ninth revision: reconstruction is a charged call
        self.live = []
        self.history = []
        self.locked = False
        self.release_on_error = True
        self.base = env.h(scope)
        self.base_snap = env.snapshot(scope)

    def cur(self):
        return self.env.h(self.scope)

    def top(self):
        return self.live[-1] if self.live else None

    def reconcile(self, full=True):
        """Seventh revision: check every scope, not only pending entries.  An empty
        live log must match the base; an applied top must match its post-state;
        a pending top is classified.  Anything else halts (A4 detection)."""
        e = self.top()
        s = self.cur()
        if not e:
            if full and s != self.base:
                raise Halt("REQUIRES_REVIEW: external modification of an owned scope (empty log)")
            return
        if e["status"] == "applied":
            if full and s != e["post"]:
                raise Halt("REQUIRES_REVIEW: external modification of an owned scope (applied entry)")
            return
        if s == e["post_pred"]:                    # checked first: covers no-op effects (pre == post_pred)
            e.update(status="applied", post=s, out=None, post_snap=self.env.snapshot(self.scope))
        elif s == e["pre"]:
            self.history.append(dict(e, status="dropped"))
            self.live.pop()
        else:
            raise Halt("REQUIRES_REVIEW: partial or unexplained write")

    def compensate_top(self):
        e = self.top()
        if self.cur() != e["post"]:
            raise Halt("REQUIRES_REVIEW: state is not the top entry's post-state")
        self.env.files[self.scope] = json.loads(json.dumps(e["pre_snap"]))
        if self.cur() != e["pre"]:
            raise Halt("REQUIRES_REVIEW: compensation did not restore pre-state")
        self.history.append(dict(e, status="compensated"))
        self.live.pop()

    def run(self, node, arg, fault=None, approval=None, budget=None, reserve_whole=True,
            check_approval=False):
        if self.locked:
            raise Halt("REQUIRES_REVIEW: scope lock held")
        self.locked = True
        try:
            result = self._run(node, arg, fault, approval, budget, reserve_whole, check_approval)
        except BaseException:
            if self.release_on_error:
                self.locked = False
            raise
        self.locked = False
        return result

    def _run(self, node, arg, fault, approval, budget, reserve_whole, check_approval):
        """Returns ('elided'|'applied', out). out None = effect verified, result unavailable.
        Sixth revision: (1) when check_approval is set, a guard approval bound to the
        exact payload hash and scope is required before any compensation or dispatch;
        (2) with a budget, all calls the write needs (compensation + dispatch) are
        reserved before any state changes."""
        if node != self.owner:
            raise Halt("OWNERSHIP: scope is owned by another Mutate node")
        key = (node, json.dumps(arg))
        self.reconcile()                            # classification only; changes no state
        if check_approval:
            ok = (approval and approval.get("approved") and approval.get("scope") == self.scope
                  and approval.get("payload_hash") == H(arg))
            if not ok:
                raise Rejected("guard did not approve this payload for this scope")
        e = self.top()
        if e and e["key"] == key:
            need = self.reconstruct_calls if (e["out"] is None and self.reconstruct) else 0
        else:
            need = 2 if e else 1
        if budget is not None and reserve_whole and not budget.reserve(need):
            raise BudgetStop(f"write needs {need} calls, {budget.calls} left")
        while True:
            self.reconcile()
            e = self.top()
            if e and e["key"] == key:
                if e["out"] is not None:
                    return "elided", e["out"]
                if self.reconstruct:
                    out = self.reconstruct(self.env.snapshot(self.scope))
                    if budget is not None:
                        budget.charge(self.reconstruct_calls)
                    return "elided", out
                raise Halt("REQUIRES_REVIEW: effect verified, result unavailable")
            if e:
                if budget is not None and not reserve_whole and not budget.reserve(1):
                    raise BudgetStop("no call left for compensation")
                self.compensate_top()
                if budget is not None:
                    budget.charge(1)
                continue
            break
        if budget is not None and not reserve_whole and not budget.reserve(1):
            raise BudgetStop("no call left for the replacement write")
        pre, snap = self.cur(), self.env.snapshot(self.scope)
        if not self.reconstruct and H(self.predict(snap, arg, str(key))) == pre:
            # Identity write without a reconstruction rule (4 Dec 2026): the effect is already
            # present, so dispatching would break Proposition 2(a), and the result cannot be
            # rebuilt; halt, as for any verified effect whose result is unavailable.
            raise Halt("REQUIRES_REVIEW: effect verified, result unavailable")
        if self.reconstruct and H(self.predict(snap, arg, str(key))) == pre:
            # Identity write (3 Dec 2026): the effect is already present, so nothing is dispatched;
            # the result is reconstructed from state (charged like any reconstruction).
            if budget is not None and self.reconstruct_calls:
                budget.charge(self.reconstruct_calls)
            out = self.reconstruct(snap)
            self.live.append(dict(key=key, pre=pre, pre_snap=snap, status="applied", post_pred=pre,
                                  post=pre, out=out, post_snap=snap))
            return "elided", out
        e = dict(key=key, pre=pre, pre_snap=snap, status="pending",
                 post_pred=H(self.predict(snap, arg, str(key))))
        self.live.append(e)
        if budget is not None:
            budget.charge(1)
        try:
            res = self.apply(self.env, self.scope, arg, str(key), fault)
        except TimeoutError:
            raise ToolFailed("timeout")             # entry stays pending
        if not res.get("ok"):
            raise ToolFailed(res.get("error"))      # entry stays pending
        s = self.cur()
        if s != e["post_pred"]:
            raise Halt("REQUIRES_REVIEW: acknowledged write disagrees with predicted post-state")
        e.update(status="applied", post=s, out=res["out"], post_snap=self.env.snapshot(self.scope))
        return "applied", res["out"]


class Rejected(Exception):
    pass


class BudgetStop(Exception):
    pass


class Budget:
    """Additive call budget with reservations: reserve() checks that n calls fit
    alongside outstanding reservations; charge() converts reserved calls to spent."""
    def __init__(self, calls):
        self.calls, self.reserved = calls, 0

    def reserve(self, n):
        if self.reserved + n > self.calls:
            return False
        self.reserved += n
        return True

    def charge(self, n):
        self.calls -= n
        self.reserved = max(0, self.reserved - n)


# ---------------------------------------------------------------- finalizer
def finalize(logs, reason="BUDGET_STOP"):
    """Reserved finalizer: no new dispatch; admitted writes have quiesced.
    Classify every pending intent, continuing past scopes that need review.
    Per-scope outcome: settled | applied_result_unavailable | dropped |
    requires_review | unclassifiable.  Run status: UNRESOLVED if any scope is
    unclassifiable, else REQUIRES_REVIEW if any scope needs review or the stop
    reason was a review halt, else the stop reason.  A PASS survives only if every
    scope is settled.  The original stop reason is preserved."""
    out = {}
    for scope, log in logs.items():
        if log.locked:
            out[scope] = "unclassifiable"          # finalizer cannot take the scope lock
            continue
        e = log.top()
        was_pending = bool(e) and e["status"] == "pending"
        try:
            log.reconcile()                        # full check: pending, applied and empty logs
            if was_pending:
                out[scope] = "applied_result_unavailable" if log.top() is e else "dropped"
            else:
                out[scope] = "settled"
        except Halt:
            out[scope] = "requires_review"
        except Exception:
            out[scope] = "unclassifiable"
    vals = set(out.values())
    if "unclassifiable" in vals:
        status = "UNRESOLVED"
    elif "requires_review" in vals or reason == "REQUIRES_REVIEW":
        status = "REQUIRES_REVIEW"
    elif reason == "PASS" and vals - {"settled"}:
        status = "INCOMPLETE"                      # a pass stands only if every scope is settled
    else:
        status = reason
    return out, status


def controller(steps, logs, halted_scope_hint=None):
    """Outer controller: runs steps in order; every stop (pass, budget stop,
    review halt, rejection, tool failure) goes through the finalizer exactly once."""
    calls = {"finalize": 0}
    reason = "PASS"
    try:
        for step in steps:
            step()
    except Halt:
        reason = "REQUIRES_REVIEW"
    except BudgetStop:
        reason = "BUDGET_STOP"
    except Rejected:
        reason = "REJECTED"
    except ToolFailed:
        reason = "INCOMPLETE"
    calls["finalize"] += 1
    out, status = finalize(logs, reason)
    return dict(stop_reason=reason, status=status, scopes=out, finalize_calls=calls["finalize"])


# ---------------------------------------------------------------- tests
def dup_count(env):
    return sum(1 for _, was in env.audit if was)


def test_old_trace_fails():
    env, st = Env(), OldStore()
    try:
        old_run_mutate(env, st, "v", "x", fault="timeout_after")
    except TimeoutError:
        pass
    old_run_mutate(env, st, "v", "y")
    env.files["S"] = []                    # another BAC node clears the file
    old_run_mutate(env, st, "v", "x")
    items = [i for i, _ in env.files["S"]]
    assert items == ["x", "x"] and dup_count(env) == 1, items
    return items


def test_new_foreign_writer_halts():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "x")
    try:
        log.run("w", "clear")
    except Halt as h:
        assert "OWNERSHIP" in str(h)
        return
    raise AssertionError


def test_new_x_y_x():
    env = Env(); log = ScopeLog(env, "v")
    try:
        log.run("v", "x", fault="timeout_after")
    except ToolFailed:
        pass
    log.run("v", "y")
    assert [i for i, _ in env.files["S"]] == ["y"]
    log.run("v", "x")
    assert [i for i, _ in env.files["S"]] == ["x"] and dup_count(env) == 0


def test_partial_timeout_halts():
    env = Env(); log = ScopeLog(env, "v")
    try:
        log.run("v", "x", fault="partial")
    except ToolFailed:
        pass
    try:
        log.run("v", "x")
    except Halt as h:
        assert "REQUIRES_REVIEW" in str(h)
        return
    raise AssertionError


def test_structured_error_after_partial_write_not_applied():
    env = Env(); log = ScopeLog(env, "v")
    try:
        log.run("v", "x", fault="err_partial")
    except ToolFailed:
        pass
    assert log.top()["status"] == "pending"          # not recorded as applied
    try:
        log.run("v", "x")
    except Halt as h:
        assert "partial" in str(h)
        return
    raise AssertionError


def test_structured_error_after_full_write_reconciled():
    env = Env(); log = ScopeLog(env, "v")
    try:
        log.run("v", "x", fault="err_full")
    except ToolFailed:
        pass
    assert log.top()["status"] == "pending"
    try:
        log.run("v", "x")
    except Halt as h:                                  # verified, but no result to hand on
        assert "result unavailable" in str(h)
    assert dup_count(env) == 0 and env.calls == 1


def test_noop_timeout_not_repeated():
    """Overwrite with the content already present. pre == predicted post, so the
    effect is (trivially) present: with reconstruction declared nothing is
    dispatched at all (identity write, 3 Dec 2026); without it the call is made
    once, times out, and is not repeated."""
    env = Env(); env.files["S"] = [["hello", "w"]]
    log = ScopeLog(env, "v", tool=OVERWRITE, reconstruct=lambda snap: {"status": "reconstructed"})
    kind, out = log.run("v", ["hello", "ok"], fault="timeout_before")
    assert kind == "elided" and env.calls == 0 and out == {"status": "reconstructed"}
    env = Env(); env.files["S"] = [["hello", "w"]]
    log = ScopeLog(env, "v", tool=OVERWRITE)
    try:
        log.run("v", ["hello", "ok"], fault="timeout_before")
        assert False, "an identity write without reconstruction must halt, not dispatch"
    except Halt as h:
        assert "result unavailable" in str(h)
    assert env.calls == 0


def test_timeout_after_apply_result_unavailable():
    env = Env(); log = ScopeLog(env, "v")
    try:
        log.run("v", "x", fault="timeout_after")
    except ToolFailed:
        pass
    try:
        log.run("v", "x")
    except Halt as h:
        assert "result unavailable" in str(h)
    assert dup_count(env) == 0


def test_random(n_runs=20000, seed=7):
    rng = random.Random(seed)
    halts = 0
    faults = [None, None, None, None, "timeout_before", "timeout_after",
              "partial", "err_partial", "err_full"]
    for _ in range(n_runs):
        env = Env(); log = ScopeLog(env, "v", reconstruct=lambda snap: {"reconstructed": True})
        for _ in range(rng.randint(1, 12)):
            try:
                log.run("v", rng.choice("xyz"), rng.choice(faults))
            except ToolFailed:
                pass
            except Halt:
                halts += 1
                break
            try:
                log.reconcile()
            except Halt:
                halts += 1
                break
            e = log.top()
            assert env.h() == (e["post"] if e else log.base)       # constant-base lemma
            assert {k for _, k in env.files["S"]} == ({str(e["key"])} if e else set())
        assert dup_count(env) == 0, env.audit
    return halts


def test_finalizer_two_pending_scopes():
    env = Env(scopes=("foo", "bar"))
    lf, lb = ScopeLog(env, "v", scope="foo"), ScopeLog(env, "u", scope="bar")
    for log, node, f in ((lf, "v", "timeout_after"), (lb, "u", "partial")):
        try:
            log.run(node, "x", fault=f)
        except ToolFailed:
            pass
    out, status = finalize({"foo": lf, "bar": lb})
    assert out == {"foo": "applied_result_unavailable", "bar": "requires_review"}
    assert status == "REQUIRES_REVIEW"
    return dict(out, run=status)


def test_finalizer_unclassifiable_scope():
    env = Env(scopes=("foo", "bar"))
    lf, lb = ScopeLog(env, "v", scope="foo"), ScopeLog(env, "u", scope="bar")
    for log, node, f in ((lf, "v", "partial"), (lb, "u", "timeout_after")):
        try:
            log.run(node, "x", fault=f)
        except ToolFailed:
            pass
    env.files["bar"] = object()                    # scope can no longer be read or hashed (I/O error)
    out, status = finalize({"foo": lf, "bar": lb})
    assert out == {"foo": "requires_review", "bar": "unclassifiable"} and status == "UNRESOLVED"
    return dict(out, run=status)


def approval_for(arg, scope="S", approved=True):
    return {"approved": approved, "payload_hash": H(arg), "scope": scope}


def test_rejected_replacement_changes_nothing():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "p1", approval=approval_for("p1"), check_approval=True)
    before, calls = env.snapshot(), env.calls
    try:
        log.run("v", "p2", approval=approval_for("p2", approved=False), check_approval=True)
    except Rejected:
        pass
    assert env.snapshot() == before and env.calls == calls and log.top()["key"] == ("v", json.dumps("p1"))
    return {"compensations": 0, "new writes": 0, "file": "still p1"}


def test_unchecked_rejection_rolls_back():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "p1")
    log.run("v", "p2")                           # fifth-revision path: guard verdict not checked
    assert [i for i, _ in env.files["S"]] == ["p2"]
    return {"file": "p1 undone, rejected p2 written"}


def test_replacement_reserves_both_calls():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "p1")
    b = Budget(calls=1); before = env.snapshot()
    try:
        log.run("v", "p2", budget=b)
    except BudgetStop as e:
        assert "needs 2 calls" in str(e)
    assert env.snapshot() == before and b.calls == 1
    return {"state": "unchanged (p1 kept)", "calls left": b.calls}


def test_separate_admission_leaves_rollback():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "p1")
    b = Budget(calls=1)
    try:
        log.run("v", "p2", budget=b, reserve_whole=False)
    except BudgetStop:
        pass
    assert env.files["S"] == [] and b.calls == 0
    return {"state": "rolled back to empty, replacement refused"}


def test_direct_halt_routes_through_finalizer():
    env = Env(scopes=("A", "B"))
    la, lb = ScopeLog(env, "va", scope="A"), ScopeLog(env, "vb", scope="B")
    def b_timeout():
        try:
            lb.run("vb", "y", fault="timeout_after")
        except ToolFailed:
            pass
    def a_partial():
        try:
            la.run("va", "x", fault="partial")
        except ToolFailed:
            pass
    r = controller([b_timeout, a_partial, lambda: la.run("va", "x")], {"A": la, "B": lb})
    assert r["stop_reason"] == "REQUIRES_REVIEW" and r["finalize_calls"] == 1
    assert r["scopes"] == {"A": "requires_review", "B": "applied_result_unavailable"}
    assert r["status"] == "REQUIRES_REVIEW"
    return r


def test_pass_survives_only_if_settled():
    env = Env(scopes=("A",)); la = ScopeLog(env, "va", scope="A")
    r1 = controller([lambda: la.run("va", "x")], {"A": la})
    assert r1["status"] == "PASS"
    env2 = Env(scopes=("A",)); lb = ScopeLog(env2, "va", scope="A")
    def pending():
        try:
            lb.run("va", "x", fault="timeout_after")
        except ToolFailed:
            pass
    r2 = controller([pending], {"A": lb})
    assert r2["stop_reason"] == "PASS" and r2["status"] == "INCOMPLETE"
    return {"settled run": r1["status"], "run ending with a pending write": r2["status"]}


def test_approval_excludes_itself():
    env = Env(); log = ScopeLog(env, "v")
    good = approval_for("p1")                       # bound to H(payload), payload = In_w minus approval
    log.run("v", "p1", approval=good, check_approval=True)
    circular = {"approved": True, "scope": "S"}
    circular["payload_hash"] = H(["p2", circular.copy()])   # literal reading: hash over (payload, approval)
    try:
        log.run("v", "p2", approval=circular, check_approval=True)
    except Rejected:
        return {"payload-bound approval": "accepted", "hash including the approval": "rejected"}
    raise AssertionError


def test_external_write_on_applied_scope_halts():
    env = Env(); log = ScopeLog(env, "v")
    log.run("v", "x")
    env.files["S"].append(["intruder", "ext"])      # external write between rounds
    try:
        log.reconcile()
    except Halt as h:
        assert "external modification" in str(h)
        return {"detected": "halt at reconciliation"}
    raise AssertionError


def halt_then_finalize(release_on_error):
    env = Env(); log = ScopeLog(env, "v"); log.release_on_error = release_on_error
    try:
        log.run("v", "x", fault="partial")
    except ToolFailed:
        pass
    try:
        log.run("v", "x")                           # halts inside the write procedure
    except Halt:
        pass
    return finalize({"S": log}, "REQUIRES_REVIEW")


def test_lock_released_on_halt():
    out, status = halt_then_finalize(True)
    assert out == {"S": "requires_review"} and status == "REQUIRES_REVIEW"
    return {"scope": out["S"], "run": status}


def test_lock_leak_blocks_finalizer():
    out, status = halt_then_finalize(False)
    assert out == {"S": "unclassifiable"} and status == "UNRESOLVED"
    return {"scope": out["S"], "run": status}


def reconstruct_case(calls_left, legacy):
    env = Env(); log = ScopeLog(env, "v", reconstruct=lambda snap: {"reconstructed": True})
    if legacy:
        log.reconstruct_calls = 0                  # eighth revision: n = 0, never charged
    try:
        log.run("v", "x", fault="timeout_after")
    except ToolFailed:
        pass
    b = Budget(calls=calls_left)
    try:
        kind, out = log.run("v", "x", budget=b)
        return kind, b.calls
    except BudgetStop as e:
        return "budget_stop", b.calls


def test_reconstruction_reserved_and_charged():
    assert reconstruct_case(1, legacy=False) == ("elided", 0)
    assert reconstruct_case(0, legacy=False) == ("budget_stop", 0)
    return {"1 call left": "reconstructed, charged 1", "0 calls left": "BUDGET_STOP before the call"}


def test_eighth_revision_reconstruction_uncharged():
    kind, left = reconstruct_case(0, legacy=True)
    assert kind == "elided" and left == 0          # a reconstruction call ran with no budget left
    return {"0 calls left": "reconstruction call made, ledger unchanged (defect reproduced)"}


def test_git_commit_timeout_cannot_be_classified():
    env = Env(); log = ScopeLog(env, "v", tool=COMMIT)
    try:
        log.run("v", "msg", fault="timeout_after")
    except ToolFailed:
        pass
    try:
        log.reconcile()
    except Halt as h:
        assert "partial or unexplained" in str(h)
        return {"git commit lost ack": "post-state matches neither prediction nor pre-state: REQUIRES_REVIEW"}
    raise AssertionError


TESTS = [
    ("old rules, reviewed trace", test_old_trace_fails),
    ("foreign writer on owned scope halts", test_new_foreign_writer_halts),
    ("allowed sequence x -> y -> x", test_new_x_y_x),
    ("partial write then timeout halts", test_partial_timeout_halts),
    ("structured error after partial write stays pending, then halts", test_structured_error_after_partial_write_not_applied),
    ("structured error after full write reconciled, not repeated", test_structured_error_after_full_write_reconciled),
    ("no-op write timed out: not repeated", test_noop_timeout_not_repeated),
    ("ack lost after full write: verified, result unavailable", test_timeout_after_apply_result_unavailable),
    ("finalizer at budget stop: one applied, one partial scope", test_finalizer_two_pending_scopes),
    ("finalizer with an unclassifiable scope", test_finalizer_unclassifiable_scope),
    ("rejected replacement: no compensation, no new write", test_rejected_replacement_changes_nothing),
    ("fifth-revision path writes the rejected payload", test_unchecked_rejection_rolls_back),
    ("one call left, replacement needs two: nothing changes", test_replacement_reserves_both_calls),
    ("separate admission: compensation runs, replacement refused", test_separate_admission_leaves_rollback),
    ("direct review halt with another scope pending: finalizer once", test_direct_halt_routes_through_finalizer),
    ("a pass survives finalization only if every scope is settled", test_pass_survives_only_if_settled),
    ("approval bound to the payload, excluding the approval itself", test_approval_excludes_itself),
    ("external write on an applied scope between rounds halts", test_external_write_on_applied_scope_halts),
    ("halt inside the write procedure, then finalization of that scope", test_lock_released_on_halt),
    ("lock not released on error: finalizer cannot classify the scope", test_lock_leak_blocks_finalizer),
    ("reconstruction by a call is reserved and charged", test_reconstruction_reserved_and_charged),
    ("eighth-revision rule makes an uncharged reconstruction call", test_eighth_revision_reconstruction_uncharged),
    ("git commit with a lost acknowledgment cannot be classified", test_git_commit_timeout_cannot_be_classified),
]

if __name__ == "__main__":
    for name, t in TESTS:
        r = t()
        print(f"PASS  {name}" + (f"  -> {r}" if r else ""))
    h = test_random()
    print(f"PASS  20,000 random fault traces: 0 duplicates ({h} review halts)")
