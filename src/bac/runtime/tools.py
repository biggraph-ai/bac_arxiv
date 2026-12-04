"""Write tools inside A1: each predicts its post-state from (pre-state, payload).

apply() performs the effect and returns {"ok": True, "out": ...} or
{"ok": False, "error": ...}; it raises TimeoutError for a timeout. A fault
kind may be passed to simulate failures at the tool boundary:

  timeout_before  no effect, then timeout
  timeout_after   full effect, then timeout (lost acknowledgment)
  partial         part of the effect, then timeout
  err_full        full effect, then a structured error
  err_partial     part of the effect, then a structured error
  transient       no effect, structured transient error (retryable)
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

PREDICTABLE = ("overwrite", "create", "delete", "rename", "git_apply")


def _text(x) -> bytes:
    return x.encode() if isinstance(x, str) else bytes(x)


def _overwrite_payload(payload):
    if isinstance(payload, (list, tuple)) and len(payload) == 2:
        return _text(payload[0]), payload[1]              # (content, message)
    if isinstance(payload, dict):
        return _text(payload["content"]), payload.get("message", "written")
    return _text(payload), "written"


class Tool:
    name = "tool"

    def predict(self, pre: dict, payload, scope) -> dict:
        raise NotImplementedError

    def output(self, post: dict, payload):
        """The output a successful call returns; also used for reconstruction from state."""
        return {"status": "ok"}

    def apply(self, ws, scope, payload, fault=None) -> dict:
        pre = ws.snapshot(scope)
        post = self.predict(pre, payload, scope)
        if fault == "transient":
            return {"ok": False, "error": "transient"}
        if fault == "timeout_before":
            raise TimeoutError
        if fault in ("partial", "err_partial"):
            for p, b in post.items():
                if b != pre.get(p):
                    ws.write(p, (b or b"")[: max(1, len(b or b"") // 2)] + b"\0<partial>")
                    break
            if fault == "partial":
                raise TimeoutError
            return {"ok": False, "error": "disk full"}
        ws.restore(post)
        if fault == "timeout_after":
            raise TimeoutError
        if fault == "err_full":
            return {"ok": False, "error": "post-write hook failed"}
        return {"ok": True, "out": self.output(post, payload)}


class Overwrite(Tool):
    name = "overwrite"

    def predict(self, pre, payload, scope):
        content, _ = _overwrite_payload(payload)
        return {scope[0]: content}

    def output(self, post, payload):
        if isinstance(payload, (list, tuple)) and len(payload) == 2:
            return {"status": payload[1]}
        return {"status": "written"}


class Create(Overwrite):
    name = "create"

    def apply(self, ws, scope, payload, fault=None):
        if ws.read(scope[0]) is not None:
            return {"ok": False, "error": f"{scope[0]} already exists"}
        return super().apply(ws, scope, payload, fault)


class Delete(Tool):
    name = "delete"

    def predict(self, pre, payload, scope):
        return {p: None for p in scope}


class Rename(Tool):
    """Scope (src, dst): dst gets src's bytes, src disappears."""
    name = "rename"

    def predict(self, pre, payload, scope):
        src, dst = scope
        return {src: None, dst: pre.get(src)}


class GitApply(Tool):
    """Payload is a unified diff touching only the scope's files."""
    name = "git_apply"

    def predict(self, pre, payload, scope):
        with tempfile.TemporaryDirectory() as d:
            for p, b in pre.items():
                if b is not None:
                    q = Path(d) / p
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(b)
            from .scoring import GIT, GIT_ENV
            r = subprocess.run(GIT + ["apply", "--binary", "-"], cwd=d, input=_text(payload),
                               capture_output=True, env=GIT_ENV)
            if r.returncode != 0:
                raise ValueError("patch does not apply: " + r.stderr.decode(errors="replace").strip())
            return {p: ((Path(d) / p).read_bytes() if (Path(d) / p).is_file() else None) for p in scope}

    def apply(self, ws, scope, payload, fault=None):
        try:
            self.predict(ws.snapshot(scope), payload, scope)
        except ValueError as e:
            return {"ok": False, "error": str(e), "payload_wrong": True}
        return super().apply(ws, scope, payload, fault)


TOOLS = {t.name: t for t in (Overwrite(), Create(), Delete(), Rename(), GitApply())}
