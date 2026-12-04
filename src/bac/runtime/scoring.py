"""The scored patch (Section 7.1): built from snapshots, never from the live checkout.

The patch is `git diff --binary` of every owned scope's recorded post-state
snapshot (its base, if the log is empty) against the task-start tree, new and
deleted files included. Applying it to a fresh copy of the base must reproduce
those snapshots; if it does not, the run is scored PATCH_MISMATCH.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import os
import time

# The scorer must not depend on the user's Git configuration: Git for Windows
# defaults to core.autocrlf=true, which rewrites line endings and breaks the
# round-trip check. Run Git with fixed settings and without global/system config.
GIT = ["git", "-c", "user.name=bac", "-c", "user.email=bac@localhost", "-c", "commit.gpgsign=false",
       "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "core.safecrlf=false",
       "-c", f"core.attributesFile={os.devnull}", "-c", "core.fileMode=false"]
GIT_ENV = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT="0")


def _materialize(d: Path, tree: dict) -> None:
    for p, b in tree.items():
        if b is not None:
            q = d / p
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(b)


# On Windows, antivirus and indexers briefly lock files that git has just written
# ("Permission denied", "unable to write", "index.lock"). Those are retried with
# backoff; any other git failure is raised at once.
_TRANSIENT = ("permission denied", "unable to write", "failed to insert", "index.lock",
              "unable to create", "resource busy", "device or resource busy")


def _run_git(d, args, data=None, attempts=6):
    for i in range(attempts):
        r = subprocess.run(GIT + list(args), cwd=d, input=data, capture_output=True, env=GIT_ENV)
        err = r.stderr.decode(errors="replace")
        if r.returncode == 0 or i == attempts - 1 or not any(t in err.lower() for t in _TRANSIENT):
            return r
        lock = Path(d) / ".git" / "index.lock"
        if lock.exists():
            try:
                lock.unlink()
            except OSError:
                pass
        time.sleep(0.25 * 2 ** i)
    return r


def _git(d, *args, data=None):
    r = _run_git(d, args, data)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace')}")
    return r.stdout


def owned_posts(rt) -> dict:
    out = {}
    for log in rt.logs.values():
        top = log.top()
        snap = top["post_snap"] if (top and top["status"] == "applied") else log.base_snap
        out.update(snap)
    return out


def scored_patch(rt, binary: bool = True):
    """Returns (patch bytes, scored tree dict or None on PATCH_MISMATCH)."""
    posts = owned_posts(rt)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as a, \
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as b:
        a, b = Path(a), Path(b)
        for d in (a, b):
            _materialize(d, rt.start_tree)
            _git(d, "init", "-q")
            _git(d, "add", "-A")
            _git(d, "commit", "-q", "--allow-empty", "-m", "base")
        for p, data in posts.items():
            q = a / p
            if data is None:
                if q.exists():
                    q.unlink()
            else:
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(data)
        _git(a, "add", "-A")
        patch = _git(a, "diff", "--cached", "HEAD", *(["--binary"] if binary else []))
        if patch.strip():
            r = _run_git(b, ["apply", "--binary", "-"], patch)
            if r.returncode != 0:
                return patch, None
        tree = {}
        for q in b.rglob("*"):
            if q.is_file() and ".git" not in q.relative_to(b).parts:
                tree[q.relative_to(b).as_posix()] = q.read_bytes()
        for p, data in posts.items():
            if tree.get(p) != data:
                return patch, None
        return patch, tree
