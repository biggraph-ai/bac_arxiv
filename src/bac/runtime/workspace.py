"""A real directory with content-addressed snapshots and copy-on-write views.

A *scope* is a tuple of relative file paths. Its hash covers every path,
including absent files, so creating, deleting and renaming are all visible.
Snapshots are dicts {path: bytes | None} stored by hash, so a pinned version
can always be materialized again.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

IGNORED = ("__pycache__/*", "*/__pycache__/*", "build/*", ".pytest_cache/*", "*.pyc", ".env", ".git/*")


def h_bytes(b: bytes | None) -> str | None:
    return None if b is None else hashlib.sha256(b).hexdigest()


def h_obj(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def ignored(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in IGNORED)


class Workspace:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs: dict[str, bytes] = {}

    # ---- files
    def read(self, path: str) -> bytes | None:
        p = self.root / path
        return p.read_bytes() if p.is_file() else None

    def write(self, path: str, data: bytes | None) -> None:
        p = self.root / path
        if data is None:
            if p.exists():
                p.unlink()
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def files(self) -> list[str]:
        out = []
        for dirpath, dirs, names in os.walk(self.root):
            dirs[:] = [d for d in dirs if d != ".git"]
            for n in names:
                out.append((Path(dirpath) / n).relative_to(self.root).as_posix())   # '/' on every OS
        return sorted(out)

    # ---- scopes and snapshots
    def scope_hash(self, scope: tuple[str, ...]) -> str:
        return h_obj([(p, h_bytes(self.read(p))) for p in sorted(scope)])

    def snapshot(self, scope) -> dict[str, bytes | None]:
        return {p: self.read(p) for p in sorted(scope)}

    @staticmethod
    def snap_hash(snap: dict[str, bytes | None]) -> str:
        return h_obj([(p, h_bytes(b)) for p, b in sorted(snap.items())])

    def restore(self, snap: dict[str, bytes | None]) -> None:
        for p, b in snap.items():
            self.write(p, b)

    def tree_snapshot(self) -> dict[str, bytes]:
        return {p: self.read(p) for p in self.files()}

    # ---- copy-on-write views
    def view(self, files: dict[str, bytes | None]) -> "View":
        return View(files)


class View:
    """A throwaway directory holding exactly the given file versions.
    Tools may write into it (caches, build outputs); everything is discarded."""

    def __init__(self, files: dict[str, bytes | None]):
        self.files = files
        self.dir: Path | None = None

    def __enter__(self) -> Path:
        self.dir = Path(tempfile.mkdtemp(prefix="bac-view-"))
        for p, b in self.files.items():
            if b is not None:
                q = self.dir / p
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(b)
        return self.dir

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
