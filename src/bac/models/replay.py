"""Content-addressed record/replay of model calls.

mode="record": serve from the cache when present, otherwise call the model and
store the completion. mode="replay": cache only; a miss is an error. mode="live":
always call, never store. A cached completion keeps its recorded token usage,
so a replayed call is charged exactly what the original cost. This is how the
primary matched comparison gives BAC and B3m the same frozen repair artifact.

`sample` distinguishes repeated draws of the same prompt (for example, B3m
re-running a stochastic node); the default 0 makes identical prompts identical.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .base import Completion, Model, ModelError


class ReplayCache(Model):
    def __init__(self, model: Model | None, cache_dir, mode: str = "record", name: str | None = None):
        """name: the model name used in cache keys; required when replaying without a model."""
        self.model, self.dir, self.mode = model, Path(cache_dir), mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name or (model.name if model else None)
        if self.name is None:
            raise ValueError("ReplayCache needs a model or a name")
        self.hits = self.misses = 0

    def input_bound(self, instructions, prompt):
        return self.model.input_bound(instructions, prompt) if self.model else super().input_bound(instructions, prompt)

    def key(self, instructions, prompt, max_output_tokens, sample=0, **params) -> str:
        blob = json.dumps({"model": self.name, "instructions": instructions, "prompt": prompt,
                           "max_output_tokens": max_output_tokens, "sample": sample, "params": params},
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, instructions, prompt, max_output_tokens=4000, sample=0, **params) -> Completion:
        k = self.key(instructions, prompt, max_output_tokens, sample, **params)
        path = self.dir / k[:2] / f"{k}.json"
        if self.mode != "live" and path.is_file():
            self.hits += 1
            d = json.loads(path.read_text(encoding="utf-8"))
            return Completion(d["text"], d["input_tokens"], d["output_tokens"], d["model"], d["latency"], cached=True)
        if self.mode == "replay":
            raise ModelError(f"replay cache miss {k[:12]}")
        self.misses += 1
        c = self.model.complete(instructions, prompt, max_output_tokens, **params)
        if self.mode == "record":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": c.text, "input_tokens": c.input_tokens,
                                        "output_tokens": c.output_tokens, "model": c.model,
                                        "latency": c.latency}))
        return c
