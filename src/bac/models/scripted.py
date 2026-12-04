"""A deterministic stand-in for an LLM, for pipeline tests and the pilot.

The scripted model answers coding prompts produced by bac.agents: it knows each
task's gold files and, depending on a seed, the attempt number (how many error
reports the prompt contains) and a per-file difficulty, returns the original
file (no fix), a syntax error, an almost-correct file, or the gold file. Usage
is reported from the prompt and answer sizes. It never stands in for a real
model in any reported result.
"""
from __future__ import annotations

import hashlib
import random
import re

from .base import Completion, Model

FILE_RE = re.compile(r"^### FILE (?P<path>\S+) \(edit this file\)$", re.M)


class ScriptedModel(Model):
    def __init__(self, gold: dict, seed: int = 0, skill: float = 0.6, name: str = "scripted"):
        """gold: {task_id: {path: gold content}}; skill: chance a given attempt is correct."""
        self.gold, self.seed, self.skill, self.name = gold, seed, skill, name

    def input_bound(self, instructions, prompt):
        return len(prompt.encode()) // 4 + 50          # exactly what complete() reports

    def complete(self, instructions, prompt, max_output_tokens=4000, sample=0, **params) -> Completion:
        task = re.search(r"^TASK (\S+)$", prompt, re.M).group(1)
        if "### PLAN REQUEST" in prompt:
            return self._plan(task, prompt, sample)
        path = FILE_RE.search(prompt).group("path")
        attempt = prompt.count("### ERROR REPORT")
        h = hashlib.sha256(f"{self.seed}|{task}|{path}|{attempt}|{sample}".encode()).hexdigest()
        rng = random.Random(int(h[:16], 16))
        gold = self.gold[task].get(path)
        if gold is None:                                          # a correct file: keep it
            gold = re.search(r"### FILE " + re.escape(path) + r" \(edit this file\)\n```python\n(.*?)```",
                             prompt, re.S).group(1)
        p_ok = 1 - (1 - self.skill) ** (attempt + 1)
        r = rng.random()
        if r < p_ok:
            body = gold
        elif r < p_ok + (1 - p_ok) * 0.25:
            body = gold.replace("def ", "def def ", 1)              # syntax error
        else:
            current = re.search(r"### FILE " + re.escape(path) + r" \(edit this file\)\n```python\n(.*?)```",
                                prompt, re.S)
            body = current.group(1) if current else gold         # unchanged: the bug remains
        text = f"```python\n{body}```"
        return Completion(text, len(prompt.encode()) // 4 + 50, len(text.encode()) // 4 + 20, self.name,
                          latency=1.0 + rng.random())

    def _plan(self, task, prompt, sample):
        """Names the gold files; with probability 1 - skill per file it misses one."""
        attempt = prompt.count("### ERROR REPORT")
        h = hashlib.sha256(f"{self.seed}|{task}|plan|{attempt}|{sample}".encode()).hexdigest()
        rng = random.Random(int(h[:16], 16))
        files = [f for f in sorted(self.gold[task]) if rng.random() < max(self.skill, 0.5)] or sorted(self.gold[task])[:1]
        text = "\n".join(f"EDIT {f}" for f in files) + "\nFix the bug described in the issue."
        return Completion(text, len(prompt.encode()) // 4 + 50, len(text.encode()) // 4 + 20, self.name,
                          latency=1.0 + rng.random())
