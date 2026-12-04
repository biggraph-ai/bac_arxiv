"""Fault injection at the tool boundary (Section 7.4, Table 3).

A FaultPlan answers "which fault, if any, hits this call?". Two keyings:
  by_node:   {node_id: [fault, fault, ...]}, consumed one per attempt (used by
             scenarios and by differential tests against the reference models);
  by_call:   {(tool_type, k): fault}, the k-th call of a tool type (used by the
             benchmark schedules, so a schedule is independent of node names).
A rate-based plan draws faults from a seeded RNG with total probability p per
call, split equally across the fault types that apply to the call's tool type.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

APPLICABLE = {
    "write": ("timeout_before", "timeout_after", "partial"),
    "read": ("timeout_before", "malformed", "transient"),
    "llm": ("timeout_before", "malformed"),
}
NODE_FAULT = {"timeout_before": "timeout", "malformed": "malformed", "transient": "transient"}


@dataclass
class FaultPlan:
    by_node: dict = field(default_factory=dict)
    by_call: dict = field(default_factory=dict)
    p: float = 0.0
    seed: int = 0
    torn: bool = True          # draw torn (partial) writes at rate p; False leaves them out
    counts: dict = field(default_factory=dict)
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.by_node = {k: list(v) for k, v in self.by_node.items()}
        self.rng = random.Random(self.seed)

    def draw(self, node_id: str, tool_type: str):
        """tool_type: 'write' | 'read' | 'llm' | 'pure' | 'guard'."""
        k = self.counts.get(tool_type, 0) + 1
        self.counts[tool_type] = k
        fault = None
        q = self.by_node.get(node_id)            # exact node: a repaired copy (u') is a new node
        if q:
            fault = q.pop(0)
        elif (tool_type, k) in self.by_call:
            fault = self.by_call[(tool_type, k)]
        elif self.p and tool_type in APPLICABLE and self.rng.random() < self.p:
            kinds = APPLICABLE[tool_type]
            if not self.torn:
                kinds = tuple(k for k in kinds if k != "partial")
            fault = self.rng.choice(kinds)
        if fault:
            self.log.append((tool_type, k, node_id, fault))
        return fault
