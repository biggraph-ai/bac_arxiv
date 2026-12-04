"""Budget ledger and admission control (Section 4, Propositions 1a-1c).

Additive dimensions (tokens, tool calls) are admitted by the test
    U + c_max(v) + c_term <= beta
and latency by deadline: a node may start at t only if t + omega_d + c_lat(v) <= D,
with D = B_lat - (omega_d + c_term_lat + q + omega_w). A write reserves every
call it needs (compensation plus dispatch) before it changes state.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .errors import BudgetStop

INF = math.inf


class RealClock:
    def now(self) -> float:
        return time.monotonic()

    def advance(self, seconds: float) -> None:
        pass


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@dataclass
class Cost:
    tokens: float = 0
    calls: float = 0
    latency: float = 0.0
    input_tokens: float | None = None    # LLM nodes: the prompt's part of `tokens` (charged on an injected fault)


@dataclass
class Ledger:
    tokens: float = INF
    calls: float = INF
    latency: float = INF
    reserve: Cost = field(default_factory=Cost)           # c_term: verification and finalizer
    omega_d: float = 0.0
    omega_w: float = 0.0
    q: float = 0.0
    clock: object = field(default_factory=RealClock)
    used_tokens: float = 0
    used_calls: float = 0
    reserved_calls: float = 0

    def __post_init__(self):
        self.t0 = self.clock.now()
        self.deadline = self.t0 + self.latency - (self.omega_d + self.reserve.latency + self.q + self.omega_w)
        if self.reserve.tokens > self.tokens or self.reserve.calls > self.calls or self.deadline < self.t0:
            raise BudgetStop("the verification reserve does not fit the budget; the run cannot start")

    def admit(self, c: Cost) -> None:
        if self.used_tokens + c.tokens + self.reserve.tokens > self.tokens:
            raise BudgetStop(f"tokens: {self.used_tokens:g} used + {c.tokens:g} + reserve > {self.tokens:g}")
        if self.used_calls + self.reserved_calls + c.calls + self.reserve.calls > self.calls:
            raise BudgetStop(f"calls: {self.used_calls:g} used + {c.calls:g} + reserve > {self.calls:g}")
        if self.clock.now() + self.omega_d + c.latency > self.deadline:
            raise BudgetStop("deadline: the node cannot finish before D")

    def remaining_tokens(self) -> float:
        """Tokens a new node may still be admitted with (the reserve excluded)."""
        return self.tokens - self.used_tokens - self.reserve.tokens

    def charge(self, c: Cost) -> None:
        self.used_tokens += c.tokens
        self.used_calls += c.calls

    # ---- whole-write reservations (Section 5.2 step 3)
    def reserve_calls(self, n: int) -> None:
        if self.used_calls + self.reserved_calls + n + self.reserve.calls > self.calls:
            raise BudgetStop(f"write needs {n} calls; {self.calls - self.used_calls - self.reserve.calls:g} left")
        self.reserved_calls += n

    def charge_calls(self, n: int) -> None:
        self.used_calls += n
        self.reserved_calls = max(0, self.reserved_calls - n)

    def release_reservation(self) -> None:
        self.reserved_calls = 0

    def spend_reserve(self, c: Cost) -> None:
        """The finalizer and V_term are paid from the reserve, never beyond it."""
        assert c.tokens <= self.reserve.tokens and c.calls <= self.reserve.calls
        self.charge(c)
