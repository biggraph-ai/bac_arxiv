"""Exceptions shared by the runtime."""


class Halt(Exception):
    """REQUIRES_REVIEW: a state the scope log cannot explain, or an ownership violation."""


class ToolFailed(Exception):
    """A tool error or timeout. The write entry stays pending; the next reconciliation resolves it."""


class Rejected(Exception):
    """The gating guard did not approve this payload for this scope."""


class BudgetStop(Exception):
    """Admission failed: the next node does not fit the ledger or the deadline."""


class Unrepairable(Exception):
    """A non-retryable cause whose repair locus is empty."""


class NodeFailed(Exception):
    """Raised by a binding: kind is a failure class ('timeout', 'transient', 'malformed'
    are retryable; anything else is not). tokens and latency report what was spent."""

    def __init__(self, kind: str, tokens: float = 0, latency: float = 0.0, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind, self.tokens, self.latency, self.detail = kind, tokens, latency, detail
