from __future__ import annotations

from dataclasses import dataclass


class ModelError(Exception):
    """A model call failed with a structured error (retryable if transient)."""

    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class ModelTimeout(ModelError):
    def __init__(self, message: str = "timeout"):
        super().__init__(message, transient=True)


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency: float = 0.0
    cached: bool = False

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Model:
    name = "model"

    def complete(self, instructions: str, prompt: str, max_output_tokens: int = 4000,
                 **params) -> Completion:
        raise NotImplementedError

    def input_bound(self, instructions: str, prompt: str) -> int:
        """Upper bound on input tokens. The default is sound but loose: a BPE token is at
        least one byte. Models with a tokenizer override this with an exact count."""
        return len((instructions + prompt).encode()) + 64

    def max_tokens(self, instructions: str, prompt: str, max_output_tokens: int) -> int:
        return self.input_bound(instructions, prompt) + max_output_tokens
