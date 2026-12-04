"""Model interface for BAC agents.

    from bac.models import OpenAIModel, ReplayCache, ScriptedModel
    model = ReplayCache(OpenAIModel("gpt-5.4-mini"), "runs/cache", mode="record")
    c = model.complete(instructions, prompt, max_output_tokens=4000)
    c.text, c.input_tokens, c.output_tokens

Every model returns a Completion with exact token usage, and exposes
max_tokens(instructions, prompt, max_output_tokens), an upper bound used for
admission control (A3): a BPE token is at least one byte, so the prompt's
UTF-8 length bounds its input tokens.
"""
from .base import Completion, Model, ModelError, ModelTimeout
from .openai import OpenAIModel
from .replay import ReplayCache
from .scripted import ScriptedModel

__all__ = ["Completion", "Model", "ModelError", "ModelTimeout", "OpenAIModel", "ReplayCache", "ScriptedModel"]
