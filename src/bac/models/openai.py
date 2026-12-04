"""OpenAI Responses API adapter (stdlib only).

Model IDs: "gpt-5.4", "gpt-5.4-mini" (snapshot "gpt-5.4-mini-2026-03-17"); pin a
snapshot for paper runs. The key comes from OPENAI_API_KEY. The adapter makes
exactly one HTTP attempt per call: retries belong to the BAC runtime, which
classifies timeouts and transient errors and charges every attempt to the
ledger.
"""
from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request

from .base import Completion, Model, ModelError, ModelTimeout

URL = "https://api.openai.com/v1/responses"


def extract_text(body: dict) -> str:
    if isinstance(body.get("output_text"), str):
        return body["output_text"]
    parts = []
    for item in body.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    parts.append(c.get("text", ""))
    return "".join(parts)


def _encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


class OpenAIModel(Model):
    def __init__(self, model: str = "gpt-5.4-mini", reasoning_effort: str | None = "low",
                 timeout: float = 300.0, api_key: str | None = None, url: str = URL):
        self.name, self.reasoning_effort, self.timeout = model, reasoning_effort, timeout
        self.api_key, self.url = api_key, url
        self.enc = _encoder()

    def input_bound(self, instructions, prompt):
        """Exact count with tiktoken (o200k_base) plus a margin for message framing;
        without tiktoken, the sound byte bound."""
        if self.enc is None:
            return super().input_bound(instructions, prompt)
        return len(self.enc.encode(instructions)) + len(self.enc.encode(prompt)) + 64

    def request_body(self, instructions, prompt, max_output_tokens, **params) -> dict:
        body = {"model": self.name, "instructions": instructions, "input": prompt,
                "max_output_tokens": max_output_tokens, "store": False}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        body.update(params)
        return body

    def complete(self, instructions, prompt, max_output_tokens=4000, **params) -> Completion:
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:                      # a setup error, not a model failure: never scored
            raise RuntimeError("OPENAI_API_KEY is not set; set it in this shell and rerun")
        params.pop("sample", None)       # a cache-key field, never sent to the API
        data = json.dumps(self.request_body(instructions, prompt, max_output_tokens, **params)).encode()
        req = urllib.request.Request(self.url, data=data, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except (socket.timeout, TimeoutError):
            raise ModelTimeout() from None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise ModelError(f"HTTP {e.code}: {detail}", transient=e.code in (408, 409, 429, 500, 502, 503, 504)) from None
        except urllib.error.URLError as e:
            raise ModelError(f"network error: {e.reason}", transient=True) from None
        if body.get("error"):
            raise ModelError(str(body["error"]), transient=False)
        usage = body.get("usage") or {}
        return Completion(extract_text(body), int(usage.get("input_tokens", 0)),
                          int(usage.get("output_tokens", 0)), body.get("model", self.name),
                          latency=time.monotonic() - t0)
