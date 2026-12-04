"""Model layer: the OpenAI adapter against a local mock of the Responses API,
record/replay, and the scripted model."""
import http.server
import json
import threading

import pytest

from bac.models import ModelError, ModelTimeout, OpenAIModel, ReplayCache, ScriptedModel


class Handler(http.server.BaseHTTPRequestHandler):
    mode = "ok"
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append((self.headers["Authorization"], body))
        if Handler.mode == "429":
            self.send_response(429); self.end_headers(); self.wfile.write(b'{"error":"rate"}'); return
        if Handler.mode == "400":
            self.send_response(400); self.end_headers(); self.wfile.write(b'{"error":"bad"}'); return
        if Handler.mode == "slow":
            import time; time.sleep(1.5)
        out = {"id": "resp_1", "model": body["model"], "status": "completed",
               "output": [{"type": "reasoning", "summary": []},
                          {"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": "hello "}, {"type": "output_text", "text": "world"}]}],
               "usage": {"input_tokens": 12, "output_tokens": 7, "total_tokens": 19}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1/responses"
    srv.shutdown()


def test_openai_adapter_parses_text_and_usage(server):
    Handler.mode = "ok"
    m = OpenAIModel("gpt-5.4-mini", reasoning_effort="low", api_key="sk-test", url=server)
    c = m.complete("be terse", "say hi", max_output_tokens=100)
    assert c.text == "hello world" and (c.input_tokens, c.output_tokens) == (12, 7)
    auth, body = Handler.seen[-1]
    assert auth == "Bearer sk-test" and body["model"] == "gpt-5.4-mini"
    assert body["reasoning"] == {"effort": "low"} and body["max_output_tokens"] == 100 and body["store"] is False


def test_openai_adapter_error_classes(server):
    m = OpenAIModel("gpt-5.4-mini", api_key="sk-test", url=server, timeout=0.5)
    Handler.mode = "429"
    with pytest.raises(ModelError) as e:
        m.complete("", "x")
    assert e.value.transient
    Handler.mode = "400"
    with pytest.raises(ModelError) as e:
        m.complete("", "x")
    assert not e.value.transient
    Handler.mode = "slow"
    with pytest.raises(ModelTimeout):
        m.complete("", "x")
    Handler.mode = "ok"


def test_missing_key_is_a_setup_error_not_a_model_failure(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as e:
        OpenAIModel(api_key=None, url="http://127.0.0.1:9/").complete("", "x")
    assert not isinstance(e.value, ModelError)


def test_replay_records_then_replays_with_the_same_usage(server, tmp_path):
    Handler.mode = "ok"
    live = OpenAIModel("gpt-5.4-mini", api_key="sk-test", url=server)
    rec = ReplayCache(live, tmp_path, mode="record")
    a = rec.complete("i", "p", 50)
    b = rec.complete("i", "p", 50)
    assert not a.cached and b.cached and (b.text, b.tokens) == (a.text, a.tokens) and rec.misses == 1
    rep = ReplayCache(None, tmp_path, mode="replay", name="gpt-5.4-mini")
    assert rep.complete("i", "p", 50).text == "hello world"
    with pytest.raises(ModelError):
        rep.complete("i", "other prompt", 50)


def test_max_tokens_bounds_usage():
    m = ScriptedModel({"t": {"a.py": "x = 1\n"}})
    prompt = "TASK t\n### FILE a.py (edit this file)\n```python\nx = 0\n```\n"
    c = m.complete("inst", prompt, 500)
    assert c.tokens <= m.max_tokens("inst", prompt, 500)
