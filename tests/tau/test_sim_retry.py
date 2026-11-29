"""Simulator guard: an empty / cut-in-thinking simulator reply is retried with seed+1, seed+2 (at most 2 retries,
each logged); a good reply ends the retries; agent calls are never retried; all settings reach the server; a cached
replay gives the same answer without a server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tau import llm as tl

USER = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384,
        "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}}


def _server(good_from_seed):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(b)
            ok = b["seed"] >= good_from_seed
            msg = {"role": "assistant", "content": f"reply seed {b['seed']}" if ok else "",
                   "reasoning_content": "thinking ..."}
            data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                               "choices": [{"index": 0, "message": msg, "finish_reason": "stop" if ok else "length"}],
                               "usage": {"prompt_tokens": 5, "completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, seen


@pytest.mark.parametrize("good_from,expect_seed,expect_retries", [(100, 100, 0), (101, 101, 1), (102, 102, 2),
                                                                  (103, None, 2)])
def test_sim_retry(tmp_path, good_from, expect_seed, expect_retries):
    s, seen = _server(good_from)
    try:
        log = tmp_path / "retries.jsonl"
        lc = tl.LocalCompletion(str(tmp_path / "c"), [f"http://127.0.0.1:{s.server_port}/v1"], "t",
                                retry_log=str(log))
        msgs = [{"role": "system", "content": "be a customer"}, {"role": "user", "content": "Hi! How can I help?"}]
        with tl.conversation("1") as meter:
            r = lc("openai/qwen3-14b", msgs, seed=100, metadata={"tau_role": "user"}, **USER)
        assert seen[0]["top_k"] == 20 and seen[0]["top_p"] == 0.95 and seen[0]["temperature"] == 0.6
        assert seen[0]["chat_template_kwargs"] == {"enable_thinking": True}
        assert [b["seed"] for b in seen] == list(range(100, 100 + expect_retries + 1))
        assert (r.choices[0].message.content or "") == ("" if expect_seed is None else f"reply seed {expect_seed}")
        ev = [e for e in meter.events if e["kind"] == "sim_retry"]
        assert len(ev) == expect_retries == (len(log.read_text().splitlines()) if log.exists() else 0)
        assert len(meter.calls) == expect_retries + 1          # every attempt's tokens are counted
        # agent calls are never retried
        n = len(seen)
        with tl.conversation("1"):
            lc("openai/qwen3-14b", msgs + [{"role": "assistant", "content": "x"}], seed=100,
               metadata={"tau_role": "agent"}, **USER)
        assert len(seen) == n + 1
        # cache-only replay: same answer, no server
        lc2 = tl.LocalCompletion(str(tmp_path / "c"), [], "t", cache_only=True)
        with tl.conversation("1"):
            r2 = lc2("openai/qwen3-14b", msgs, seed=100, metadata={"tau_role": "user"}, **USER)
        assert r2.choices[0].message.content == r.choices[0].message.content
    finally:
        s.shutdown()
