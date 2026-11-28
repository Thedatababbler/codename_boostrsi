"""vLLM context-length errors: an exact count cuts the answer budget to what fits; 'at least N' / character counts
retry with the smallest answer budget; a prompt that cannot fit ends as ContextLimit (never an endless loop)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tau.llm import MAX_MODEL_LEN, ContextLimit, LocalCompletion

PROMPT = {"exact": 30000, "atleast": 30000, "huge": 40500}


def _server(mode):
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(b["max_tokens"])
            n = PROMPT[mode]
            if n + b["max_tokens"] > MAX_MODEL_LEN:
                q = "at least " if mode != "exact" else ""
                msg = (f"This model's maximum context length is {MAX_MODEL_LEN} tokens. However, you requested "
                       f"{b['max_tokens']} output tokens and your prompt contains {q}{n - 5000 if q else n} "
                       f"input tokens, for a total of ...")
                data, code = json.dumps({"error": {"message": msg}}).encode(), 400
            else:
                data, code = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": n, "completion_tokens": 1}}).encode(), 200
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, seen


@pytest.mark.parametrize("mode", ["exact", "atleast", "huge"])
def test_context_limit(tmp_path, mode):
    s, seen = _server(mode)
    try:
        lc = LocalCompletion(str(tmp_path), [f"http://127.0.0.1:{s.server_port}/v1"], "t")
        call = lambda: lc("openai/qwen3-14b", [{"role": "user", "content": "hi"}], max_tokens=16384)  # noqa: E731
        if mode == "huge":
            with pytest.raises(ContextLimit):
                call()
            assert len(seen) <= 3
        else:
            assert call().choices[0].message.content == "ok"
            assert seen[-1] == (MAX_MODEL_LEN - 30000 - 16 if mode == "exact" else 1024)
    finally:
        s.shutdown()
