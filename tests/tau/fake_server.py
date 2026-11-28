"""A scripted OpenAI-compatible chat server for tests (no model). Replies are NOT deterministic (a random nonce in
every text and tool-call id), so an exact replay can only come from the cache.

Agent requests (they carry tools): 1st step find_user_id_by_email, 2nd step a database-changing call
(cancel_pending_order on a non-existent order), then a text message. Checker / plan requests (one user message, no
tools): 'ALLOW' / 'MATCH' / a plan. User-simulator requests: a request, then ###STOP### on the 3rd turn."""
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply(body: dict) -> dict:
    msgs = body["messages"]
    nonce = uuid.uuid4().hex[:8]
    msg = {"role": "assistant", "content": None}
    if body.get("tools"):
        n_tool = sum(m["role"] == "tool" for m in msgs)
        if n_tool == 0:
            call = ("find_user_id_by_email", {"email": "someone@example.com"})
        elif n_tool == 1:
            call = ("cancel_pending_order", {"order_id": "#W0000000", "reason": "no longer needed"})
        else:
            call = None
        if call:
            msg["tool_calls"] = [{"id": f"call_{nonce}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]
        else:
            msg["content"] = f"I could not find anything. Anything else? ({nonce})"
    elif len(msgs) == 1:
        c = msgs[0]["content"]
        msg["content"] = ("ok\nALLOW" if "ALLOW" in c else "ok\nMATCH" if "MISMATCH" in c
                          else f"1. verify identity ({nonce})")
    else:
        turns = sum(m["role"] == "assistant" for m in msgs)  # the simulator's own earlier turns
        msg["content"] = "###STOP###" if turns >= 2 else f"Hi, I need help with an order ({nonce})."
    return {"id": nonce, "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls")
                         else "stop"}],
            "usage": {"prompt_tokens": 10 * len(msgs), "completion_tokens": 7, "total_tokens": 10 * len(msgs) + 7}}


def start():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            data = json.dumps(reply(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen
