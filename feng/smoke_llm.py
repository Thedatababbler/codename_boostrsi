"""Smoke test of the local gpt-oss-120b servers: one short request per server with the recorded sampling settings."""
from __future__ import annotations

import argparse
import json
import time

from feng.llm import LLM


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", required=True)
    args = ap.parse_args(argv)
    llm = LLM(args.api_base.split(","))
    for i in range(len(llm.bases)):
        t0 = time.time()
        r = llm.chat([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number. "
                                                  "Answer with one fenced python code block."}], server=i, seed=0)
        print(json.dumps({"server": i, "seconds": round(time.time() - t0, 1), "usage": r["usage"],
                          "content": r["content"][:400], "reasoning_chars": len(r.get("reasoning") or "")}))


if __name__ == "__main__":
    main()
