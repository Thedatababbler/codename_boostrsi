"""The tau call cache is safe across processes: many processes storing different records under one key all get
back the same, first-stored record, and the file holds exactly that record (local disk and the repo's NFS)."""
import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest

from tau.llm import DiskCache

ROOT = Path(__file__).resolve().parents[2]


def _worker(root, key, i, q, barrier):
    c = DiskCache(root)
    rec = {"response": {"choices": [{"message": {"content": f"writer {i}"}}]}, "pid": os.getpid()}
    barrier.wait()
    q.put(c.put_first(key, rec)["response"]["choices"][0]["message"]["content"])


@pytest.mark.parametrize("where", ["tmp", "repo"])
def test_first_write_wins_across_processes(tmp_path, where):
    root = tmp_path if where == "tmp" else ROOT / "cache" / "test_race" / os.urandom(4).hex()
    ctx = mp.get_context("fork")
    for trial in range(5):
        key = f"{trial:02d}" + "ab" * 31
        q, barrier = ctx.Queue(), ctx.Barrier(8)
        ps = [ctx.Process(target=_worker, args=(root, key, i, q, barrier)) for i in range(8)]
        for p in ps:
            p.start()
        got = [q.get(timeout=60) for _ in ps]
        for p in ps:
            p.join()
        stored = json.loads(DiskCache(root).path(key).read_text())["response"]["choices"][0]["message"]["content"]
        assert len(set(got)) == 1 and got[0] == stored
