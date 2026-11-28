"""A cached replay of finished conversations reproduces them exactly (messages, tool calls, rewards, accounting),
with no server at all. The fake server's replies carry random nonces, so equality can only come from the cache."""
import json

import fake_server

from tau.run import main

METHODS = "B0,H1_policy_check,H2_plan_first,H3_arg_check,H4_policy_arg_check,B1_vote3"


def _load(d):
    rows = {}
    for line in open(d / "checkpoint.jsonl"):
        r = json.loads(line)
        r.pop("seconds")
        rows[(r["method"], r["task"], r["trial"])] = r
    return rows


def _msgs(d, m, t, k):
    sim = json.loads((d / "sims" / m / f"{t}_{k}.json").read_text())
    return [(x["role"], x.get("content"), x.get("tool_calls")) for x in sim["messages"]], sim["reward_info"]["reward"]


def test_cached_replay_is_exact(tmp_path):
    srv, seen = fake_server.start()
    common = ["--methods", METHODS, "--tasks", "2,8", "--trials", "2", "--cache-dir", str(tmp_path / "cache")]
    try:
        main(common + ["--out", str(tmp_path / "a"), "--api-base", f"http://127.0.0.1:{srv.server_port}/v1"])
    finally:
        srv.shutdown()
    n = len(seen)
    assert n > 0
    main(common + ["--out", str(tmp_path / "b"), "--cache-only"])      # no server: every call from the cache
    assert len(seen) == n
    a, b = _load(tmp_path / "a"), _load(tmp_path / "b")
    assert a.keys() == b.keys() and len(a) == 6 * 2 * 2
    for k in a:
        assert a[k] == b[k], k
        assert _msgs(tmp_path / "a", *k) == _msgs(tmp_path / "b", *k), k
    # trials differ (seeded) and the nonces show the first run really called the server
    assert _msgs(tmp_path / "a", "B0", "2", 0) != _msgs(tmp_path / "a", "B0", "2", 1)
