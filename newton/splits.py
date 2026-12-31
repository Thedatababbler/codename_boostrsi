"""NewtonBench splits, fixed by a seeded hash (user instruction 2026-12-24) and written to configs/newton_splits.json.

Domains: the 12 domains ordered by sha256("<SEED>:domain:<name>"); the last 3 are "unseen", the other 9 "source".
Tasks: inside every domain, per law difficulty (9 tasks = 3 systems x 3 law versions): train first takes one task of
every system (the first version by hash), so every domain x difficulty has a train task at every system complexity;
the remaining 6 are ordered by hash and fill the rest of train, then heldout, test and final-test, following one of
three per-difficulty patterns (train, heldout, test, final-test) = (4,2,2,1), (4,1,3,1), (3,2,3,1), rotated over the
three difficulties by the domain's hash; every domain gets 11 / 5 / 8 / 3 tasks (about 40 / 20 / 30 / 10 percent).
Final-test is never run until the user says so.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from newton import bench as B

SEED = 20261224
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "newton_splits.json"
# per difficulty (9 tasks): (train, heldout, test, final_test); the three patterns sum to 11 / 5 / 8 / 3 per domain
PATTERNS = [(4, 2, 2, 1), (4, 1, 3, 1), (3, 2, 3, 1)]


def h(*parts) -> str:
    return hashlib.sha256((f"{SEED}:" + ":".join(map(str, parts))).encode()).hexdigest()


def make() -> dict:
    doms = sorted(B.DOMAINS, key=lambda d: h("domain", d))
    unseen, source = sorted(doms[-3:]), sorted(doms[:-3])
    splits = {"train": [], "heldout": [], "test": [], "final_test": []}
    per_domain = {}
    for d in B.DOMAINS:
        rot = int(h("rotation", d), 16) % 3
        counts = {"train": 0, "heldout": 0, "test": 0, "final_test": 0}
        for k, f in enumerate(B.DIFFICULTIES):
            n_tr, n_he, n_te, n_fi = PATTERNS[(k + rot) % 3]
            tasks = [B.task_id(d, f, s, v) for s in B.SYSTEMS for v in B.VERSIONS]
            train = [min((B.task_id(d, f, s, v) for v in B.VERSIONS), key=lambda t: h("task", t)) for s in B.SYSTEMS]
            rest = sorted((t for t in tasks if t not in train), key=lambda t: h("task", t))
            train += rest[: n_tr - 3]
            rest = rest[n_tr - 3:]
            part = {"train": train, "heldout": rest[:n_he], "test": rest[n_he:n_he + n_te],
                    "final_test": rest[n_he + n_te:n_he + n_te + n_fi]}
            assert sum(len(v) for v in part.values()) == 9
            for k2, v in part.items():
                splits[k2] += v
                counts[k2] += len(v)
        per_domain[d] = counts
    for k in splits:
        splits[k] = sorted(splits[k])
    return {"seed": SEED, "rule": __doc__.strip().split("\n\n")[1], "source_domains": source,
            "unseen_domains": unseen, "splits": splits, "per_domain_counts": per_domain,
            "n": {k: len(v) for k, v in splits.items()}}


def load() -> dict:
    return json.load(open(OUT))


def precheck_tasks(sp: dict | None = None, system: str = "simple_system",
                   difficulties: list[str] | None = None) -> list[str]:
    """One train task per domain x law difficulty at one system complexity (default simple_system: 36 tasks; the
    second pre-check, user 2026-12-31: complex_system, medium and hard: 24 tasks). If a (domain, difficulty) has
    several such train tasks, the first by hash."""
    sp = sp or load()
    tr = set(sp["splits"]["train"])
    out = []
    for d in B.DOMAINS:
        for f in (difficulties or B.DIFFICULTIES):
            c = sorted((t for t in tr if t.startswith(f"{d}/{f}/{system}/")), key=lambda t: h("task", t))
            out.append(c[0])
    return out


if __name__ == "__main__":
    s = make()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(OUT, "w"), indent=1)
    print(json.dumps({"n": s["n"], "source": s["source_domains"], "unseen": s["unseen_domains"]}))
