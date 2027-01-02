"""Splits for condition H2 (complex_system, noise 1e-4, medium and hard laws), user instruction 2027-01-01.

Pool: per domain 2 difficulties x 3 law versions = 6 tasks (72 over 12 domains).
Domains: the same seeded hash as newton/splits.py (SEED 20261224): 9 source domains, 3 unseen domains (unseen are not
run in the 2027-01-01 instruction). Inside every source domain and difficulty the 3 versions are ordered by
sha256("20270101:h2:<task>") and go to train, heldout, test, one each: per source domain 2 / 2 / 2 tasks (one medium
and one hard in every split); 18 / 18 / 18 overall.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from newton import bench as B
from newton import splits as S

SEED = 20270101
SYSTEM, NOISE, DIFFS = "complex_system", 0.0001, ["medium", "hard"]
OUT = S.ROOT / "configs" / "newton_splits_h2.json"


def h(t: str) -> str:
    return hashlib.sha256(f"{SEED}:h2:{t}".encode()).hexdigest()


def make() -> dict:
    old = S.make()
    source, unseen = old["source_domains"], old["unseen_domains"]
    sp = {"train": [], "heldout": [], "test": []}
    unseen_tasks = []
    for d in B.DOMAINS:
        for f in DIFFS:
            tasks = sorted((B.task_id(d, f, SYSTEM, v) for v in B.VERSIONS), key=h)
            if d in unseen:
                unseen_tasks += tasks
                continue
            for k, t in zip(("train", "heldout", "test"), tasks):
                sp[k].append(t)
    return {"seed": SEED, "system": SYSTEM, "noise": NOISE, "difficulties": DIFFS, "rule": __doc__.strip(),
            "source_domains": source, "unseen_domains": unseen, "splits": {k: sorted(v) for k, v in sp.items()},
            "unseen_tasks": sorted(unseen_tasks), "n": {k: len(v) for k, v in sp.items()},
            "pool_per_domain": {d: {f: 3 for f in DIFFS} for d in B.DOMAINS}}


def load() -> dict:
    return json.load(open(OUT))


if __name__ == "__main__":
    s = make()
    json.dump(s, open(OUT, "w"), indent=1)
    print(json.dumps({"n": s["n"], "source": s["source_domains"], "unseen": s["unseen_domains"]}))
