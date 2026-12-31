"""NewtonBench pre-check (user instruction 2026-12-24, part 3): the base graph only (no growth) on the 36 pre-check
tasks (one train task per domain x law difficulty at simple_system) x 3 seeds with the code interpreter, and the same
36 tasks without the interpreter x 1 seed for reference. Agent: local gpt-oss-120b (Frontier-Eng serving settings).

    python -m newton.precheck --endpoints <file or comma list> --out runs/newton/precheck --parallel 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from newton import bench as B  # noqa: E402  (blocks credential loading first)
from newton import splits as S  # noqa: E402
from newton.agent import Run, base_graph  # noqa: E402

SEEDS = [11, 22, 33]


def parse_endpoints(e: str) -> list[str]:
    """A file (one endpoint per line, as the serve job writes it) or a comma-separated list. (Fix 2026-12-27: the
    first pre-check split the file on commas only and sent every request to 'a\\nb', so all 144 runs failed.)"""
    import re
    text = open(e).read() if Path(e).exists() else e
    return [x for x in re.split(r"[,\s]+", text) if x]


def main(argv=None):
    from feng.sa.llm import ToolLLM
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--out", default="runs/newton/precheck")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--max-tasks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--parts", default="code,nointerp")
    ap.add_argument("--system", default="simple_system")
    ap.add_argument("--noise", type=float, default=0.0, help="the benchmark's relative Gaussian noise level")
    ap.add_argument("--difficulties", default="easy,medium,hard")
    args = ap.parse_args(argv)
    e = args.endpoints
    bases = parse_endpoints(e)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from newton.llm_config import make_llm
    llm = make_llm(bases, log_path=out / "calls.jsonl")
    tasks = S.precheck_tasks(system=args.system, difficulties=args.difficulties.split(","))[: args.max_tasks]
    json.dump({"system": args.system, "noise": args.noise, "difficulties": args.difficulties, "tasks": tasks, "seeds": SEEDS, "nointerp_seed": SEEDS[0], "endpoints": len(bases),
               "graph_code": base_graph(True).to_json(), "graph_nointerp": base_graph(False).to_json()},
              open(out / "config.json", "w"), indent=1)
    done = set()
    if (out / "runs.jsonl").exists():
        for l in open(out / "runs.jsonl"):
            r = json.loads(l)
            done.add((r["task"], r["seed"], r["code_assisted"]))
    jobs = []
    if "code" in args.parts:
        jobs += [(t, s, True) for s in SEEDS for t in tasks]
    if "nointerp" in args.parts:
        jobs += [(t, SEEDS[0], False) for t in tasks]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do ({len(done)} done before)", flush=True)
    t0 = time.time()

    def one(j):
        t, s, ca = j
        lab = f"{t.replace('/', '__')}__s{s}__{'code' if ca else 'nointerp'}"
        try:
            r = Run(base_graph(ca), t, s, llm, out, code_assisted=ca, noise=args.noise, label=lab,
                    tag="precheck").run()
            print(f"{lab}: s={r['s']:.3f} exp={r['experiments_used']} py={r['python_calls']} "
                  f"tok={r['tokens']['prompt'] + r['tokens']['completion']} wall={r['wall_s']}", flush=True)
        except Exception as ex:  # noqa: BLE001 - logged, the run counts as an error
            with open(out / "errors.jsonl", "a") as f:
                f.write(json.dumps({"label": lab, "error": f"{type(ex).__name__}: {ex}",
                                    "trace": traceback.format_exc()[-3000:]}) + "\n")
            print(f"{lab}: ERROR {type(ex).__name__}: {str(ex)[:200]}", flush=True)

    with ThreadPoolExecutor(args.parallel) as ex:
        list(ex.map(one, jobs))
    print(f"precheck done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
