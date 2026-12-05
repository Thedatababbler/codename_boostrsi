"""Run several driver commands at once against the same model servers (one Slurm job, slurm/tau_serve_and_run.sbatch).

    python -m tau.parallel tau/search2.py --mode pair --seed 0 ... ++ tau/search2.py --mode pair --seed 1 ... \
        --api-base <list>

The job script appends --api-base <list> to the command line; it is passed on to every command. Each command runs as
its own process with this interpreter (its own model-call metering); output goes to <log-dir>/cmd<i>.log. Exits
non-zero if any command fails.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    api = []
    if "--api-base" in argv:
        i = argv.index("--api-base")
        api = argv[i:i + 2]
        del argv[i:i + 2]
    log_dir = Path("runs/slurm/parallel")
    if argv and argv[0] == "--log-dir":
        log_dir, argv = Path(argv[1]), argv[2:]
    log_dir.mkdir(parents=True, exist_ok=True)
    cmds, cur = [], []
    for a in argv:
        if a == "++":
            cmds.append(cur)
            cur = []
        else:
            cur.append(a)
    cmds.append(cur)
    procs = []
    for i, c in enumerate(cmds):
        f = open(log_dir / f"cmd{i}.log", "a")
        procs.append(subprocess.Popen([sys.executable] + c + api, stdout=f, stderr=subprocess.STDOUT))
        print(f"cmd{i}: {' '.join(c)} -> {log_dir / f'cmd{i}.log'}", flush=True)
    rc = [p.wait() for p in procs]
    print("exit codes", rc, flush=True)
    sys.exit(max(rc))


if __name__ == "__main__":
    main()
