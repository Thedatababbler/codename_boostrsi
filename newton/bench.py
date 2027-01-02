"""NewtonBench access (HKUST-KnowComp/NewtonBench, arXiv 2510.07172), unchanged benchmark code.

324 tasks = 12 domains (modules m0..m11) x law difficulty (easy/medium/hard) x system complexity (vanilla_equation /
simple_system / complex_system) x 3 law versions (v0..v2). Noise is a separate setting (0 by default).

Safety (user rule: no credentials): the benchmark's utils/call_llm_api.py calls python-dotenv's load_dotenv() at import,
which searches upward from its own folder and would load the .env of the project root (it holds a relay key). Every
process that imports benchmark code first disables load_dotenv and clears the key variables, so the benchmark's LLM
judge can never reach any service: with no key its judge raises inside its own try/except and returns "not
equivalent". The symbolic-accuracy metric therefore needs a judge that is not configured here (see the notes).

The agent never sees the ground-truth law, its formula or the test points: experiments go through the benchmark's
own run_experiment_for_module; the law is evaluated in a separate process (newton/evalproc.py) that returns only the
final metrics.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = Path(os.environ.get("NEWTONBENCH_ROOT", ROOT / "third_party" / "NewtonBench"))
KEY_VARS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY")
# the relay for the planner / failure classifier (gpt-6-luna). Not blanked here (our own client reads it), but removed
# from the environment of every child process (law evaluation, the agent's python); the benchmark never reads it.
RELAY_VARS = ("NEWTON_RELAY_KEY", "NEWTON_RELAY_BASE")


def _block_credentials():
    try:
        import dotenv
        dotenv.load_dotenv = lambda *a, **k: False
    except ImportError:
        pass
    for k in KEY_VARS:
        os.environ[k] = ""          # present but empty: a later load_dotenv(override=False) cannot fill it either


_block_credentials()
if str(NB) not in sys.path:
    sys.path.insert(0, str(NB))

DOMAINS = ["m0_gravity", "m1_coulomb_force", "m2_magnetic_force", "m3_fourier_law", "m4_snell_law",
           "m5_radioactive_decay", "m6_underdamped_harmonic", "m7_malus_law", "m8_sound_speed", "m9_hooke_law",
           "m10_be_distribution", "m11_heat_transfer"]
DIFFICULTIES = ["easy", "medium", "hard"]
SYSTEMS = ["vanilla_equation", "simple_system", "complex_system"]
VERSIONS = ["v0", "v1", "v2"]
MAX_TURNS = 10               # the benchmark's code-assisted agent: 10 turns
MAX_POINTS = 20              # "at most 20 sets of data per experiment"
PY_PER_TURN = 1              # utils/code_executor.py: max_python_calls_per_turn


def task_id(domain, difficulty, system, version) -> str:
    return f"{domain}/{difficulty}/{system}/{version}"


def parse_task(tid: str) -> dict:
    d, f, s, v = tid.split("/")
    return {"domain": d, "difficulty": f, "system": s, "version": v}


def all_tasks() -> list[str]:
    return [task_id(d, f, s, v) for d in DOMAINS for f in DIFFICULTIES for s in SYSTEMS for v in VERSIONS]


def module(domain: str):
    return importlib.import_module(f"modules.{domain}")


def task_prompt(tid: str, code_assisted: bool = True, noise: float = 0.0) -> str:
    t = parse_task(tid)
    return module(t["domain"]).get_task_prompt(t["system"], is_code_assisted=code_assisted, noise_level=noise)


def function_signature(tid: str) -> str:
    return module(parse_task(tid)["domain"]).FUNCTION_SIGNATURE


def input_names(tid: str) -> list[str]:
    import re
    sig = function_signature(tid)
    return [a.strip() for a in re.search(r"\((.*)\)", sig).group(1).split(",") if a.strip()]


_NOISE_LOCK = __import__("threading").Lock()


def run_experiments(tid: str, inputs: list, noise: float = 0.0, noise_seed: int | None = None):
    """The benchmark's experiment call for a list of input dicts (at most MAX_POINTS). Returns (results, text)
    exactly as the benchmark formats them for its agents.
    noise_seed (2027-01-02): the benchmark draws its noise from the global `random` / `numpy.random` generators; with a
    seed, both are seeded right before the call under a process-wide lock, so a run's noise depends only on its own
    seed and call index, not on other runs in the same process. The benchmark's code is not changed."""
    import json

    from utils.code_assisted_agent import format_experiment_results, run_experiment_from_response
    t = parse_task(tid)
    resp = "<run_experiment>\n" + json.dumps(inputs) + "\n</run_experiment>"
    with _NOISE_LOCK:
        if noise and noise_seed is not None:
            import random

            import numpy as np
            random.seed(noise_seed)
            np.random.seed(noise_seed & 0xFFFFFFFF)
        res = run_experiment_from_response(module(t["domain"]), resp, t["system"], noise, t["difficulty"],
                                           t["version"])
    return res, format_experiment_results(res)
