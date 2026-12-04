# Frontier-Eng: implementation notes

User plan of 2026-12-03: set up Frontier-Eng (arXiv 2604.12290), baselines, noise and one hand-written multi-line
comparison on the train tasks. No search. Every number is marked [run] or [inferred].

## F1 setup

Location. The project was moved (by the user's instruction, 2026-12-03) to
/scratch/pioneer/users/yxs1432/projects/boostrsi (branch frontier-eng): /mnt/rds is mounted only on the aiscii GPU
nodes and the batch nodes with the "rds" feature, /scratch on every node. Model weights and the vLLM environment stay
on /mnt/rds (seen by the GPU nodes).

Benchmark. https://github.com/Einsia/Frontier-Engineering, branch main, commit bafa7d5 (2026-09-16 evaluator fixes,
after the paper; the paper's frozen state is the branch v1-arxiv). Cloned to third_party/Frontier-Engineering (not
committed here). Task packages and evaluators are public. Environments: the benchmark's own uv specs
(scripts/env/specs/*.json) built with scripts/env/ensure_uv_env.py, unchanged (feng/build_envs.sh); the interactive
init.sh and the sudo-based setup_v1_task_envs.sh were not used. No .env, no key: the model is local.

Where the repository differs from the paper:
- v1 matrix (frontier_eval/conf/batch/v1.yaml) has 48 entries: the paper's 47 plus
  StructuralOptimization/PyMOTOSIMPCompliance (not used here).
- EngDesign is one entry in the matrix (a family of sub-tasks behind one evaluator).
- Default LLM temperature in the framework 0.7, timeout 60 s, max_tokens 32768 (paper: sampling not reported).
- Evaluators were changed after the paper (2026-09-16: candidate isolation with bubblewrap, validation fixes).
- The lab page reports 8 models; the paper 9 (gpt-oss-120b only in the paper).

Host prerequisites and what was done (no evaluator modified):
- Octave (MannedLunarLanding): public image docker://gnuoctave/octave:9.4.0 pulled with Singularity 3.10.4 (no login),
  called through feng/bin/octave-cli, passed with the evaluator's own override variable
  FRONTIER_EVAL_UNIFIED_OCTAVE_EXECUTABLE.
- MallocLab: WebAssembly toolchain (wasi-sdk 34, wasmtime 48) installed with the benchmark's own
  benchmarks/_shared/malloc_wasm/setup.py (public GitHub releases, checksums) to /scratch/.../frontier-eval-cache,
  FRONTIER_MALLOC_TOOLCHAIN set (the default ~/.cache path is not visible on batch nodes).
- SustainDC: public dc-rl checkout via scripts/bootstrap/fetch_task_assets.py --target sustaindc.
- CarAerodynamicsSensing: public PhySense data/checkpoints via fetch_task_assets.py.
- frontier-v1-summit: GPy 1.10.0 does not build against NumPy 2 headers; its build only is constrained to numpy<2
  (UV_BUILD_CONSTRAINT); the installed requirements are the benchmark's.
- uv's Python lacks a CA bundle for some downloads: SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt.
- predict_modality: its data URL (openproblems-data S3) returns HTTP 403 [run]; not available, task excluded.
- EngDesign: needs a Docker image built from benchmarks/EngDesign/Dockerfile (webots base) and its README asks for a
  Docker Hub login; no Docker here and Singularity does not build Dockerfiles: excluded, nothing attempted.
- GPU tasks (KernelEngineering/MLA, TriMul, FlashAttention; Aerodynamics/CarAerodynamicsSensing): on the aiscii GPU node
  the benchmark's candidate sandbox (bubblewrap) fails ("bwrap: pivot_root: Invalid argument") [run], so their start
  solutions could not be scored here; excluded by the user's rule anyway (GPU).

Model. gpt-oss-120b (openai/gpt-oss-120b, official MXFP4 weights, downloaded without a token), vLLM 0.19.0, one server
per H200 (slurm/feng_serve.sbatch): --max-model-len 131072, --gpu-memory-utilization 0.85, --max-num-seqs 256 (the
default 1024 runs out of memory in vLLM's sampler warm-up [run]; CUDA graphs on), --enable-prefix-caching, --seed 0.
Sampling (feng/llm.py): temperature 1.0, top_p 1.0 (OpenAI's recommendation for gpt-oss), reasoning effort medium
(model default), max_tokens 32768 (the benchmark's default), per-request seed. Smoke [run]: 252 tokens in 1.5 s for
one request. Servers serve only; drivers and evaluators run in CPU jobs (batch partition, do not count toward the GPU
limit) and reach the servers over the cluster network [run].

## F2 Part 1: task table, selection, splits [run]

Starting solution evaluated 3 times per task with the benchmark's unified evaluator (feng/measure_start.py; CPU jobs,
8 cores; GPU tasks in a 1-GPU job). Seconds = median of 3 (the first run of a job includes cold-start costs).
Deterministic = same validity and same combined_score in all 3 runs. Selection: CPU or Singularity, median < 120 s,
feasible start, deterministic (none of the non-deterministic evaluators takes a seed: crypto, MallocLab and
HighReliableSimulation score measured speed; SustainDC is seeded inside and still varies by ~0.2%).
Table: configs/feng_tasks.json, rendered in docs/feng_results/task_table.md.

Selected 29 of 47: computing_quantum 2, operations_research 7, robotics_control_energy 7, optics_communication 9,
physical_engineering 4. Splits (seed 20261203, stratified by category, rotation across categories): train 10,
heldout 10, test 9 (configs/feng_tasks.json "splits"). Only train is used in this task.

## F3 Parts 2 and 3: methods (feng/runner.py, feng/oe_run.py)

Budget 100 evaluator calls per run; the start evaluation at the run start is extra (as in the benchmark's OpenEvolve
integration). Two seeds (0, 1) per method and task.
- The model sees only: the task as the benchmark gives it to an agent (constraints + agent_files, from the evaluator's
  own artifacts), the current best candidate with its score, the last 3 attempts of the chain (code, feasible yes/no,
  score). No evaluator logs or error messages (the user's specification of B_chain lists only feasibility and score).
- A reply without a code block, or an LLM call that fails after 5 retries, uses one budget step and counts as
  infeasible (no evaluator call). Retries move the request seed on (a degenerate sample can fail the server's harmony
  parsing, HTTP 500 [run, 1 in the pilot]).
- B_chain: one chain of 100. B_indep: 4 independent chains x 25, best over chains. H_share: 4 chains x 25 in lockstep
  blocks of 5 evaluations; at the first step of blocks 2-5 each chain is shown the single best candidate (and score) of
  the other three chains and may continue from it or from its own best; chains 0-1 told to make bold structural
  changes, chains 2-3 to refine.
- B_oe: the benchmark's OpenEvolve integration (openevolve 0.2.26 defaults: islands, diff-based evolution, artifacts
  in prompts, parallel_evaluations 1), algorithm.iterations=100, same model through a local recording proxy (tokens).
  Changed from the benchmark's defaults: llm.temperature 1.0 (recommended sampling; top_p unset = 1.0), llm.timeout
  1800 s (60 s is too short for gpt-oss with long prompts on shared servers), random_seed = run seed, llm.api_key
  "EMPTY" (placeholder; the local servers take no key). OpenEvolve shows evaluator artifacts (stdout/stderr) to the
  model: that is the benchmark's own protocol for B_oe, so B_oe sees more feedback than the hand-written methods.
- Normalized score = (best feasible - start) / |start| on combined_score (higher is better for all selected tasks);
  infeasible candidates score as the start (feng/report.py).
- Evaluation concurrency: up to 16 evaluator calls at once per task job (24 cores); run time of candidates varies.

Pilot [run] (PIDTuning, seed 99, small budgets; runs/feng/pilot): B_chain 8 evals 0.0366 -> 0.1356, B_indep 8 ->
0.1405, B_oe 8 -> 0.1180, H_share 40 -> 0.1601. Fixes from the pilot: OpenEvolve seed override needs Hydra's "+",
OpenEvolve output path made absolute, LLM retries move the seed.
