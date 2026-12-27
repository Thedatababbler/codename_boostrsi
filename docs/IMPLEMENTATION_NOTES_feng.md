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

## F4 revision (user, 2026-12-03, before the full run)

The first full submission (10 CPU jobs, one per task) had already started when the revision arrived; all 10 were
cancelled at once (no run had finished; partial outputs kept in runs/feng/train_cancelled_20261203, not used).
- Selection revised [run, same measurements]: evaluation limit 300 s (was 120 s); a task whose 3 start evaluations
  differ by less than 1% ((max - min) / |mean|) is kept and marked noisy. Added: JobShop/swv (227 s),
  ReactionOptimisation/snar_multiobjective (188 s), mit_case1_mixed (143 s), reizman_suzuki_pareto (138 s),
  Cryptographic/AES-128 (noisy, 0.16%), SustainableDataCenterControl/hand_written_control (noisy, 0.22%). Still out:
  SHA-256 (1.3%), SHA3-256 (10.4%), MallocLab (1.3%), HighReliableSimulation (speed-dependent, 92 vs 160, and one
  run flagged a source-tree change), JobShop/ta (369 s), clifford_t_synthesis (times out at 300 s), predict_modality
  (data 403), GPU tasks, EngDesign. Selected 35: computing_quantum 3, operations_research 8,
  robotics_control_energy 8, optics_communication 9, physical_engineering 7.
- Splits: the first assignment is kept (configs/feng_tasks_v1.json); new tasks are dealt by the same rule, continuing
  the rotation (per-category shuffle random.Random(f"20261203-{category}-added")). Now train 12, heldout 12, test 11.
  Train added: JobShop/swv, ReactionOptimisation/reizman_suzuki_pareto. Per category (train/heldout/test):
  computing 1/1/1, operations 3/2/3, robotics 3/3/2, optics 3/3/3, physical 2/3/2.
- Noisy tasks: final candidates (and the start) are scored as the mean of 3 evaluations when comparing final
  candidates; single evaluations guide the search. Both noisy tasks are in heldout / test, so this does not apply to
  any run in this task (train only).
- Jobs: at most 6 jobs in total for the account (model server and CPU jobs included; the account's other jobs count).
  With the server (4 GPUs), "paseo" and "pw_daily" there is room for 3 CPU jobs; each packs 4 train tasks (one process
  per task, 8 concurrent evaluator calls per task, 40 cores): feng/pack.sh. squeue checked before every submission.
- Order: seed 0 of all four methods on all train tasks first (in parallel within each job), then seed 1.
- Infeasible candidates are classified (feng/bench.py infeasible_reason) from what the evaluator reports: timeout
  (timeout flag), crash (non-zero return code or no metrics), readonly_violation, constraint_violated (the evaluator
  ran and marked the candidate invalid), plus no_code / llm_error (no candidate; no evaluator call). B_oe: OpenEvolve
  iterations that produce no candidate are counted as no_candidate_iterations.

## F6 single-agent line, design doc section 8 (2026-12-05) - implementation and deviations

Code: shared core `sagraph/` (graph.py nodes/edges/patches/validation/frozen check, engine.py pass runner,
weights.py f*2^m and cross-task weights, playbook.py, planner.py, rounds.py round loop); Frontier-Eng adapter
`feng/sa/` (taskenv.py tools, evalproc.py one evaluation per process, llm.py native tool calls, agent.py node
implementations / steps / symptoms, adapter.py, run.py stage drivers). Tests: `tests/sagraph/test_core.py` (fake
model: frozen nodes never changed, rejected round leaves the graph unchanged, weights, playbook merge/rank/general,
graph file runs unchanged on a second fake task). Model server: one H200, vLLM 0.19.0 with `--enable-auto-tool-choice
--tool-call-parser openai` (FENG_EXTRA_ARGS in slurm/feng_serve.sbatch), sampling as before (temperature 1.0, top_p
1.0, reasoning medium, max_tokens 32768). The design was checked against the doc by me and by an independent review
pass; the review's blocking findings were fixed before any stage-1 run (listed at the end).

Choices where the doc leaves room, and deviations (all before any stage-1 result):
- Steps. One step = one formal evaluation. A pass that reaches the evaluate node without a candidate records a
  `no_candidate` step (it uses the step). An identical program on the same line is not re-evaluated (cached result,
  still a step); the stage-1 evaluators are deterministic (F2).
- Best tracking. Every formal evaluation that beats the best replaces it (also evaluations the agent makes through its
  evaluate tool inside a skill); the base check node replace_if_better reports whether the last evaluation did.
- Symptoms. Doc's six categories plus `no_candidate` (added: no program produced). constraint_violation is one
  category; its sub-types (evaluator message with numbers and paths masked) are shown to the planner as counts and
  examples, not as separate weighted categories. duplicate = similarity >= 0.98 (difflib on normalised code) to an
  earlier candidate of the line or its best. stagnation = this step and the 9 before it without improvement.
- try_run = the benchmark's own evaluation pipeline run on the candidate with the short time limit, in its own
  process; returns finished / crashed / exit code / wall time and redacted stdout/stderr tails. Redaction drops every
  line naming a score-like word, JSON lines and any `name = number` / `name: number` line, so the score cannot leak.
  Its wall time includes the evaluator's own work (e.g. baseline runs), not only the candidate's.
- read_task_file / list_task_files: the benchmark's agent_files plus constraints, files ending in _zh-CN removed.
- Budgets. The only hard limit is 30 tool calls in one step (counted over the whole pass, all nodes). The base skill
  allows up to 30 tool calls (no lower budget). Safety stops that are not budgets: a pass runs at most 60 node
  executions; a loop edge has max_iter <= 5; an arm stops after 10 passes in a row without a formal evaluation (a graph may legitimately
  reject a draft before evaluating it); its missing steps count as no_candidate, and an arm that did not complete
  its 10 formal evaluations cannot be selected or accepted ("the same length"); its best program is still adopted.
- Trial. Control and candidates start from deep copies of the same snapshot (best program, history, notes); arms run
  in parallel; each arm has its own sampling seeds (the control does not get the candidates' samples).
- Selection as in the doc (gain in best score within 10 steps; if no arm improved, weighted symptom rate; accept only
  if strictly better than control). Playbook effect per trial is unit-free in [-1, 1]: (cand - control) / max(cand,
  control) on the gain, or (control rate - cand rate) / max(...) on the rate, so rows from different tasks and the two
  measures can be averaged in the ranking (wins+1)/(tries+2) x mean effect.
- Continuation. The main line continues from the accepted arm (else the control), with the best program of any arm
  adopted; the next diagnosis window is that arm's 10 steps (it is the latest 10 main-line steps).
- Planner. Illegal candidates get one fix request; if the fix reply is not valid JSON, the first reply's legal
  candidates are kept. The set rules (A/B/C one each unless a replacement is explained; >= 2 of 3 on the top-2
  symptoms) are asked for in the prompt and in the fix request; a set that still breaks them is trialled anyway and
  the violation is logged (dropping legal candidates for a set rule would leave nothing to trial). A candidate aimed
  at a proposed new category that was not added (no usable rule/prompt) is dropped and logged. If the planner cannot
  be reached the round has no candidates and counts as a round without acceptance.
- Playbook use. Written from the first task's first round; the 4th candidate is the top-ranked matching entry (over
  the current symptom categories, by rank score) that has evidence from another task (doc 3: used from the second task
  on), applies to the current graph, and was not already tried as the 4th candidate on this task.
- Grouping after each stage-1 task by the planner (saved with reasons in the playbook). Stage 2: no grouping, the
  playbook copies are per run.
- Restart: a finished task is skipped; an unfinished one is rerun from scratch and the playbook is restored to its
  saved state from before that task.
- Stage 2 tasks (rule fixed before stage 1): the first heldout task of each of the first 4 categories in CAT_ORDER:
  QuantumComputing/task_01_routing_qftentangled, InventoryOptimization/finite_horizon_dp,
  Robotics/UAVInspectionCoverageWithWind, Optics/fiber_wdm_channel_power_allocation. Each run (empty / stage-1
  playbook) does its own 10 base steps, so the two runs of a task do not share a base trajectory. One task at a
  time, its two runs in parallel. If patience stops a run before 60 main-line steps, best at 60 = best at the stop
  (marked stopped_before_60).
- Usage: tokens, model calls by role, tool calls (agent / program, by tool), wall time per arm, per round, per task;
  planner calls per task. Classification-prompt and grouping calls are in calls.jsonl (role field) only.
- Evaluator CPU threads are limited to 2 per evaluation and at most 16 evaluations run at once per driver process.
- Smoke runs before stage 1 (2026-12-05, 2 steps per arm, PIDTuning and abz, results not used): the planner's
  candidates were mostly illegal (2-3 of 3 dropped per round) because of my patch language, not the planner's
  intent. Changes made then, before any stage-1 run: (a) an explicit add_edge from a node created by `insert` with
  the same outcome overrides the edge insert created (the planner wrote both); (b) a tool or skill node may have a
  single loop edge (with max_iter) instead of its seq edge - taken max_iter times in a pass, then the pass ends
  (the next step starts at the entry); (c) clearer validation messages; (d) the planner prompt has two short syntax
  examples of legal patches (a trial-run-then-repair chain and a loop back to improve after an infeasible result);
  they illustrate the patch format, the instructions still say candidates are decided for the current symptoms.
  Re-validated against the smoke replies: all 9 candidates of the corrected replies are legal under the new rules.

## F5 final results of the no-tool baselines (Parts 2/3), 12 train tasks x 4 methods x 2 seeds [run]

All 96 runs complete. Outputs: runs/feng/final_report.json (relative gain, ranks, pairs on both formulas, noise,
per-task table with last-improvement index, stagnation, wasted budget from the item-4 replay),
runs/feng/report_final_2seeds.json (per-method infeasible by reason, tokens, wall time, curves). Item 4: 462
non-timeout infeasible B_chain candidates re-evaluated with the unchanged evaluators (job 4368458, no model calls,
messages in runs/feng/replay/). Reading rule (fixed by the user): B_chain improved on the start in 24/24 runs (12/12
tasks); B_chain seed-to-seed |difference| in relative gain 0.25 (SD 0.40) is not smaller than the gaps between
methods (|mean paired difference| 0.016-0.24), so the second condition is not met. GPU: model server 4356672,
4 GPUs x 34.89 h = 139.6 GPU-hours (sacct), plus about 0.3 for smoke and measurement jobs.
- User correction (2026-12-05, during stage 1): on a single task never stop early; the "2 rounds in a row without
  acceptance" stop applies only when growing over a set of tasks. Stage 1 therefore runs 6 rounds per task (stage 2:
  5 rounds per run, no early stop). Order after the correction: PIDTuning and abz to 6 rounds, then
  holographic_multifocus and QuadrupedGait (both had stopped after 2 rounds) continue from their saved state for
  rounds 3-6 with the shared playbook as it stands. Continuation (feng/sa/adapter.py restore, sagraph/rounds.py
  prior_rounds): the main line is rebuilt from the saved step records, evaluation files and candidate files (best
  program incl. adoptions from any arm, history, seen candidates, evaluation cache, steps since improvement, curve);
  the symptom tracker is rebuilt from rounds.jsonl (window shares and targeted categories, so unresolved counts m and
  raised weights carry over); playbook entries already tried as the 4th candidate stay excluded. Checked offline
  against the saved summaries (best score identical for holographic 0.98604, Quadruped 0.022236, PIDTuning 0.15971).
  Notes: no accepted node allowed notes_write, so the main-line notes were empty; from now on the line state incl.
  notes is written after every round (line_state.json). A round interrupted by the switch is moved aside
  (roundN_aborted_*) and run again from the state after the last completed round.

## F7. Section 8 stage 1 results (run, 2026-12-06)

All four train tasks ran base 10 steps + 6 rounds x 10 steps (70 main-line steps); frozen check passed on all four.

| task | start | @10 | @30 | @50 | @70 | old no-tool 100-step best range |
|---|---|---|---|---|---|---|
| PIDTuning | 0.0366 | 0.1391 | 0.1597 | 0.1597 | 0.1597 | 0.148-0.161 |
| abz | 80.50 | 90.74 | 92.19 | 92.26 | 92.26 | 84.6-93.3 |
| holographic_multifocus | 0.3927 | 0.5885 | 0.986 | 0.988 | 0.988 | 0.42-0.988 |
| QuadrupedGait | 0.0221 | 0.0221 | 0.0222 | 0.0222 | 0.0481 | 0.18-0.34 (B_oe ~0.02) |

- 16 acceptances over 24 rounds; 5 by score gain (2 of them negligible), 11 by weighted symptom rate with all arms tied on best score. Graphs grew from 3 to 8-13 nodes.
- Playbook: 56 entries, 1 "general" (pb012). Playbook arms 21 tried / 5 accepted; fresh planner candidates 67 / 11.
- Tokens: 53.06M prompt, 16.78M completion. GPU: gpt-oss server 1 GPU x 48 h (job 4367931, ended at time limit).
- QuadrupedGait analysis: runs/feng_sa/stage1/quadruped_analysis.md. Main findings: the line anchored on lateral_distance >= 0.18, a plateau where every feasible gait scores ~0.022 (spot-checked: 132 feasible candidates there, one above 0.03); the agent read "insufficient progress" errors as instability and widened the stance; the old chains' jumps were coordinated parameter moves at lateral_distance 0.13; the base improve skill has only list/read tools (no try_run, history or notes), and trial-run results are not fed into any prompt; model-check gates never passed a candidate (deep_check 0 yes / 266 no).
- Implementation issue found: the round-5 reset prompt names `baseline/init.py`, which does not exist for this task (planner-written prompt; not changed).

## F9. Stage-2 replication (user instruction of 2026-12-22)

Rules changed before the replication runs (code + tests, tests/sagraph/test_core.py, 16 pass):
- Acceptance: the best eligible arm is accepted only if best - control >= 1% of |control| (and > control);
  a playbook "win" uses the same margin (feng/sa/adapter.py ACCEPT_MARGIN).
- Void: a new check node voids its candidate only if it gave the same verdict on every use across the whole trial,
  with at least 30 uses; decided when the trial ends (Arm.finalize_void). Before: same verdict in the first 10 uses,
  the arm stopped at once.
- Planner: asked up to 3 times while its reply has problems (was 2); a derivation that yields no legal candidate is
  derived again with a new seed up to 2 more times before the round counts (sagraph/rounds.py, lost_derivations).
- Exploration: required after a round without acceptance or when "flat" is present in the window (was: stagnation
  or flat unresolved for a round). The exploration candidate must add a node whose type/impl has not been added by
  any earlier candidate for its target symptom on this task. Interpretation (deviation to note): "node type" is read
  as the pair (type, impl), since there are only three types (tool, skill, check).
- Voided candidates and the reason are shown to the planner (symptoms section) for the rest of the task.
- tau2 keeps its earlier behaviour (defaults of the new options; tau2 search is closed).

Runs: the same 4 heldout tasks, arms empty / stage-1 playbook, 2 new seeds each (seed tags s2:<task>:<mode>:rep1/2),
5 rounds, 60 steps, never stop early. The stage-1 playbook is the one the first stage-2 run copied
(runs/feng_sa_copy/stage1/playbook.json, 2026-12-08). Deviation: the first run (seed 0) ran under the earlier rules
(any margin, void at 10 uses, 2 planner asks, the old exploration trigger); the 3-seed comparison mixes rule sets.
Hardware: whichever of A100 (aisc, 2 GPUs, one server with tensor parallel 2, weights copied to scratch) or H200
(aiscii, as the first run) starts first; model, sampling and vLLM settings otherwise unchanged.

## F10. Base-graph-only arm (user 2026-12-24)

feng/sa/baseonly.py: the 4 stage-2 heldout tasks, seeds 0, 1, 2 (seed tags s2:<task>:base:rep<i>), the base graph for
60 main-line steps through FEAdapter.base_steps (the same Arm, tools, step budget and evaluator wiring as the
replication; no rounds, planner, candidates or playbook). The tools-disabled final answer (NewtonBench M6) is not in
this code. No earlier run is equivalent: the stage-2 runs had 10 base steps then rounds, and the December B_chain runs
used the no-tool chain harness with 100 evaluations; so the 12 runs are new.
Inventory analysis (re-evaluation of the saved 0.960 candidate, no model call, run): cost score 0.927, service score
1.0 (fill rate 0.978), cadence score 1.0 (4.06 orders vs 8.0); the evaluator's maximum is 1.0, so 0.960 is the best
seen, not the maximum: a score of 1.0 needs about 1.7% lower expected cost (<= 2549 vs 2590) at a fill rate >= 0.975.

## F11. Selection-only control arm (user 2026-12-27; code ready, runs after the NewtonBench pre-check is reported)

feng/sa/selonly.py: a stage-2 growth run (10 base steps, 5 rounds of 4 arms x 10 steps from the same state, main line
continued by one arm, the best program of any arm adopted, 60 main-line steps) in which all 4 arms are the unchanged
base graph; no planner, candidates or playbook. The kept arm is the one with the best score in the round (ties:
control, then cand1..cand3). Seed tags and arm labels are those of the growth runs without playbook, so every arm uses
the sampling seeds of the corresponding growth arm. Formal evaluations per run: 210 (10 + 5 x 4 x 10).
Formal evaluations of the existing runs (one per step record over all arms; docs/feng_results/evaluations_per_run.txt,
run): base only 60; growth without playbook 140-210 (an arm that stops early, e.g. voided, has fewer steps); growth
with playbook 227-260 (a round with a playbook candidate runs 5 arms).
