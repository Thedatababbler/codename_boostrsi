# NewtonBench - implementation notes (branch newton-sa)

All numbers are marked (run) or (inferred). Instruction of 2026-12-24.

## N1. The benchmark as read from the repository (HKUST-KnowComp/NewtonBench @ 912a4ba, cloned 2026-12-24)

- Tasks: 12 domains (modules m0_gravity ... m11_heat_transfer) x law difficulty (easy / medium / hard) x system
  complexity (vanilla_equation / simple_system / complex_system) x 3 law versions (v0, v1, v2) = 324 (run: counted
  from the code). Each law version is a "metaphysically shifted" ground-truth function in modules/<m>/laws.py.
  Noise is not a task dimension but a run setting (`-n`, default 0; relative Gaussian noise utils/noise.py).
- Agent loop (utils/code_assisted_agent.py): a text protocol with tags. <run_experiment>[{...}, ...]</run_experiment>
  runs module.run_experiment_for_module per input set; the system prompt says "at most 20 sets of data per
  experiment" (not enforced in code); <python>...</python> executes code (utils/code_executor.py: in-process exec
  with a regex block list, 1 python call per turn); <final_law>def discovered_law(...): ...</final_law> submits.
  Budget: max_turns = 10; a turn ends with an experiment or an invalid action; after 10 turns the model is asked
  once more for the final law. vanilla_agent.py is the same without <python>.
- Systems: vanilla_equation returns the law's output directly (a force, a speed, ...); simple_system and
  complex_system return time series (position, velocity, ...) of a small simulated system that obeys the law, with
  "assisting laws" (F = ma, energy conservation, kinematics) stated in the prompt.
- Metrics (modules/common/evaluation.py): RMSLE of the submitted function against the ground truth on 5000 test
  points drawn log-uniformly in each module's evaluate_law with numpy's global generator and no seed (so the
  benchmark's own RMSLE varies slightly between evaluations); symbolic accuracy = an LLM judge (prompt
  SYMBOLIC_EQUIVALENCE_JUDGE_PROMPT) that compares the submitted code with the ground-truth formula extracted from
  the law's source: default judge "nemotron-ultra" = nvidia/llama-3.1-nemotron-ultra-253b-v1 through OpenRouter
  (OPENROUTER_API_KEY); run_experiments.py sets judge "gpt41" = gpt-4.1-2025-04-14 (OPENAI_API_KEY, or OpenRouter).
  So symbolic accuracy NEEDS an external judge model and key; not called here.
- Credentials: utils/call_llm_api.py runs python-dotenv load_dotenv() at import; it searches upward from its own
  folder and would load the project's .env (which holds a relay key). newton/bench.py disables load_dotenv and sets
  the key variables to empty in every process that imports benchmark code (test: test_no_credentials_loaded...).

## N2. Our adapter (deviations from the benchmark's own agent)

- Tool calls instead of tags: the skill node uses native function tools (run_experiment(experiments=[...]),
  python(code), notes_write/notes_read, history) on the same vLLM server settings as Frontier-Eng (gpt-oss-120b,
  temperature 1.0, top_p 1.0, reasoning effort medium, max_tokens 32768, --tool-call-parser openai). The benchmark's
  task prompt is shown unchanged plus a short note mapping its tags to the tools and stating the budget. The law is
  still submitted in <final_law> tags in the final answer.
- Budget: the benchmark's 10 turns become at most 10 experiment calls (<= 20 input sets each, enforced) and at most
  10 python calls per run (its 1 python call per turn); at most 30 tool calls per run in total. After the budget,
  the final request uses the benchmark's own final prompt text (M6: tools disabled).
- Python runs in a fresh process (`python -I`, 60 s, output cut at 8000 chars, key variables removed), not the
  benchmark's in-process exec; each call is a new process (state does not persist between calls; the tool
  description says so).
- Evaluation: the benchmark's module.evaluate_law, unchanged, in a separate process; numpy and random are seeded per
  task (sha256 of the task id) before the call, so the score of a law is deterministic. Primary score
  s = 1/(1 + RMSLE); a missing or non-evaluable law (RMSLE nan / error) scores 0. The judge inside evaluate_law finds
  no key and returns "not equivalent", so symbolic_equivalent from our runs is NOT the benchmark's symbolic accuracy
  and is not reported.
- Notes store: per run in the pre-check (fresh); kept along a task's main line in growth.

## N3. Symptoms (proposed; computed from our own logs and the agent's own data only)

invalid_expression, no_submission, few_experiments (< 3 experiment calls), narrow_variable (an input never varied or
a positive input spans < 1 decade), confound_not_isolated (no pair of input sets that differ in one variable only),
own_error_high (RMSLE > 0.05 of the law on the agent's own scalar measurements; vanilla_equation only, since the other
systems return time series), single_hypothesis (proxy: < 2 interpreter calls that fit or compare a model), flat
(window level over a main line; not defined for single pre-check runs). To be adjusted after reading real failures.

## N4. Splits (configs/newton_splits.json, seed 20261224)

Source domains (9): m0, m1, m2, m4, m5, m6, m7, m9, m11; unseen (3): m3_fourier_law, m8_sound_speed,
m10_be_distribution (run). Every domain: 11 train / 5 heldout / 8 test / 3 final-test (132 / 60 / 96 / 36 overall),
stratified by law difficulty and, for train, by system complexity (rule in newton/splits.py). Final-test is never
run until the user says so.

## N5. Core method changes (sagraph/design.py, behind GrowthOptions; tau2 and Frontier-Eng unchanged by default)

M1 code-assigned slots (aspect + symptom; slot mismatch, missing evidence of the aspect in the changes, or a repeat
of a rejected candidate = invalid, asked again up to 3 times); M2 slot allocation by weight, unresolved symptoms get
one more slot and a new node type, weighted task mean (selection) next to the unweighted mean; M3 replicated
decision (R = 3 seeds, mean beats control by >= 1% of |control| and >= 2 of 3 paired seed wins); M4 tried-candidate
memory in the planner prompt; M5 playbook entries store depends_on / domain / graph signature and are rewritten by
the planner for another graph or domain (original and rewritten recorded); M6 final answer with tools disabled
(tool_choice "none", then once without tool definitions). Ablations: no_weights, single_candidate, no_freeze,
no_playbook. In slot mode the earlier exploration rule (no acceptance / flat -> explore candidate) is replaced by M2b.
The aspect check is a heuristic on the patch (A: a tool node or allowed_tools; B: budget / loop parameters or loop
edges; C: prompts, check nodes, sampling settings).

## N6. Compute for the pre-check

gpt-oss-120b server: one job on 2 H200 (aiscii, as Frontier-Eng) or on 2 A100 (aisc, one server with tensor
parallel 2, scratch copies of weights and vLLM env); both are queued under one job name with --dependency=singleton
so at most one runs; the driver (CPU job) uses whichever starts and cancels the other. A100 serving of gpt-oss-120b
was not tested before (inferred risk).

## N7. No judge call, laws kept for later judging (user 2026-12-24)

The pre-check runs on the primary score only. The benchmark's evaluate_law would call its LLM judge (it sends a request
even without a key); in our evaluation process the judge function is replaced by a stub and outgoing socket
connections are disabled before the benchmark is imported, so no request can leave (test
test_evaluation_makes_no_judge_or_network_call). symbolic_equivalent is recorded as null ("not judged"). Every
submitted law is stored in runs.jsonl with task id, seed and label, for judging later with GPT-4.1 once the user names
the key variable.

## N8. Order on the GPUs (user 2026-12-24)

The H200 gpt-oss service runs the Frontier-Eng base-graph-only arm first (tau-sa worktree, feng/sa/baseonly.py, the
replication harness unchanged), then the NewtonBench pre-check. An A100 service is also queued; if it starts first it
takes the pre-check only (claim directory runs/newton/precheck.claim), and the H200 service then runs the base-only
arm alone. Only one of the two serve jobs is expected to run the pre-check.
Outcome (run): the A100 service failed at start-up (vLLM MoE library, see N10); the H200 service ran the base-only arm
(12 runs, 6.7 h), then the pre-check, whose 144 runs all failed in 16 min because the endpoint file was split on commas
only (fixed 2026-12-27, test added); the pre-check is queued again on H200.

## N9. Plan for the later stages (user 2026-12-27; recorded only, nothing started)

From the start, every growth arm in stages 1-3 gets two reference arms on the same seeds:
- base-graph-only: the base graph for the same number of main-line steps, no rounds, planner, candidates or playbook;
- "base graph run K times, best kept": K independent base-graph runs, the best final score kept, with K chosen so
  that the arm's total tokens match the growth arm's (K fixed per stage from the growth arm's measured tokens).
Reason (Frontier-Eng inventory analysis, 2026-12-27, run): a growth run there spent 140-260 formal evaluations over
all its arms against 60 for a base-only run, and much of its gain came from control arms (the unchanged base graph)
picked as the best of 4 arms; a budget-matched best-of-K reference separates that from real graph changes.

## N11. How two graphs are compared (user rule 2026-12-27; no runs yet)

Whenever two graphs are compared - a candidate against the no-change control, or any arm against another - each graph
is run from scratch on the task with R independent seeds and the means are compared. A graph is never judged by
continuing one shared trajectory and keeping the luckiest arm. The reported cost of every arm includes all of its runs.
Consequence for the core code before any NewtonBench growth run (to do): on NewtonBench, M3's R replicated trials
start each candidate and the control from the task's initial state (a fresh run of the whole graph), not from the
current main-line state; the Frontier-Eng arms (10 steps continuing the main line) do not satisfy this rule.

## N10. gpt-oss-120b on the aisc A100 nodes (2026-12-27)

The vLLM 0.19.0 environment that served Qwen3-14B on 4 A100s (same aisc partition, same nodes, driver 565) fails for
gpt-oss-120b at engine start: torch.ops._moe_C has no topk_softmax. Qwen3-14B is a dense model and never calls the MoE
library, so the same environment working for tau2 says nothing about MoE. No vLLM release ships a CUDA 12.6 wheel
(the newest CUDA version driver 565 runs) that also supports gpt-oss (0.10.0 is the last cu126 wheel), so one CPU
build of vLLM 0.19.0 from source against CUDA 12.6 / torch 2.10.0+cu126 for sm80 was started as a backup (one
attempt, user 2026-12-27), plus a 20-minute A100 probe that loads the library to read its real load error.
Probe result (run, aisct, 2026-12-27): torch and vllm/_C load and see the A100; vllm/_moe_C.abi3.so fails to load.
ldd on an EL8 node (glibc 2.28) shows why: the PyPI wheel's _moe_C needs GLIBC_2.29 (inferred to be the same on the
aisct nodes, which run driver 565 like the other EL8 nodes; the H200 nodes are EL9). So the cause is the OS, not the
driver or CUDA version. The first build job (CUDA 12.6) never started (its log path was on RDS, the node had no RDS).
It was replaced by one build of vLLM 0.19.0 from source on an EL8 node: CUDA 12.8, torch 2.10.0+cu128, GCC 12.3
(easybuild GCCcore; its libstdc++ must be on LD_LIBRARY_PATH when serving), sm80 only, env on scratch.
That build failed after 21 min while compiling the CUDA kernels; the script kept only the last 40 lines, so the root
error is lost (my mistake). Not retried (one attempt).
Route taken instead (user 2026-12-29): vLLM 0.11.0 (wheel tagged manylinux1, supports gpt-oss; torch 2.8.0+cu128),
installed with uv into /scratch/.../envs/vllm-0.11.0, no compile. Its _moe_C.abi3.so still needs exactly one symbol
from glibc 2.29, log2@GLIBC_2.29 (the 0.19.0 wheel too). Patch (deviation, our env copy only, original kept as
_moe_C.abi3.so.orig): patchelf --clear-symbol-version log2, and the GLIBC_2.29 version need marked weak
(runs/slurm/patch_moe_weak.py), so log2 binds to EL8 libm's log2 (the same function). After the patch the library
loads on an EL8 node and torch.ops._moe_C.topk_softmax exists (run). NewtonBench therefore serves gpt-oss-120b with
vLLM 0.11.0 on 2 A100 (tensor parallel 2), not 0.19.0 as Frontier-Eng; same weights, server flags and sampling
settings. All later NewtonBench stages must use the same engine version and GPU type. If the A100 test fails, the
agent model is switched to a dense Qwen model (user 2026-12-29).

## N12. Pre-check run 2 (gpt-oss-120b) and the switch to Qwen3.5-27B with SGLang (2026-12-29)

Pre-check run 2 (H200, vLLM 0.19.0, gpt-oss-120b, 38 min, 144 runs, 0 errors) (run): with interpreter mean s 0.138,
submitted 18.5%; without 0.020, submitted 5.6%. Not usable: in 119 of the 122 runs without a submission all three
final replies (normal stop, after the two reminders, and the tools-disabled request) had EMPTY content while the
reasoning (median 1,756 tokens) ended with the law worked out ("Thus law: P = k*A*delta_T/d^2 ... Provide final
function."). Inferred cause: gpt-oss writes its answer in the Harmony "final" channel; vLLM's parser for gpt-oss
returned the whole generation as reasoning and nothing as content when the model ended without a clean switch to the
final channel. Tool calls (1,288) came back fine. Archived in runs/newton/precheck_run2_gptoss_empty_content.
A100 attempt with vLLM 0.11.0 also failed (an incompatible newer transformers was installed with it).

User decision 2026-12-29: no gpt-oss and no vLLM for NewtonBench; use Qwen3.5 (or Qwen4).
- Model: Qwen/Qwen3.5-27B (dense, 27.8B, bf16, revision 81a287ca...), on scratch. Qwen4 has only a 35B-A3B MoE
  release; the dense 27B was chosen so it serves on A100 without any MoE kernel. Thinking mode on (the default).
- Engine: SGLang 0.5.9 (torch 2.9.1+cu128, transformers 4.57.1, sgl-kernel 0.3.21), env /scratch/.../envs/sglang.
  Flags from the model card: --reasoning-parser qwen3 --tool-call-parser qwen3_coder; context 131072; tensor
  parallel = GPUs of the job; --random-seed 0.
- Sampling: model card, thinking mode for general tasks: temperature 1.0, top_p 0.95, top_k 20, min_p 0,
  presence_penalty 1.5, repetition_penalty 1.0; max_tokens 32768 per call (newton/llm_config.py). A node's
  reasoning_effort is dropped (not a Qwen setting).
- Client: feng/sa/llm.py ToolLLM takes model and sampling as arguments; defaults stay gpt-oss for Frontier-Eng.
- Server, unit tests, a smoke test (one tool call and one text answer with <final_law>) and the pre-check run in one
  GPU job (slurm/newton_qwen_precheck.sbatch), because the CPU queue was full until 12-31. Two copies queued
  (2 A100 aisc, 1 H200 aiscii); the first to start takes a lock and cancels the other.
- Consequence: NewtonBench and Frontier-Eng no longer use the same model.

## N13. Stages 1 and 2: preparation (2027-01-02)

- Symptoms, tested on the 144 pre-check-2 runs (fail = s < 0.5, n = 64; success = s >= 0.999, n = 20; run):
  own_error_high 34% vs 5%; no_submission 11% vs 0%; no_fresh_check 34% vs 20% (the same ratio in H1 and H2);
  invalid_expression 3% vs 0%; few_points 5% vs 0%. Not usable (at least as frequent in successes): no_repeats
  39/45, few_forms 73/90, no_one_at_a_time 56/90, early_submit 50/75. Used: own_error_high, no_fresh_check,
  no_submission, plus the two rare ones (invalid_expression, few_points). Code: newton/symptoms2.py.
- H2 splits (configs/newton_splits_h2.json, seed 20270101, newton/splits_h2.py): 6 H2 tasks per domain (3 medium,
  3 hard); source m0 m1 m2 m4 m5 m6 m7 m9 m11, unseen m3 m8 m10; inside each source domain and difficulty 1 / 1 / 1
  train / heldout / test, i.e. 18 / 18 / 18 tasks.
- Hand-written reference graph H (newton/graphs.py hand_graph, frozen before any growth result): plan (no tools) ->
  measure (vary one variable at a time, repeats; up to 7 experiment calls) -> fit (python, at least two forms) ->
  verify (up to 3 fresh experiment calls) -> submit.
- Noise seeding: the benchmark draws noise from the global random / numpy.random generators. newton/bench.py now
  seeds both right before each experiment call, under a process-wide lock, from (task, run seed, call index)
  (newton/agent.py noise_seed). A run's noise therefore depends only on its own seed; the benchmark's code is not
  changed. Pre-checks 1 and 2 ran without this (noise not reproducible there).
- Planner / classifier client newton/relay.py: gpt-6-luna, temperature 0.6, top_p 0.95, max_tokens 32768, seed per
  call, cached; endpoint and key only from NEWTON_RELAY_BASE / NEWTON_RELAY_KEY; version check (the served model name
  of every call must equal the first one; otherwise VERSION_ABORT.txt and stop). The relay variables are removed from
  the environment of every child process (law evaluation, the agent's python).
- Stage driver newton/stages.py + adapter newton/adapter.py: every comparison runs graphs from scratch (RunStore keyed
  by graph hash, task, seed; identical graph/task/seed reused). Stage 1 selection: weighted mean s, >= 1% of the
  control's weighted mean; heldout gate p20 > 0 and mean difference > 0. Stage 2: mean >= 1% over the control, then
  beats the control on 3 new seeds. Void: same verdict on every use, >= 30 uses.
- Change to the shared loop (sagraph/rounds.py), NewtonBench only (growth_options set): a round lost to invalid
  planner output does not count toward max_rounds or patience (at most 3 such rounds per stage; logged with
  not_counted). Frontier-Eng and tau2 behaviour unchanged (their adapters do not set growth_options).
- Tests: tests/newton/test_stages.py (noise seeding, relay env and version abort, voiding, heldout gate, confirmation,
  weighted selection, a lost round through grow()). 60 tests pass (tests/newton + tests/sagraph).
