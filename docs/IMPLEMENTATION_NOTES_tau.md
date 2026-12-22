# tau2-bench (retail) for the single-agent line — implementation notes

Branch `tau-bench` (from `workflow-integration`). Every number here is marked **[run]** (measured in this
repo) or **[inferred]** (read from code/data or derived).

## T1. Setup (part 1)

- tau2-bench cloned to `third_party/tau2-bench` (gitignored), commit `768f3d8f` (2026-11-19 merge, package
  `tau2` 2.0.0). Installed with `uv sync --frozen --extra dev` into a separate env
  `/mnt/rds/VipinRDS/VipinRDS/users/yxs1432/envs/tau2` (Python 3.12.9). `tau2 check-data` OK [run].
  The benchmark's core tests: 1653 passed, 8 skipped, 1 failed (`tests/test_cli_output.py::test_help_is_only_help[--help]`,
  CLI help-text formatting; unrelated to simulation/evaluation; stopped at the first failure with -x) [run].
- **Retail domain** [inferred from data/code]:
  - 114 tasks (`data/tau2/domains/retail/tasks.json`); the repo ships its own split `train` 74 / `test` 40.
  - 15 agent tools. Change the DB (ToolType.WRITE, 7): `cancel_pending_order`, `exchange_delivered_order_items`,
    `modify_pending_order_address`, `modify_pending_order_items`, `modify_pending_order_payment`,
    `modify_user_address`, `return_delivered_order_items`.
    Read-only (READ, 7): `find_user_id_by_name_zip`, `find_user_id_by_email`, `get_order_details`,
    `get_product_details`, `get_item_details`, `get_user_details`, `list_all_product_types`. Generic: `calculate`,
    `transfer_to_human_agents`. The user simulator has no tools in retail.
  - Judging (`tau2/evaluator/evaluator.py`, EvaluationType.ALL): reward = product over the task's `reward_basis`.
    Retail: 112 tasks `["DB", "NL_ASSERTION"]`, 2 tasks `["DB"]`. DB check = replay the conversation's tool calls on
    a fresh DB and compare its hash with the DB after replaying the expected actions. NL assertions (only 40/114
    tasks actually have any; the others score 1 on that factor) are graded by an LLM judge,
    `DEFAULT_LLM_NL_ASSERTIONS = gpt-5.4-mini-2026-03-17` (reasoning_effort low) — an **external OpenAI model**.
    A conversation that does not end by agent/user stop scores 0. Expected actions are *not* matched directly
    (ACTION is in no retail reward basis).
  - Services: none beyond plain Python (in-memory pydantic DB from `db.json`, 2.8 MB). Only the NL judge needs an
    external API (and a key) — see T2.
- **Local model through the OpenAI-compatible endpoint.** vLLM 0.19.0 tool calling for Qwen3:
  `--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3` (added to the otherwise unchanged
  server flags: `--dtype bfloat16 --max-model-len 40960 --kv-cache-dtype fp8 --gpu-memory-utilization 0.90
  --enable-prefix-caching --seed 0`), same on every server, H200 only: `slurm/tau_serve_and_run.sbatch`.
- **How our code plugs in (no benchmark file is modified).** `tau/llm.py` replaces the module attribute
  `tau2.utils.llm_utils.completion` (the single LiteLLM call that tau2's `generate` makes for agent, user simulator
  and NL judge) at run time with `LocalCompletion`: local model only (anything else raises), cache, routing by task
  over N identical servers, per-conversation accounting by role. Agents are registered through tau2's registry
  (`registry.register_agent_factory`); B0 is tau2's own `llm_agent`, unchanged. Conversations are built and run with
  tau2's `build_text_orchestrator` + `run_simulation` (its loop, max_steps 200, max_errors 10, evaluator).
- **Settings.** Agent (all methods, incl. every extra model step): thinking on, temperature 0.7, max_tokens 16384.
  User simulator (fixed, never changed between methods from 2026-11-29, see T8): thinking on, temperature 0.6,
  top_p 0.95, top_k 20 (Qwen's recommended thinking-mode sampling), max_tokens 16384, plus the retry guard of T8.
  Earlier B0 runs: `b0_simthink_off` (thinking off, temperature 0, max_tokens 4096) and `b0_simthink_on_t0`
  (thinking on, temperature 0, max_tokens 16384; T7). Only the simulator's reply text, not its thinking, enters the conversation. Both get the trial seed (tau2 sets `llm_args["seed"]` of agent and user to the
  trial seed). vLLM applies Qwen3's generation_config defaults (top_p 0.95, top_k 20) to unset fields [inferred].
  Trial seeds = what `tau2 run --num-trials 4` uses with its default seed 300: `random.seed(300);
  [randint(0, 10**6) for _ in range(4)]`. Same seeds for every method (common random numbers: identical requests
  are shared across methods through the cache, e.g. every H method's first proposal at a step equals B0's call).
- **Agent tokens vs user tokens**: every call carries its role (`metadata.tau_role`, not sent, not in the key):
  agent-side roles `agent`, `agent_vote`, `h1_check`, `h2_plan`, `h3_check`; user `user`. Reported separately.
- **No task information reaches an agent.** tau2 passes `task=` to every agent factory (its GT agent uses it); our
  factory drops it. `tests/tau/test_no_leak.py` runs all methods on 6 test tasks with a scripted fake model and
  fails if any agent-side prompt contains an expected action (id, arguments, argument values ≥ 6 chars), an NL
  assertion, a communicate_info item or the simulator's hidden instructions (strings also present in the public
  policy/tool schemas are exempt); a second test checks that the detector catches a prompt with the criteria in it.
- **Cache**: key = sha256(model alias, cleaned message list, tools, tool_choice, settings incl. seed, tag
  `kvfp8-h200`); record = raw OpenAI response; first write wins across processes (lockf + link,
  `tests/tau/test_cache_race.py`, local disk and repo NFS). `tests/tau/test_replay.py`: all 6 methods × 2 tasks × 2
  trials against a fake server whose replies carry random nonces, then replayed with `--cache-only` and no server:
  identical messages, tool calls, rewards and accounting. All 5 tau tests pass [run].
- **Context limit**: if a prompt plus max_tokens exceeds 40960, the same request is resent with the answer budget cut
  to what fits; with < 1024 tokens left the conversation ends as `limit_reached`.
- **Splits** (`configs/tau_retail_splits.json`, seed 20261128, random shuffle of the 114 ids): test 40, train 30,
  heldout 30, final_test 14 (untouched). Our test split differs from the repo's own `test` split. Airline/telecom
  unused.

## T2. NL-assertion judge (decision 2026-11-28, user)

The official judge (gpt-5.4-mini, official settings unchanged) is used, with a key the user sets in the
environment; the key is never read, printed or stored by our code (`tau/score.py` only checks it is set and stops
otherwise). Conversations are scored inside the run with the DB check only (EvaluationType.ENV, no judge); the
official reward (EvaluationType.ALL = DB × NL) is computed afterwards by `tau/score.py` with tau2's own
`evaluate_simulation` on the saved trajectories. The judge is the only model allowed off-cluster
(`LocalCompletion(external_models=...)`), cached (one call per conversation grades all its assertions, as the
official code does; key = judge model + its prompt, which is a fixed function of the assertions and the rendered
trajectory; trajectory sha256 recorded in scores.jsonl). Judge calls/tokens in `judge_usage.json`.
Primary metric: official reward; also DB-only, and both on tasks with / without NL assertions
(test split: 11 of 40 tasks have NL assertions [inferred]).

LiteLLM loads a `.env` file on import unless `LITELLM_MODE=PRODUCTION`; our driver and job script set it, so no
`.env` (an empty one appeared in the repo root on 2026-11-28, not created by this work; never opened, gitignored)
is ever read.

## T3. Metrics and ending categories (fixed before any run)

Success = reward 1 (mean over trials, then over tasks). Ending of a failed conversation, first match:
`limit_reached` (max_steps / too_many_errors / timeout / context limit), `malformed_tool_call` (a tool call left
as unparsed `<tool_call>` text, a JSON-decode crash, or a tool error for an unknown tool / bad arguments),
`wrong_final_db` (DB check false), `other` (DB right but NL assertion failed, agent/user protocol errors, crashes).
Tool calls = executed agent tool calls; turns = customer messages; model calls / tokens per conversation by role.

## T4. Methods (part 3) — prompts in `tau/prompts/`, written once

See `tau/agents.py`. H1 policy check, H2 plan first (plan after the first customer message, added to the system
prompt), H3 argument check (records re-read by code with the read-only tools: order, its user, every item id), H4
= H1 then H3 on each proposal with 2 revisions in total, B1 = 3 samples per agent step, majority by exact action
(tool name + arguments, or whitespace-normalised text), ties → first sample (= B0's call). Revisions are passed
as a `<review>` block appended to the system prompt for that call (Qwen3's template allows system text only at
the start). A verdict line that cannot be parsed counts as ALLOW/MATCH. B1 is "token-matched" only nominally: it
uses about 3× B0's agent tokens; the actual ratios are reported.

## T5. Compute

H200, partition aiscii. Clarified by the user 2026-11-29: only GPU jobs count toward the 6-job / 6-GPU limit; CPU-only jobs (SV, LV on a CPU node/a CPU node, pw_daily, wrap, paseo) do not. When this work started the account already had 8 jobs (other work; 4 GPUs held), above
the 6-job limit, so nothing was submitted until the count dropped below 6; each submission uses at most 6 minus
the GPUs already held. No Farm search was running from this line of work (none was ever started).

## T6. B0 calibration (part 2) and the stop

Job 4323139: 2 × H200 (aiscii), 18 min 25 s = 0.61 GPU-h; 160 conversations (40 test tasks × 4 trials), 6051
new model calls ≈ 9.9k calls per GPU-hour over the whole job incl. server start-up [run]. All numbers [run], reward
= DB check (the official NL factor is pending the judge key; 14 of the 40 test tasks have NL assertions).

- Success (mean over trials, then tasks) 0.350; solved in all 4 trials 0.15; tasks without NL assertions 0.317
  (= official), tasks with NL 0.411 (official ≤ this). Official overall is therefore in [0.206, 0.350] [inferred].
- Per conversation: agent tokens 202k (prompt + completion, thinking included), agent calls 21.9, user-simulator
  tokens 47k, tool calls 6.7, customer turns 15.2. 0 truncated answers.
- Endings: success 56, wrong final DB 87, limit reached 15 (all max_steps), malformed tool call 0, other 2.
- The 2 "other" were a bug in our context-limit retry (tau/llm.py: an inexact 'at least N tokens' error looped
  until a variable was unbound). Fixed + tests/tau/test_context_limit.py; the 2 units are removed from
  runs/tau_retail/b0_simthink_off/checkpoint.jsonl (kept in checkpoint.with_crashes.jsonl) and will re-run from the cache.
- Benchmark data warnings seen: some expected actions fail on the DB ("Error in golden actions
  find_user_id_by_email ... User not found", "get_product_details ... Product not found") — tau2's own data.

Step 8 (runs/tau_retail/b0_simthink_off/simulator_faults_first10.md): of the 6 failures among the first 10 tasks (trial 0), 3
are caused by the simulator (50%; 4/6 if the mixed case counts). The dominant simulator defect with our fixed
settings (Qwen3-14B, thinking off, temperature 0): it does not emit ###STOP### after the task is done and trades
goodbyes with the agent until max_steps; 14 of the 15 max_steps endings are such loops and 5 of those had the
correct final DB. **Step 9 stop rule met (simulator faults > 20% of failures): part 3 not started.**

## T7. Simulator thinking on (decision 2026-11-28, user)

After the step-9 stop the user chose: simulator thinking on (still the local Qwen3-14B, temperature 0, the same for
every method from now on), B0 rerun on the same 40 tasks x 4 trials; the old run is kept unchanged as
`runs/tau_retail/b0_simthink_off` (+ `b0_simthink_off_with_crashes`). tau2's simulator prompt and the step limit
(200) are unchanged. **Deviation**: the simulator's max_tokens is raised from 4096 to 16384 (the agent's value) so
its thinking is not cut off; nothing else changed. Go/no-go rule given by the user: go on to part 3 only if simulator
faults are <= 20% of the failures in the same 10 conversations (task ids 2..26, trial 0) and <= 5 of 160
conversations end in a goodbye loop; otherwise stop (no further simulator settings or prompt changes).

Goodbye loop (`tau/loops.py`, rule fixed on the old run before the new one finished): a step-limit ending whose last
20 messages have no tool call and >= 75% farewells (regex in the file); final DB re-checked with tau2's
EnvironmentEvaluator on the saved trajectory. On the old run the rule gives 15 step-limit endings, 15 loops, 5 with
the correct DB [run] (my hand count in T6 was 14 loops; the 5 correct-DB cases are the same).

### T7 result: B0 with simulator thinking on — go/no-go rule NOT met, part 3 not started

Job 4324333: 4 x H200 (aiscii, an H200 node), 10 min 56 s = 0.73 GPU-h; 160 conversations, 2138 new model calls
(~2.9k calls per GPU-hour incl. start-up; fewer calls because conversations are much shorter) [run]. Same server
flags as before (server_config.txt). Reward = DB check (official NL factor pending the judge).

| B0 | sim thinking off (b0_simthink_off) | sim thinking on (b0_simthink_on_t0) |
|---|---|---|
| success (DB) | 0.350 | 0.381 |
| solved in all 4 trials | 0.15 | 0.23 |
| tasks without NL (official) | 0.317 | 0.317 |
| tasks with NL (DB only) | 0.411 | 0.500 |
| agent tokens / conv | 202k | 64.6k |
| agent calls / conv | 21.9 | 9.0 |
| simulator tokens / conv | 47k | 9.5k |
| simulator calls / conv | – | 4.4 |
| tool calls / conv | 6.7 | 5.1 |
| customer turns / conv | 15.2 | 3.9 |
| endings: success / wrong DB / limit / malformed / other | 56 / 87 / 15 / 0 / 2 | 61 / 74 / 0 / 0 / 25 |
| step-limit endings / goodbye loops / loops with correct DB | 15 / 15 / 5 | 0 / 0 / 0 |

All [run]. The 25 "other" are all simulator crashes: the simulator's thinking at temperature 0 repeats itself until
max_tokens 16384 (25 of 697 simulator calls ended with finish_reason=length, 0 agent calls), the reply text is empty
and tau2 raises "UserMessage must have either content or tool_calls"; 19 tasks, 6 of the 25 conversations on tasks
with NL assertions; no trajectory is saved (reward 0, also for the official score). Simulator faults among the 10
pre-chosen conversations: 4 of 7 failures (57%; 5/7 if task 9 counts) —
runs/tau_retail/b0_simthink_on_t0/simulator_faults_first10.md. Over all 160: 25 of 99 failures (25%) are these
crashes alone [run]. Goodbye loops: 0 of 160 (rule met). Simulator faults <= 20%: not met -> stop (user rule: no
further simulator settings or prompt changes on my own).

## T8. Simulator thinking on, temperature 0.6 + retry guard (decision 2026-11-29, user)

The run of T7 is renamed `runs/tau_retail/b0_simthink_on_t0` (contents unchanged). Simulator from now on, for every
method: thinking on, temperature 0.6, top_p 0.95, top_k 20 (sent in extra_body; vLLM reads it), max_tokens 16384,
the trial seed. Guard in our wrapper (`tau/llm.py`, `_bad_sim_reply`; tau2 unchanged): a simulator reply with no
text and no tool call ("empty"), or one stopped by max_tokens inside its thinking ("cut_in_thinking"), is retried
with seed+1, then seed+2 (at most 2 retries, each its own cached request); every retry goes to
`<run>/sim_retries.jsonl` and the conversation's events (`sim_retries` in checkpoint.jsonl); all attempts count in
the simulator's tokens. If the last retry also fails the empty reply goes to tau2, which ends the conversation as
before (simulator crash). Test: `tests/tau/test_sim_retry.py`. Go/no-go (user): simulator faults <= 20% of the
failures in the same 10 conversations, <= 3 of 160 crashes, <= 5 of 160 goodbye loops -> part 3; otherwise stop.

### T8 result: go/no-go rule NOT met (1 of 3), part 3 not started

Job 4324606: 4 x H200 (aiscii, an H200 node), 10 min 26 s = 0.70 GPU-h, 2310 new calls (~3.3k per GPU-hour incl.
start-up) [run]. Reward = DB check (official NL factor pending the judge).

| B0 | sim off, T=0 (b0_simthink_off) | sim on, T=0 (b0_simthink_on_t0) | sim on, T=0.6 + guard (b0_simthink_on_t06) |
|---|---|---|---|
| success (DB) | 0.350 | 0.381 | 0.469 |
| solved in all 4 trials | 0.15 | 0.23 | 0.23 |
| tasks without NL (= official) | 0.317 | 0.317 | 0.385 |
| tasks with NL (DB only) | 0.411 | 0.500 | 0.625 |
| agent tokens / conv | 202k | 64.6k | 69.9k |
| agent calls / conv | 21.9 | 9.0 | 9.8 |
| simulator tokens / conv | 47k | 9.5k | 7.9k |
| simulator calls / conv | n/a | 4.4 | 4.7 |
| tool calls / conv | 6.7 | 5.1 | 6.2 |
| customer turns / conv | 15.2 | 3.9 | 4.7 |
| endings success / wrong DB / limit / malformed / other | 56/87/15/0/2 | 61/74/0/0/25 | 75/85/0/0/0 |
| simulator crashes | 0 (2 crashes were our retry bug) | 25 | 0 |
| simulator retries | - | - | 1 (cut_in_thinking, recovered at seed+1) |
| step-limit endings / goodbye loops / loops with correct DB | 15/15/5 | 0/0/0 | 0/0/0 |
| GPU-h | 0.61 (2 GPUs) | 0.73 (4) | 0.70 (4) |

All [run]. Gate: crashes 0 <= 3 (met), goodbye loops 0 <= 5 (met), simulator faults among the failures of the 10
pre-chosen conversations 1 of 3 = 33% > 20% (not met; runs/tau_retail/b0_simthink_on_t06/simulator_faults_first10.md;
the verdict rests on task 8, which also has an agent share). Stopped as instructed.

## T9. NL judge: deepseek-v4-flash through the user's endpoint (decision 2026-11-29, user) — a deviation

The user put OPENAI_API_KEY and OPENAI_BASE_URL (an OpenAI-compatible proxy) in the repo's `.env` and asked to use
them. tau2's default judge `gpt-5.4-mini-2026-03-17` is not served there (HTTP 503 model_not_found, also for
`gpt-5.4-mini`, on both the chat and responses endpoints) [run]; gpt-5.5 works but the user found it too expensive;
the user chose `deepseek-v4-flash` (served as `deepseek-v4-flash-0731`, thinking model; returns valid JSON for the
judge's format; accepts reasoning_effort) [run]. `tau/score.py --judge-model openai/deepseek-v4-flash` replaces the
module attribute of tau2's NL evaluator at run time (tau2's files, judge prompt and arguments - reasoning_effort
low - unchanged); endpoint = OPENAI_BASE_URL + /v1; the key is exported from `.env` into the scoring shell only
(`set -a; . ./.env; set +a`), never printed, logged or written anywhere by our code. Every score row and
judge_usage.json record the judge. **Consequence**: the reward is "DB x NL (deepseek-v4-flash judge)", not tau2's
official reward; it is comparable across our methods (same judge for all), not with published tau2 numbers (which
were never comparable here anyway: Qwen3-14B simulator instead of gpt-4.1, our own split). tau2 logs a harmless
"LLM Provider NOT provided" error from its cost lookup for this model (cost is not used).

B0 (b0_simthink_on_t06) graded [run]: 56 judge calls (55 new + 1 from the one-conversation test), 153,861 prompt +
29,791 completion tokens. DB x NL success 0.412 (DB only 0.469); solved in all 4 trials 0.17 (DB only 0.23); tasks
with NL assertions 0.464 (DB only 0.625); tasks without NL 0.385 (judge-free). Endings with the judge: success 66,
wrong DB 85, other 9 (= DB right, NL assertion failed).

## T10. Part 3 started (decision 2026-11-29, user)

The user replaced the "<= 20% of failures" gate (badly specified for 3 failures) with "simulator faults in at most
2 of the 10 pre-chosen conversations" (b0_simthink_on_t06: 1 -> met); the other conditions still apply: B0 DB
success 0.469 in [0.10, 0.80] (met), malformed tool calls 0 (met). Part 3 runs with the b0_simthink_on_t06 simulator
and the same seeds/cache, so every method's first proposal at a step equals B0's call where the prefix agrees:
job 4325874 (3 GPUs) B1_vote3 + H2_plan_first -> runs/tau_retail/part3_t06_a; job 4325875 (3 GPUs) H1_policy_check +
H3_arg_check + H4_policy_arg_check -> runs/tau_retail/part3_t06_b (account at 6 jobs / 6 GPUs after submission).

Added for the final report (not a gate): every failed B0 trial-0 conversation of all 40 test tasks classified
(runs/tau_retail/b0_simthink_on_t06/simulator_faults_trial0_all40.md): 19 failures (DB x NL), 3 simulator-caused
(tasks 8, 41, 87; 16%), 16 agent-caused (5 with a simulator contribution) [run, read by Claude]. Part 3 results are
reported on all 40 tasks and with tasks 8, 41, 87 excluded for every method (`tau.analyze --exclude-tasks 8,41,87`).

## T11. Part 3 results (all [run]; reward "official" = DB x NL with the deepseek-v4-flash judge, T9)

Jobs 4325874 (3 x H200, 21 min 35 s = 1.08 GPU-h; B1_vote3 + H2) and 4325875 (3 x H200, 25 min 33 s = 1.28 GPU-h;
H1, H3, H4); 0 crashes, 3 simulator retries (one cached request of task 96 shared by H1/H3/H4, recovered), 0
step-limit endings. With B0 (0.70 GPU-h): 3.05 GPU-h, 10,025 new model calls (~3.3k / GPU-h). Judge: 280 calls for
the two Part 3 runs, 118 new (identical trajectories are graded once). Tables: runs/tau_retail/part3_report/
all40.json and excl_simfault.json (`tau.analyze --run b0 --run part3_a --run part3_b [--exclude-tasks 8,41,87]`).

All 40 tasks (per conversation: agent tokens / agent calls; success = mean over 4 trials, then tasks):

| method | DBxNL | all-4 | DB only | agent tok | agent calls | sim tok | endings succ/wrongDB/limit/malf/other (DBxNL) |
|---|---|---|---|---|---|---|---|
| B0 | 0.412 | 0.17 | 0.469 | 69.9k | 9.8 | 7.9k | 66/85/0/0/9 |
| B1_vote3 | 0.431 | 0.23 | 0.469 | 213.4k | 29.4 | 7.2k | 69/85/0/0/6 |
| H1_policy_check | 0.463 | 0.20 | 0.506 | 91.8k | 13.2 | 8.7k | 74/79/0/0/7 |
| H2_plan_first | 0.438 | 0.23 | 0.463 | 72.3k | 10.6 | 7.3k | 70/86/0/0/4 |
| H3_arg_check | 0.438 | 0.17 | 0.475 | 80.7k | 11.7 | 8.0k | 70/83/0/1/6 |
| H4_policy_arg_check | 0.469 | 0.20 | 0.512 | 97.0k | 14.3 | 8.6k | 75/78/0/0/7 |

Paired per-task differences, DB x NL (percentile bootstrap over 40 tasks, 4000 resamples, seed 0; 90% interval,
one-sided p10 = 10th percentile; win/tie/loss over tasks):

| pair | diff | 90% CI | p10 | W/T/L |
|---|---|---|---|---|
| H1 - B0 | +0.050 | [+0.013, +0.087] | +0.019 | 8/30/2 |
| H2 - B0 | +0.025 | [-0.031, +0.081] | -0.019 | 11/22/7 |
| H3 - B0 | +0.025 | [+0.006, +0.044] | +0.013 | 4/36/0 |
| H4 - B0 | +0.056 | [+0.019, +0.094] | +0.025 | 9/29/2 |
| H1 - B1 | +0.031 | [-0.025, +0.087] | -0.013 | 8/26/6 |
| H2 - B1 | +0.006 | [-0.044, +0.062] | -0.037 | 8/24/8 |
| H3 - B1 | +0.006 | [-0.031, +0.050] | -0.025 | 6/28/6 |
| H4 - B1 | +0.037 | [-0.019, +0.094] | -0.006 | 8/27/5 |

DB only: H1-B0 +0.037 [+0.000, +0.075]; H2-B0 -0.006 [-0.069, +0.056]; H3-B0 +0.006 [-0.013, +0.025]; H4-B0 +0.044
[+0.013, +0.081]; vs B1: H1 +0.037 [-0.013, +0.094], H2 -0.006, H3 +0.006, H4 +0.044 [-0.006, +0.100].

Excluding the B0-simulator-fault tasks 8, 41, 87 (37 tasks), DB x NL: B0 0.432, B1 0.466, H1 0.466, H2 0.466, H3
0.459, H4 0.473. H1-B0 +0.034 [+0.000, +0.068] p10 +0.007 (6/29/2); H2-B0 +0.034 [-0.020, +0.095] (10/21/6); H3-B0
+0.027 [+0.007, +0.047] p10 +0.014 (4/33/0); H4-B0 +0.041 [+0.007, +0.081] p10 +0.014 (7/28/2); every H - B1 interval
contains 0 (H1 +0.000, H2 +0.000, H3 -0.007, H4 +0.007).

Tasks with / without NL assertions (14 / 26), DB x NL: B0 0.464 / 0.385, B1 0.554 / 0.365, H1 0.464 / 0.462, H2
0.429 / 0.442, H3 0.500 / 0.404, H4 0.482 / 0.462; DB only on the 14 NL tasks: B0 0.625, B1 0.661, H1 0.589, H2
0.500, H3 0.607, H4 0.607.

Checker activity: H1 asked for a revision on 188 of 340 checked WRITE proposals (55%); H3 on 63 of 254 (25%); H4: H1
part 193 of 348, H3 part 6 of 155. The one malformed tool call: H3, task 98 trial 0, called a non-existent tool
`create_order`. Caveats [inferred]: 8 comparisons x 2 metrics, no multiplicity correction; 40 tasks; intervals over
tasks only (trial noise inside a task is averaged, not resampled); the judge is not tau2's official one.

## T12. Boosting search over hook workflows (user plan 2026-11-29) — design, fixed before any search result

Fixed for everything: the b0_simthink_on_t06 simulator, the agent settings, the deepseek-v4-flash judge (labelled).
Fitness and acceptance: DB-only success (EvaluationType.ENV), mean over trials; no workflow step and no search
decision uses the judge or a task's expected end state (the agent side never receives the task: tau.hooks factory;
tests/tau/test_hooks.py runs the leak check on hook workflows covering every step).

Representation (`tau/hooks.py`). Workflow = B0 + ordered hooks (trigger, step, params, scope), at most 5, no
(step, trigger) pair twice; order matters only among hooks of one trigger (canonical order: by trigger, stable).
Legal (step, trigger) pairs — my choice, the plan does not fix them:
  plan: after_first_user_message; request_tracker: after_first_user_message, after_tool_result,
  before_reply_to_user, before_ending; policy_check, arg_check, confirm_guard: before_write_call; vote(n):
  before_write_call, before_reply_to_user; reflect: after_tool_result.
Params: max_rev in {1,2,3} for policy_check / arg_check / confirm_guard / request_tracker (= how many times the hook
may revise / ask / block per agent turn); n in {3,5} for vote. Defaults when added: max_rev 2 for H1/H3 (as in
Part 3), 1 for confirm_guard and request_tracker, n 3. Scope: before_write_call steps and reflect only; any
non-empty strict subset of the 7 write tools (None = all). Prompts (written once): request_tracker.md,
confirm_guard.md, reflect.md, confirm_note.md, tracker_block_note.md; H1/H2/H3 prompts unchanged.
"Ending" (no such event exists for a tau2 agent, my definition): a transfer_to_human_agents call, or a text reply
matching a closing phrase (CLOSING in tau/hooks.py). A revision restarts the hook pass for the new proposal (at most
8 passes per turn); vote runs once per hook per turn; reflect's text is shown for the next proposal only.
Firing / change rates are logged per hook (`changed` = the proposal was replaced: REVISE/MISMATCH, confirmation
asked instead of the write, ending blocked, vote majority != first sample; plan, reflect and tracker updates are
context-only and have no change rate).

Search (`tau/search.py`): edits = add / remove / params / scope (narrow: random strict subset; widen: random strict
superset or all) / swap (two hooks of one trigger); one random legal candidate per edit kind per step, deduped by
structure over the whole search (a structure is evaluated at most once per search). Edits act on the whole hook
list in both searches (deviation from the Farm design's frozen fragments: a hook list has no prefix state to
freeze, so "stages" here are the rounds with re-weighting, the heldout gate and fresh seeds).
- boost (seeds 0, 1, 2): per round at most 2 greedy steps (a step is taken only if its best candidate beats the
  current fitness by > 0.005, boost/common.py min_gain); fitness = sum_i w_i * success_i - lam * agent tokens per
  conversation / 1000 (agent tokens include every hook call), w = 1/(0.1 + success_i of the current workflow) capped at
  5x the mean, normalised (boost/common.py residual_weights with g = per-task success). Round accepted iff the
  one-sided 10th percentile (percentile bootstrap, 2000 resamples, seed 0) of the paired per-task heldout gain > 0; then
  heldout is re-run with fresh trial seeds and that number is carried; a round with no train-improving candidate or
  failing the gate is a rejection: fresh train and heldout seeds are drawn and the current workflow re-evaluated.
  5 rounds max, patience 2.
- global (no-stage ablation, seeds 0, 1, 2): from B0, greedy steps over the whole list with the same candidate
  generator, unweighted train success - lam * tokens, base trial seeds, until no candidate gains > 0.005 or the
  number of train candidate evaluations reaches that of boost with the same seed (boost/global_search.py).
- lam auto (boost/common.py calibrate_lam, hand workflow = H4): lam = 0.02 * 1000 / (H4 - B0 agent tokens per
  conversation on the first 8 train tasks x 4 base seeds), i.e. H4's extra cost = 0.02 success.
- prep: B0 on train + heldout (base seeds = the test seeds, transcripts saved for the failure-type reading), H4 on
  the first 8 train tasks, B0 on train with a second seed set (train-fitness noise).
Jobs: prep, then one job per seed running boost then global ("pair"), then the test job; evaluations are stored
(<out>/evals.jsonl) and every call cached, so a restarted job replays exactly (tests/tau/test_hooks.py).

### T12 prep results and the failure-type reading (before any search result was looked at)

prep job 4325988: 4 x H200, 21 min 0 s = 1.40 GPU-h, 392 conversations, 5846 new calls [run]. B0 DB-only success:
train 0.342, heldout 0.400 [run]. lam = 0.00098 per 1k agent tokens (H4 91.9k vs B0 71.6k tokens per conversation on
the first 8 train tasks) [run]. Train-fitness noise (B0 on train, two seed sets): 0.342 and 0.342; per-task
difference SD 0.25, mean |diff| 0.167, one-sided p10 of the mean -0.058, W/T/L 9/15/6 [run].

Failure types of the 39 failed B0 trial-0 conversations (train 20 / heldout 19; DB check < 1; cache only), saved in
docs/tau_results/failure_types_b0_train_heldout_trial0.md [run, read by a Claude subagent with types defined by me,
spot-checked]: simulator_fault 6/7 = 13; missed_part_of_request 3/4 = 7; acted_without_confirmation 1/6 = 7;
wrong_item_or_variant 3/2 = 5; wrong_tool_or_target 3/0 = 3; gave_up_or_transferred 3/0 = 3; policy_violation
1/0 = 1; other 0. The simulator-fault share here (33%) is higher than my test-split reading (3/19 = 16%).

### T13 search results and test (all [run] unless marked)

Search jobs 4326000 / 4326001 / 4326002 (seeds 0 / 1 / 2, boost then global, 2 x H200 each): 1:44:39, 1:39:39,
1:19:54 = 9.47 GPU-h; 5160 new conversations, 31408 new calls (boost 1560 / 1680 / 1080 conversations, 7 / 8 / 4
train candidate evaluations). No judge calls (search fitness is DB-only).
- boost, every seed: 2 rounds, both rejected (heldout p10 <= 0), patience 2 reached, final workflow = B0 (no hooks).
  s0: r0 reflect@after_tool_result (heldout +0.017, p10 -0.017, 6/20/4); r1 confirm_guard(max_rev=1)@before_write_call
  (heldout -0.167, p10 -0.233, 2/15/13). s1: r0 arg_check(2)@before_write_call ; request_tracker(1)@after_tool_result
  (-0.050, p10 -0.117, 9/10/11); r1 policy_check(2)@before_write_call (+0.017, p10 -0.008, 4/24/2). s2: r0 reflect
  (as s0, same trial seeds and cache); r1 no train-improving candidate (vote(3)@before_reply_to_user fit -0.022 <
  B0 0.035).
- global (no-stage ablation): s0 plan@after_first_user_message (2 evaluations), s1 B0 (1 evaluation: reflect did not
  beat B0 on unweighted fitness), s2 policy_check(max_rev=2)@before_write_call (4 evaluations). It stops at the first
  step with no candidate gaining > 0.005 (rule as written in T12), so it used fewer train evaluations than boost
  for s0 (2 vs 7) and s1 (1 vs 8); the budget is equal as a cap, not as spending. Not rerun.
- B0 train success over the trial-seed sets the search drew (same workflow): 0.342, 0.342 (prep noise set), 0.267,
  0.375, 0.358; heldout 0.400, 0.392, 0.342, 0.342.
Test job 4326671 (4 x H200, 13:23 = 0.89 GPU-h): ABL_s0 and ABL_s2 on the 40 test tasks x 4 base seeds; 0 new
calls and 0 new judge calls: the hook versions of plan and policy_check send exactly the requests H2 and H1 sent, so
ABL_s0 = H2_plan_first and ABL_s2 = H1_policy_check conversation for conversation. Boost s0-s2 and ABL_s1 are B0
and use the B0 run as it is. Tables: runs/tau_retail/search_report/{all40,excl_simfault}.json (tau/search_report.py).
Total for this task: 11.76 GPU-h (prep 1.40 + search 9.47 + test 0.89); judge calls 112 for the test run, all cached.

### T14 measurement check (user plan 2026-12-03): simulator pilot, positive control, what the steps do

Code (no change to the gate, the hook library, any prompt, tau2's evaluation, simulator prompt or step limit):
- tau/run.py --user-model / --allow-external-user: the user simulator through the judge's proxy (OPENAI_BASE_URL from
  the environment, key read by LiteLLM only, never printed / logged / written; run_config records only the model and
  sampling). Sampling where the API takes it: temperature 0.6, top_p 0.95, max_tokens 16384, trial seed; top_k and
  the Qwen thinking switch do not apply (deviation from the local simulator, unavoidable). Same empty-reply retry guard;
  external simulator calls metered as role "user" and cached; transient proxy errors retried (6 tries) instead of
  scored. Agent local. --seeds: explicit trial seeds (cache-only replays of search evaluations).
- tau/power.py (Part B tables + gate power), tau/hook_divergence.py (Part C).
Part A [run]: job 4347885 (1 x H200, 13:17), B0 on heldout x 4 base seeds with deepseek-v4-flash as simulator:
DB-only 0.517 (local simulator, same seeds: 0.400), all-4 0.267 (0.133); simulator 9027 tokens and 6.19 calls per
conversation (local 9291, 4.90); 743 simulator calls, 1,083,267 tokens in total, 0 retries; 1 crash (task 52 trial 2,
empty agent message). Trial-0 failures 9/30 (local 19/30); simulator_fault 0/9 (1/9 if task 52 counts; local 7/19),
docs/tau_results/failure_types_pilot_sim_dsv4flash_heldout_trial0.md [run, read by a Claude subagent, 45 and 52
spot-checked]. The simulator was not switched for anything else.
Part B [run]: job 4347884 (4 x H200, 1:18:24), B0 / H1 / H4 on heldout x 16 seeds (trial_seeds(16), prefix = base
seeds; the 120 existing B0 conversations came from the cache unchanged: 120/120 equal to the search prep). DB-only
B0 0.371, H1 0.383, H4 0.381. H4 and H1 differ in reward in 1/480 conversations. Task 83 trial 1 crashes in all three
methods (empty agent message). Tables and power: runs/tau_retail/posctl_heldout16/power.json, copied to
docs/tau_results/posctl_heldout16_power.json.
Part C [run, cache only, 0 new calls]: replays in runs/tau_retail/partC_replay/{base,confirm} (train, the seeds the
search used); divergence.json there. confirm_guard's confirmation turn is generated with tools disabled; Qwen then
writes the tool call as text ("<tool_call>{...}</tool_call>") in 20/120 confirm_guard conversations (18 failed), 0 in
B0 and every other step: the simulator answers as if it were the tool, so the write never happens. Not fixed here
(user: no library change in this task).
GPU-hours this task: 5.45 (5.23 + 0.22) [run]. Judge calls: 0.

### T15 decisive check (user plan 2026-12-03): deepseek-v4-flash simulator, train + heldout x 8 trials

Setup [run]: job 4350006 (4 x H200, 1:33:25 -> 6.23 GPU-hours). Agent local Qwen3-14B (unchanged); user simulator
deepseek-v4-flash through the judge's proxy, the T14 code path and key handling (environment only; grep for the key in
the run directory, slurm log, tau/ and docs/: 0 files). 60 tasks (train 30 + heldout 30) x trial_seeds(8) (prefix =
base seeds), the same seeds for all methods. Methods B0, H3_arg_check (arg_check alone), H1_policy_check,
H4_policy_arg_check; no step or prompt changed; confirm_guard / reflect / plan / request_tracker not run. DB-only, no
judge. The 120 B0 heldout conversations of the T14 Part A pilot came from the cache unchanged (120/120 equal).
Decision rule fixed by the user before the run: keep tau2 retail only if some method beats B0 by >= 0.03 with p10 > 0
at 8 trials and B0's split-half (4 vs 4) 90% interval contains 0. Result [run]: both conditions hold -> tau2 retail
stays. No trials or tasks were added. Analysis: tau/decisive.py -> docs/tau_results/decisive_dsv4_60x8.json.
DB-only success @8: B0 0.527, arg_check 0.579, H1 0.608, H4 0.613. H - B0 @8: arg_check +0.052 [+0.025, +0.081] p10
+0.031 (18/38/4); H1 +0.081 [+0.037, +0.127] p10 +0.048 (27/20/13); H4 +0.085 [+0.042, +0.131] p10 +0.050
(27/20/13). B0 split-half 4 vs 4: -0.037 [-0.104, +0.029]. Crashes: tasks 52 trial 2 and 51 trial 5, all four methods
(empty agent message), counted as failures. Simulator retries 0.
Simulator faults among B0's failed trial-0 conversations: 0/24 [run; train 15 in
docs/tau_results/failure_types_decisive_dsv4_train_trial0.md (Claude subagent, 57 and 106 spot-checked), heldout 9 =
T14 pilot table, identical conversations]; ambiguous: 52 and 45 (heldout), 106 (train).
Simulator: 11,945 calls / 17,353,336 tokens over all 1,920 conversations; sent in this run (minus the 120 cached
pilot conversations) 11,202 calls / 16,270,069 tokens [inferred by subtraction].

## T16. Second boosting search (user plan 2026-12-05) — design, fixed before any search result

Fixed for everything: agent local Qwen3-14B with the earlier settings (tau/run.py AGENT_ARGS, same servers); user
simulator deepseek-v4-flash through the T14 code path (EXT_USER_ARGS; OPENAI_API_KEY / OPENAI_BASE_URL exported from
the repo's `.env`, which the user set up, into the job's shell only with `set -a; . ./.env; set +a`; never printed,
logged or written by our code); DB-only reward (EvaluationType.ENV) as fitness and primary metric; no judge. No change
to tau2's evaluation, simulator prompt or step limit (200); final-test tasks never run.

Library (tau/hooks.py LIBRARY; the old steps stay in the code for the earlier results, but the search draws only
from this):
- kept: policy_check (H1 prompt), arg_check (H3 prompt), vote with n = 3 at before_write_call only;
- confirm_guard fixed: (1) the confirmation turn keeps the tools enabled (before: none, and Qwen wrote the call as
  text in 20/120 confirm_guard conversations, T14 Part C); (2) it passes without the model check when the customer's
  latest message is a plain confirmation (AFFIRM: yes / sure / correct / confirm / proceed / go ahead / process it /
  ok ...) and the agent's text message right before it names every identifier-like argument of the proposed call
  (order / item / payment ids, address lines with digits; "#" ignored). Otherwise the model check (prompt unchanged)
  runs as before. Tests: tests/tau/test_hooks_v2.py reproduces the old failure (no tools -> the call comes back as
  text) and checks the fixed turn returns a real tool call; the already-confirmed pass, positive and negative.
- prefetch (new, a tool step, no model call; my reading of the plan): at after_tool_result, once the customer is
  identified (a successful find_user_id_by_email / _by_name_zip result), the program calls get_user_details and
  get_order_details for each of the user's orders (at most 12); at before_write_call, get_order_details for the order
  the call names and get_product_details for the products of the items it names (item_ids / new_item_ids, through the
  order's items and get_item_details). Results go into a <prefetched_records> block appended to the agent's system
  prompt (not as tool messages, so tau2's trajectory and evaluation are untouched); at before_write_call the agent
  proposes again once per turn if anything new was fetched (changed = the new proposal differs). Scope only at
  before_write_call.
- calc_first (new): before a write involving a refund or a price difference (cancel_pending_order,
  return_delivered_order_items, exchange_delivered_order_items, modify_pending_order_items; scope can narrow this),
  if no calculate call was made since the last write call (or the start), the write is replaced by a new proposal
  with tau/prompts/calc_first_note.md (use calculate, tell the customer the result first); max_rev in {1,2,3},
  default 1. Code-only condition, no model check.
- dropped from the search: reflect, plan, request_tracker.
Edits (add / remove / params / scope / swap), scope by write tool and the 5-hook limit as before.

Search (tau/search2.py), seeds 0 and 1:
- trial seeds trial_seeds(8) for every workflow on train and heldout (= the T15 seeds: B0, arg_check and
  policy_check conversations come from the cache, checked: 6/6 identical rewards in a cache-only replay through the
  new driver); extension seeds trial_seeds(16)[8:]. The same seeds are used in every round (no fresh draws; the plan
  asks for the same seeds for candidate and current).
- boost: up to 4 rounds, patience 2. Round: the current workflow on train -> residual weights as T12 (1/(0.1 + g)
  capped at 5x the mean, normalised); up to 4 structurally distinct candidates (one random legal edit each, edit
  kind drawn uniformly; no structure evaluated twice in a search) scored on train with fitness = weighted DB success
  (no token term: the plan says DB-only reward as fitness; the earlier lam term is dropped); the best (ties: first
  drawn) goes to heldout against the current workflow, paired per task on the same 8 seeds. Gate: p10 = one-sided
  10th percentile of the mean paired gain (percentile bootstrap over tasks, 2000 resamples, seed 0). p10 > +0.02:
  accept; p10 < -0.02: reject; otherwise both get the 8 extension seeds once and the round is decided at 16 trials
  (accept iff p10 > 0). My reading of the overlap in the plan: every p10 in [-0.02, +0.02], small positive ones
  included, is decided at 16. The best candidate goes to heldout even if it does not beat the current workflow on
  train (the plan: "the best one goes to heldout").
- global (no-stage ablation): the same library, candidate generator and rng seed string as boost (its first candidate
  set is boost's first set, checked in the smoke test), unweighted train success, greedy over the whole hook list from
  B0 (moves when the best new candidate beats the current train success); it stops after exactly as many train
  candidate evaluations as boost with the same seed (unlike T13, it does not stop early). Its final workflow then has
  to pass the same heldout gate against B0; if it fails, the ablation's result is B0.
- logs: <out>/{boost,global}_s<seed>/{candidates,rounds}.jsonl, result.json, evals.jsonl.
Test (after the search): 40 test tasks x trial_seeds(8), deepseek simulator, same seeds for all: B0, arg_check alone
(H3_arg_check), H1, H4, boost s0 / s1 results, global s0 / s1 results (tau/run.py; hook workflows via --workflows).
Earlier test runs (local simulator) are not reused.
Jobs: one 4-GPU job runs both seeds at once (tau/parallel.py: two driver processes sharing the 4 servers, 96
concurrent conversations each); then the test job. At most 6 jobs / 6 GPUs for the account, counting jobs already
there.

### T16 run status (2026-12-05) [run]
- Job 4367915 FAILED after 7:03 h (exit 1, both seeds): in the no-stage ablation phase (global_s0 at step >= 1,
  global_s1 at step 2) a user-simulator call failed 6 times in a row (`server external openai/deepseek-v4-flash
  failed: RuntimeError`, 08:46 and 09:02); the inner error text was not logged (by design, it could contain the
  endpoint configuration). The API was not probed afterwards.
- Simulator version changed under the same model name. LiteLLM's cost lookup logs the model the provider says it
  served: T14 pilot and T15 (job 4350006): deepseek-v4-flash-0731 only (11,945 + 743). This run: from 02:47 (seed 1)
  / 03:07 (seed 0) onward a mix of deepseek-v4-flash-0731 (59,589) and deepseek-v4.1-flash-1017 (39,381). B0,
  arg_check and policy_check in this search come from the T15 cache (0731 only), every new candidate conversation from
  the mix, so candidate-vs-current comparisons are confounded by the simulator version. Boosting finished both seeds
  (s0: rounds 0, 1 accepted, 2, 3 rejected; s1: round 0 accepted, 1, 2 rejected); its gains are not interpretable
  until this is resolved. Test not run.

## T17. The single-agent method on tau2 retail (design doc 2026-12-05 section 7, user overrides 2026-12-08) — design, fixed before any run

Code: tau/sa/ (graph_agent.py: graph agent, node implementations, catalog; evaluator.py: conversation runner and
store, external calls; adapter.py: the adapter for sagraph.rounds.grow; run.py: stages 1-3). The shared core
(sagraph/*) is used unchanged. Tests: tests/tau_sa/ (offline: scripted local model server, fake external model).

Fixed environment (overrides of 2026-12-08). Agent: local Qwen3-14B, tau/run.py AGENT_ARGS (thinking on, temperature
0.7, max_tokens 16384, trial seed). User simulator, planner, failure classifier: openai/gemini-2.5-flash through the
relay (OPENAI_BASE_URL; LiteLLM reads OPENAI_API_KEY from the environment; our code never reads it). All three go
through tau.llm.LocalCompletion._external: cached in the worktree's own cache (cache/tau; no conversation made with
another simulator is reused), and version-checked against <out>/served_versions.json (the process aborts with exit
17 if the served model name changes; one file for all stages of a run directory). Simulator: tau/run.py
GEMINI_USER_ARGS (temperature 1.0, top_p 0.95, max_tokens 16384, trial seed). Planner: temperature 1.0, top_p 0.95,
max_tokens 32768, seed = hash(task tag, round, attempt). Classifier: temperature 0, max_tokens 8192, seed = hash of
the conversation text. Every planner / classifier call is logged in <out>/ext_calls.jsonl (role, tokens, served
model, cache hit), every simulator call in <out>/sim_calls.jsonl (conversation, tokens, served model, hit), every
local call in <out>/calls.jsonl; per conversation the store row has tokens and calls by role (agent, agent_vote,
act:<node>, skill:<node>, check:<node>, user = simulator) and tool calls by who made them (agent = the action tau2
executed, program = tool nodes, skill = read tools called by the model inside an extra skill). No deepseek call is
possible (refused by name in tau/sa/evaluator.py and tau/run.py). Metric: DB check (EvaluationType.ENV), success =
reward 1. tau2's evaluation, simulator prompt and step limit (200) unchanged.

Graph and the tau2 loop. One graph PASS = one agent turn: tau2 calls the agent after a customer message or after the
results of the agent's tool call; the pass runs entry -> END and returns the turn's action (the "proposal": a message
or one tool call), which tau2 executes and evaluates as for its own agent. The outer loop of the graph is tau2's
conversation loop. Base graph = [tool] observe -> [skill] act -> END:
- act is the loop's one skill node: one Qwen call with tau2's system prompt (instructions + policy) and the
  conversation, all 16 retail tools visible (the doc says 15; tau2 retail has 16 incl. get_item_details).
- observe is a no-op marker (no model call, no tool call; the incoming message is appended to the conversation as in
  tau2's LLMAgent). DEVIATION from "a loop of one skill node": needed because the entry node is frozen and patches can
  only insert on edges - without it no candidate could put anything before the agent's call in a turn (e.g. "after
  identification, read the customer's orders first"). Behaviour is identical to B0: the act prompt is
  "<instructions>...</instructions><policy>{policy}</policy>{context}" and {context} is empty unless a node wrote a
  slot. Tests: the base graph sends exactly B0's requests at the LiteLLM seam on a scripted conversation, and a base
  graph run after a B0 run (tau/run.py) with the same cache makes no new model call and reproduces rewards and
  every agent prompt (tests/tau_sa/test_base_equals_b0.py).
Node implementations (the catalog the planner sees; tau/sa/graph_agent.py):
- tool nodes (program, READ tools / calculate only; never a write and never transfer - _call_tool raises):
  identified_user, user_records (the customer's details + each order), proposal_records (every *_id argument of the
  proposed call read with its read tool, the user of the order too), mentioned_records (orders whose ids appear in the
  conversation), list_catalog (list_all_product_types), retail only: proposal_products (products of the items the
  proposal names), proposal_amounts (prices and the refund / price difference computed with calculate). Output to a
  slot (params into, keep conversation|turn).
- skill nodes: "act" (an agent call: own system prompt, allowed_tools = tools visible in this phase, n_votes 1|3|5
  = sample and take the majority, temperature) - its reply becomes the proposal; "skill" (an extra Qwen call, the
  prompt as one user message, may call allowed READ tools itself up to max_tool_calls; reply to a slot).
- check nodes: rules (proposal_calls{tools}, proposal_is_text, proposal_ends, first_customer_turn,
  incoming_results{tools,outcome}, user_identified, customer_affirmed, already_confirmed (confirm_guard's code-only
  pass from tau.hooks), no_calc_since_write{tools} (calc_first's condition), turn_at_least{n}, slot_verdict{slot,word})
  and model_check (one Qwen call, YES/NO on the last line; the reply and the proposal go to a slot so a revision sees
  the reason). A check after act with a loop edge back to act (max_iter 1..5) = "revise at most k times" (aspect B).
- Slots are shown to prompts through {context} (all slots as <name> blocks) or {slot:NAME}; other placeholders:
  {policy}, {conversation}, {proposal}, {last_customer_message}, {tool_list}, {write_tools}.
- Hard limit (doc 2.5): 30 program + skill tool calls per pass; sagraph's 60 node executions per pass. A pass that
  bypasses every act node is answered by the frozen base act (logged as fallback_act).
- H4 in stage 3 is the hand-written tau/agents.py H4_policy_arg_check (H1 policy check + H3 argument check, at most
  2 revisions in total), run unchanged as agent tau_H4_policy_arg_check, not re-expressed as a graph.
Aspects in the planner text: A = program-called tools and tools visible when; B = number of checks / revisions /
votes / when to transfer; C = prompts of new skills, triggers and order of checks.

User fixes of 2026-12-08 carried over from Frontier-Eng:
- tool outputs shown: catalog["tool_outputs"] lists every tool impl, generic placeholder {context}; sagraph's
  validate() rejects a tool node whose output reaches no following skill prompt.
- names that cannot exist: catalog["prompt_paths"] rejects planner prompts that name a tool that is not a domain tool
  (snake_case get_/find_/list_/modify_/... words) or a record id (user, order, item/product, payment method;
  airline: reservation, flight) that is not in the domain database.
- voiding: a NEW check node with the same verdict in its first 10 uses voids its candidate for the round (logged in
  the decision as voided_arms with the reason; playbook row win False, effect -1, measured effect kept). Uses are
  counted over the arm's conversations in a fixed order (trial seed, task in split order, turn order). DEVIATION
  (default --void-rule all): void only if the verdict is the same in ALL uses of the arm (at least 10). Reason: in
  tau2 a trigger such as "the proposal is a write" is "no" in the first turns of every conversation, so the literal
  rule would void every write-gated candidate; in Frontier-Eng an arm has 10 steps, so "first 10 uses" was
  essentially "all uses". The literal rule is available as --void-rule first10.
- playbook: only a success improvement is a win (the deciding measure is a success rate here, so every win is one).

Diagnosis and weights. The classifier (gemini) reads FAILED conversations of the current graph on the growth tasks
only: the policy and the conversation (customer / agent / tool calls / tool results, long tool results cut) and the
fact that it failed - nothing about the task (leak test). It assigns 1-2 of: missed_request,
acted_without_confirmation, wrong_item_or_variant, wrong_tool_or_target, gave_up_or_transferred, policy_violation,
other (unparsable reply -> other). Share of c = sum_i w_i x (share of task i's conversations showing c); w = task
weights (1/(0.1+success) capped at 5x the mean, normalised; sagraph.weights.task_weights); stage 2 weights the single
task 1. Symptom weights f*2^m (sagraph). Planner-proposed categories: regex over the transcript or a YES/NO prompt
(gemini), applied to failed conversations only.
Planner input (sagraph.planner.build_prompt): purpose, current graph (text + JSON), the catalog text (the 16 tools
with descriptions and types, the node implementations, placeholders, two tau examples, the policy), the symptom table,
task weights and per-task success, 3 example conversations (from different tasks where possible) for each of the 3
highest-weight symptoms with the classifier's reason, matching playbook entries. sagraph's RULES text contains
Frontier-Eng examples and a file-path rule; the catalog text says so and gives tau examples.

Stage 1 (python tau/sa/run.py --stage 1). Train 30 x trial_seeds(8), heldout 30 x the same seeds (the base graph's
first 4 heldout seeds are the B0 pre-check's conversations if that ran with the same cache, simulator and tag).
Round = sagraph.rounds.grow with this adapter: diagnose the current graph's train window, planner derives 3
candidates (fix once, then drop), every candidate on train x 8 with the same seeds (control = the current graph's
stored results), select the eligible (not voided) candidate with the largest task-weighted train success (ties:
unweighted, then order); only that one is run on heldout, and only if it beats the control on weighted train; accept
iff weighted train > control and heldout mean >= the current graph's heldout mean. Freeze, playbook, continue. At
most 6 rounds; stop after 2 rounds in a row without acceptance - also across a restart (grow() counts from 0 at
every call, so after one rejected round a restart runs one round with patience 1 first). Playbook win = not voided,
weighted train above the control, and (if the gate ran for it) heldout not below. The playbook's 4th candidate is
never offered in stage 1: sagraph offers only entries with evidence from another task (doc 3: used from the second
task on); the planner does see matching entries. After stage 1 the planner groups playbook entries (saved with
reasons).
Stage 2: the 6 train tasks where the final stage-1 graph's stage-1 success (8 trials) is lowest, ties by numeric task
id; one after another (so the playbook of earlier tasks is in use), each from the final stage-1 graph; window = the
task's 16 conversations (trial_seeds(16); its first 8 = stage 1's seeds, so the control's first 8 come from the
store), every arm 16 trials, accept iff success > control; at most 3 rounds, never stopping early (patience None);
the playbook's top applicable entry from other tasks is the 4th candidate. Planner-added categories of stage 1 are
re-added. Afterwards the stage-1 graph and the task's final graph on 16 fresh seeds trial_seeds(32)[16:] (disjoint).
Grouping after each task.
Stage 3: final stage-1 graph, base graph, H4 on the 40 test tasks x trial_seeds(8), same simulator: success, paired
per-task differences (mean, two-sided 90% percentile-bootstrap interval over tasks, 2000 resamples, seed 0,
win/tie/loss). Airline: tau2's airline domain (same local agent, same simulator - no new service or key; the driver
stops the airline part with a message if the domain is missing). 20 tasks = random.Random(20261208).sample(sorted
ids, 20) (recorded in airline_tasks.json), base graph x trial_seeds(4) = control; one round: 3 fresh planner
candidates from the airline failures + the top-3 applicable retail playbook entries (by rank score, then tries; the
latest retail playbook = stage 2's if it exists; entries that do not apply to airline - e.g. retail-only tool nodes or
retail record ids in prompts - are listed as not applicable), all against the control, weighted success. Reported:
per arm whether it beats the control, and which single arm would be accepted (largest gain). grow() offers one
playbook entry per round, so this round is assembled in tau/sa/run.py:airline_round from sagraph's pieces.
Resume: every conversation result is stored by (agent = graph behaviour hash, domain, task, seed) in
<out>/evals.jsonl and reused; transcripts in <out>/convs/; rounds continue from rounds.jsonl; the playbook is restored
from the snapshot taken before the first unfinished round; classifications are kept in classified.jsonl; external
calls are cached. A job that hits the time limit is resubmitted with the same command.
Other changes / observations: tau/run.py takes tau2's data from the installed tau2 when the worktree has no
third_party/ (behaviour otherwise unchanged; without this, tau/run.py in this worktree cannot load tasks). tau/sa/run.py
stops before any model call if no --api-base is given (unless --cache-only). Observation, not changed: tau2's
tau2/utils/utils.py calls dotenv's load_dotenv() at import, which searches upward from the tau2 source directory, i.e.
it can load the main repo's .env into the process environment even when the job runs in this worktree.

## T18. Simulator gpt-6-luna on A100; void rule "all"; scratch purge (2026-12-17..19)

- external relay switched deepseek-v4-flash to version 1214 on 2026-12-16 and then stopped answering (HTML); stage 2 on
  deepseek 1017 aborted by the version guard (no mixed versions). The user had CLIProxyAPI v8.1.29 set up (CPU job
  `cliproxy`, auth dir and client key only on scratch, mode 600) and logged in a ChatGPT account (Codex device login).
- Simulator, planner and classifier: openai/gpt-6-luna via that proxy. The proxy accepts but ignores `seed` (3 calls,
  same seed, 3 different outputs): conversations are reproducible only through the cache. Served name carries no
  version, so the version guard can only catch a name change.
- Pre-check (B0, 30 heldout x 4, A100): success 55/120; trial-0 failures 16, simulator_fault 0/16 (bounds 0-2/16),
  docs/tau_results/failure_types_precheck_gpt6luna_heldout_trial0.md. Gate met.
- Hardware: aisc partition (A100 80GB, driver 565). RDS is too slow there (torch import > 7 min), so the vLLM env,
  tau2 env, tau2-bench and Qwen3-14B weights are copied to scratch; FlashInfer needs nvcc for fp8 KV on A100
  (TAU_CUDA_HOME = cluster CUDA/12.8.0 module tree). Cache tag kvfp8-a100. Same vLLM arguments as on H200.
- Stage 1 run 1 (void rule first10, runs/tau_sa_luna_a100, 3 rounds): accepted r0 cand2 (records before act;
  heldout 0.5375 -> 0.5625); r1's two best train candidates (0.692, 0.662 vs control 0.633) were voided because a
  write-time check answered "no" in its first 10 uses; r2 planner reply invalid JSON. Superseded.
- 2026-12-18: scratch was purged by file age. Copies made with rsync -a (old mtimes), the Qwen weights and nearly all
  git objects of the scratch repo were deleted. Code was restored from working-tree files into the RDS repo
  (frontier-eng-restored f862c5f, tau-sa 94b5626; all tests pass) and pushed. Scratch copies are now made without
  preserving mtimes; every stage is synced to RDS when it ends.
- User decision 2026-12-19: void rule "all" (a new check voids its arm only if it gives the same verdict in every use of
  the trial, at least 10 uses). Stage 1 is rerun with it (runs/tau_sa_luna_a100_v2), then stages 2 and 3, all on A100.
  The base-graph conversations of run 1 are reused from the cache (same graph, seeds, simulator, hardware).
