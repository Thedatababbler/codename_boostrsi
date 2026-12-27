# τ² close-out (2026-12-27)

All numbers are run unless marked inferred. User simulator gpt-6-luna (CLIProxyAPI, every call version-checked; no
other version seen), agent Qwen3-14B on A100 (aisc), DB-only reward. Bootstrap: 20,000 task resamples; p10 = one-sided
10th percentile of the mean paired per-task difference. Differences in percentage points.

## Carried forward

- **GD** (final graph of the completed deepseek-v4.1-flash-1017 stage 1: write-confirmation check, prefetch of the
  customer's records, end-of-turn completeness check) is the τ² result: +5.1 over the base graph on 40 retail test
  tasks x 24 trials, p10 +1.5; on par with the hand-written H4 (+1.6, p10 -2.0).
- **cand1** (model review of write authorisation before every write) on airline: +7.5 over the base graph on 30
  unused airline tasks x 8 trials, p10 +4.6, win/tie/loss 14/15/1.
- No further τ² runs.

## Part B: retail test, 40 tasks, 24 trials (8 earlier + 16 new seeds), same seeds for all graphs

| Graph | Success, 24 trials | Success, 16 new | Agent tokens / conversation | Agent calls / conversation |
|---|---|---|---|---|
| G0 base | 57.7% | 58.0% | 83k | 11.4 |
| G1 = base + r0 | 57.7% | 57.5% | 67k | 8.4 |
| G2 = base + r0 + r1 | 60.1% | 60.3% | 98k | 13.4 |
| G3 = v2 final (r0 + r1 + r2) | 60.3% | 60.5% | 135k | 18.9 |
| H4 (policy_check + arg_check) | 61.3% | 62.7% | 117k | 16.6 |
| GD (deepseek-1017 stage-1 final) | 62.8% | 62.7% | 185k | 34.7 |

960 conversations per graph, 0 errors.

| Comparison | 24 trials: mean [90% interval] | p10 | W/T/L | 16 new: mean | p10 |
|---|---|---|---|---|---|
| G3 - G0 | +2.6 [-1.7, +7.0] | -0.7 | 19/7/14 | +2.5 | -1.3 |
| G1 - G0 | 0.0 [-4.5, +4.5] | -3.5 | 16/8/16 | -0.5 | -4.7 |
| G3 - G1 | +2.6 [+0.8, +4.4] | +1.3 | 20/12/8 | +3.0 | +1.4 |
| GD - G0 | +5.1 [+0.5, +9.8] | +1.5 | 23/6/11 | +4.7 | +0.2 |
| GD - G3 | +2.5 [+0.4, +4.6] | +0.9 | 21/8/11 | +2.2 | 0.0 |
| G3 - H4 | -0.9 [-5.4, +3.7] | -4.5 | 14/9/17 | -2.2 | -6.3 |
| GD - H4 | +1.6 [-2.9, +6.3] | -2.0 | 15/8/17 | 0.0 | -4.4 |
| H4 - G0 | +3.5 [+0.7, +6.5] | +1.4 | 19/11/10 | +4.7 | +2.2 |

Readings fixed in advance: (a) only GD and H4 help (p10 > 0 against G0); (b) G3 - G1 p10 = +1.25 > 0, so the two
check stages do add a measurable gain (at about twice the tokens); (c) GD - G3 p10 = +0.94 > 0, GD is carried forward
(on the 16 new trials alone this p10 is 0.00).

## Part C: airline transfer, 30 airline tasks not used before, 8 trials, same seeds

| Arm | Success | Agent tokens / conversation | Agent calls / conversation | Errors |
|---|---|---|---|---|
| Base graph | 47.1% | 69k | 9.4 | 1 |
| Playbook entry 3 (pb021, request checklist) | 50.8% | 66k | 13.5 | 1 |
| cand1 (write-authorisation review) | 54.6% | 80k | 11.7 | 0 |

| Comparison | Mean [90% interval] | p10 | W/T/L |
|---|---|---|---|
| pb021 - base | +3.75 [-3.3, +10.8] | -1.7 | 11/11/8 |
| cand1 - base | +7.5 [+3.8, +11.3] | +4.6 | 14/15/1 |

Errored conversations (agent returned an empty message) count as failures.

## Usage of the close-out (Parts B and C in one job)

- GPU: 2 x A100 x 10.5 h = 21.0 GPU-hours.
- External calls (user simulator only, gpt-6-luna): 27,646, of which 13,540 new (the rest from cache); no planner or
  classifier calls.
- New conversations 5,520; agent model calls 49,251.

## Corrections to earlier reports (also applied in report_tau2_sa_gpt6luna_a100_v2.md)

- The deepseek (H200) run: stage 1 completed (heldout 53.8% -> 69.6%); only its stage 2 was aborted (served version
  changed from 1017 to 1214 mid-run); stage 3 was never run.
- Airline: 40 playbook entries, 3 tried, 37 not applicable (not 5).
- v2 stage 1 r3/r4: two of three candidates per round targeted "missed part of the request"; r3 and r4 largely
  repeated r2; no exploration candidates (τ² has no stagnation or flat symptom).
