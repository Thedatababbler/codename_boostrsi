# NewtonBench pre-check 2 (complex_system, medium + hard), Qwen3.5-27B, 2027-01-01

All numbers (run) unless marked (inferred). Agent: Qwen3.5-27B on SGLang 0.5.9, ONE A100-80GB (aisct02), tensor
parallel 1, the same model and sampling as pre-check 1 (the user's text said gpt-oss-120b; kept Qwen3.5-27B, see
notes N12). 24 train tasks (12 domains x medium/hard, complex_system), 3 seeds (11, 22, 33), code interpreter, base
graph only. H1 = no noise; H2 = noise 0.0001 (smallest non-zero level named in the NewtonBench README; relative
Gaussian, utils/noise.py). Budget: 10 experiment calls (<= 20 input sets each) + 10 python calls, the same as in
every system setting (the benchmark's max_turns = 10 does not depend on the system). 144 runs, 0 errors.
Symbolic accuracy not judged; every law saved with task id and seed.

## a. Score s = 1/(1+RMSLE)
| | H1 (no noise) | H2 (noise 1e-4) |
|---|---|---|
| mean s | 0.576 | 0.587 |
| medium / hard | 0.591 / 0.561 | 0.637 / 0.537 |
| runs s >= 0.999 | 16.7% | 11.1% |
| runs s = 0 | 8.3% | 2.8% |
| submitted | 93.1% | 97.2% |
| tasks with all 3 seeds >= 0.999 | 0 / 24 | 1 / 24 |
| tasks with all 3 seeds < 0.5 | 8 / 24 | 6 / 24 |
Per domain H1: gravity 0.73, BE 0.81, heat transfer 0.17, Coulomb 0.72, magnetic 0.49, Fourier 0.48, Snell 0.63,
decay 0.55, oscillator 0.78, Malus 0.20, sound speed 0.82, Hooke 0.53.
Per domain H2: gravity 0.40, BE 0.91, heat transfer 0.25, Coulomb 0.66, magnetic 0.50, Fourier 0.61, Snell 0.53,
decay 0.49, oscillator 0.83, Malus 0.41, sound speed 0.94, Hooke 0.51.

## b. Spread
| | seed-to-seed MAD on a task | between-task MAD of means (SD) |
|---|---|---|
| H1 | 0.247 | 0.335 (0.284) |
| H2 | 0.166 | 0.305 (0.254) |

## c. Cost per run
H1 / H2: tokens 471k / 471k; model calls 21.6 / 20.8; experiments 5.6 / 5.4 of 10 allowed; python calls 9.4 / 9.2 of
10; wall 76 min / 75 min (16 runs in parallel on one A100). 72 runs in 358 / 355 min -> about 12 runs per GPU-hour.
GPU: 1 A100 x 12.2 h (job incl. start-up); earlier failed A100 attempts 1.3 A100-h (2 GPUs x 0.3 h x 2) + 1.0 A100-h.

## d. Symptoms: rate in failed runs (s < 0.5) vs successful runs (s >= 0.999)
| symptom | H1 fail (35) | H1 succ (12) | H2 fail (29) | H2 succ (8) | keep? |
|---|---|---|---|---|---|
| own_error_high | 11 | 0 | 11 | 1 | keep |
| no_submission | 5 | 0 | 2 | 0 | keep |
| invalid_expression | 2 | 0 | 0 | 0 | keep (rare) |
| single_hypothesis | 11 | 4 | 7 | 2 | no separation: drop or redefine |
| narrow_variable | 20 | 12 | 17 | 7 | fires MORE on successes: drop |
| confound_not_isolated | 11 | 8 | 10 | 6 | fires more on successes: drop |
| few_experiments (<3) | 0 | 0 | 1 | 0 | never fires; <4 or <5 also do not separate |
Proposals (inferred, not yet validated):
- replace narrow_variable / confound_not_isolated with per-run checks fitted to the complex system, where an
  experiment returns a time series: "a parameter of the law never varied across experiments while the others were
  held fixed" (one-at-a-time sweeps), counted per input variable of the law, not per apparatus input;
- "law never checked on fresh measurements": no experiment after the last fitting python call;
- under noise: "too few repeats": no input set measured twice, or fewer than N points per fitted parameter;
- single_hypothesis: count distinct functional forms fitted in python calls (parse the code), not python calls.
These will be checked on these 144 runs before any growth stage.

## Gate (user's, fixed in advance)
| condition | mean s 0.4-0.7 | < 40% at >= 0.999 | < 15% at 0 | seed spread < task spread |
|---|---|---|---|---|
| H1 | 0.576 yes | 16.7% yes | 8.3% yes | 0.247 < 0.335 yes (ratio 0.74) |
| H2 | 0.587 yes | 11.1% yes | 2.8% yes | 0.166 < 0.305 yes (ratio 0.54) |
Recommendation: H2 (complex system, noise 1e-4). Both pass; H2 has the clearer separation of seed noise from task
differences (0.54 vs 0.74 of the between-task spread), fewer zero scores, and noise is part of the benchmark's
harder settings. Deviation to note: noise draws are not reproducible across reruns (global RNG, 16 runs in one
process).
