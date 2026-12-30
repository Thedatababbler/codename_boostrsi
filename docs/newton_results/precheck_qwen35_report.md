# NewtonBench pre-check, Qwen3.5-27B (SGLang 0.5.9, 1 H200), 2026-12-30

All numbers (run) unless marked (inferred). Base graph only, no growth. 36 train tasks = 12 domains x 3 law
difficulties at the middle system complexity (simple_system), 3 seeds (11, 22, 33) with the code interpreter, and
1 seed (11) without it. 144 runs: 141 finished, 3 crashed in OUR symptom code (TypeError in not_isolated when an
experiment value is a list; radioactive decay; fixed before any later stage). Symbolic accuracy: not judged (judge
needs GPT-4.1 and a key; every law is saved with task id and seed in runs.jsonl).

## a. Score s = 1/(1+RMSLE)
| | with interpreter (106) | without (35) |
|---|---|---|
| mean s | 0.859 | 0.833 |
| share s = 0 | 2.8% | 8.6% |
| share s >= 0.999 | 68% (72) | 63% (22) |
| submitted | 98.1% | 91.4% |
| easy / medium / hard | 0.999 / 0.873 / 0.710 | 1.000 / 0.789 / 0.706 |

Per domain (with interpreter): gravity 0.83, BE distribution 0.76, heat transfer 0.99, Coulomb 0.81, magnetic 0.91,
Fourier 1.00, Snell 1.00, radioactive decay 0.90, damped oscillator 1.00, Malus 0.69, sound speed 0.97, Hooke 0.46.
20 of 36 tasks reach s >= 0.999 on all 3 seeds; 3 tasks stay below 0.5 on all 3 seeds.

## b. Spread
Seed-to-seed mean absolute difference on a task 0.121; between-task MAD of task means 0.220 (SD 0.237).

## c. Cost per run (with / without interpreter)
tokens 280k / 98k; model calls 16.7 / 9.2; tool calls 12.3 / 6.5; experiments 3.9 / 5.8; python calls 8.2 / 0;
wall 588 s / 548 s (16 runs in parallel on one H200). 80.6 runs per GPU-hour. GPU: 1 H200 x 1.75 h.

## d. Symptoms (with interpreter), share among runs with s >= 0.999 (72) vs s < 0.5 (18)
| symptom | good runs | bad runs |
|---|---|---|
| invalid_expression | 0 | 1 |
| no_submission | 0 | 2 |
| few_experiments | 25 | 1 |
| narrow_variable | 51 | 9 |
| confound_not_isolated | 30 | 2 |
| own_error_high | 8 | 7 |
| single_hypothesis | 41 | 2 |
Hand reading of the 12 lowest runs: Hooke (6 runs, s 0.18-0.22) fits x^3 / x^2.8 with high error on its own data
(own_error_high right); Malus hard: one syntax error ("math.cos**(theta)e", invalid_expression right), one tan^6 fit;
2 runs with no submission (budget used, both flagged); gravity hard and magnetic hard: wrong functional form with
low own error on a narrow range. narrow_variable, single_hypothesis, few_experiments and confound_not_isolated fire
as often or more often on perfect runs, so they do not separate failure from success at this setting.

## Gate (user's, fixed in advance)
- room to improve: NOT met at this setting. Mean s 0.86, easy tasks 0.999; 68% of runs already at s >= 0.999.
  Symbolic accuracy unknown (no judge), so the 20-70% band cannot be checked.
- seed spread < task spread: met (0.12 vs 0.22).
- >= 5 runs per GPU-hour: met (81).
Suggestion (inferred, not run): the complex_system setting, medium and hard laws only (easy is at the ceiling),
possibly with noise; this is where s is lower in the paper and where the growth has room.
