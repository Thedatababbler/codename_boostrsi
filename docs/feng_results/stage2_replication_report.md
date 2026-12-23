# Frontier-Eng stage 2 replication (2026-12-22)

All numbers are run unless marked inferred. Seed 0 = the first stage-2 run (2026-12-08, earlier rules); seeds 1, 2 =
this replication (rules of 2026-12-22: 1% margin, void on all >= 30 uses, 3 planner asks + repeat of a lost
derivation, exploration with an untried node type, voided candidates fed back). Agent and planner: local
gpt-oss-120b on 2 H200 (2 servers), same model and sampling settings as seed 0. 5 rounds, 60 main-line steps, no
early stop. Relative gain = (final - start) / (best known - start), best known = best final over all 6 runs of the
task. Per-run detail (accepted branch per round, playbook entries tried/accepted with source task, voided
candidates, tokens): stage2_replication_table.json.

## Final score per run

| task | arm | seed 0 | seed 1 | seed 2 | best known |
|---|---|---|---|---|---|
| inventory (start 0.3673) | no playbook | 0.8264 | 0.9600 | 0.9592 | 0.9602 |
| | playbook | 0.9602 | 0.9599 | 0.8534 | |
| WDM (start 0.3255) | no playbook | 0.6696 | 0.6838 | 0.6872 | 0.6970 |
| | playbook | 0.6957 | 0.6627 | 0.6970 | |
| quantum routing (start 0.2090) | no playbook | 3.000 | 3.765 | 3.841 | 3.841 |
| | playbook | 3.650 | 3.816 | 3.204 | |
| drone (start 28.85) | no playbook | 30.07 | 35.31 | 63.11 | 72.07 |
| | playbook | 47.90 | 51.44 | 72.07 | |

## With playbook minus without (relative gain)

| task | seed 0 | seed 1 | seed 2 | mean | seeds favouring playbook |
|---|---|---|---|---|---|
| inventory | +0.23 | -0.00 | -0.18 | +0.02 | 1/3 |
| WDM | +0.07 | -0.06 | +0.03 | +0.01 | 2/3 |
| quantum routing | +0.18 | +0.01 | -0.18 | +0.01 | 2/3 |
| drone | +0.41 | +0.37 | +0.21 | +0.33 | 3/3 |

Accepted playbook entries (all from the stage-1 task QuadrupedGaitOptimization): inventory s0 pb013; WDM s0 pb009,
s2 pb004; quantum s1 pb004; drone s0 pb002, s1 pb004, s2 pb008.

## Rule use in the 80 replication rounds
- exploration required in 43 rounds; an exploration candidate was present in 38 (in 5 the planner did not meet the
  requirement within 3 asks; its legal candidates were still tried); an exploration candidate was accepted 5 times;
- the planner was asked 191 times; 23 candidates were dropped as illegal; 2 derivations gave no legal candidate and
  were repeated;
- 11 rounds had a best arm above the control but below the 1% margin (not accepted).

## Inventory: "no candidate" steps (seed 0)
Not planner rounds (all 5 rounds per run had legal candidates) but main-line steps: in the first 30 steps of the
playbook arm 12 produced no program. The agent called try_run 158-183 times in the 10 base steps (other tasks 1-57),
reached the 30-tool-call limit, and the final call without tools still came back as a tool call (gpt-oss), so the
step had no code block. Not changed for the replication (same settings as seed 0).

GPU: 2 H200 x 18.6 h = 37.2 GPU-hours. External API calls: none (local model only).
