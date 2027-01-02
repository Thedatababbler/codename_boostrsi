# Candidate symptoms on the 144 pre-check-2 runs (H1 + H2), run

fail = s < 0.5 (64 runs), success = s >= 0.999 (20 runs). Computed by newton/symptoms2.py from our own logs only.

| symptom | failed runs | successful runs | used |
|---|---|---|---|
| own_error_high (law's RMSLE on own scalar data > 0.05) | 34% | 5% | yes |
| no_submission | 11% | 0% | yes (rare) |
| no_fresh_check (no experiment after the last fitting python call) | 34% | 20% | yes |
| invalid_expression | 3% | 0% | yes (rare) |
| few_points (< 10 input sets in the run) | 5% | 0% | yes (rare) |
| no_repeats (no input set measured twice) | 39% | 45% | no |
| few_forms (< 2 functional forms fitted) | 73% | 90% | no |
| no_one_at_a_time (some variable never varied alone) | 56% | 90% | no |
| early_submit (<= 5 experiment calls used) | 50% | 75% | no |

H2 only: own_error_high 38% vs 12%; no_fresh_check 41% vs 25%.
