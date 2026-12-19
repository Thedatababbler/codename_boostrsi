# Failure types, B0 heldout trial 0, user simulator gemini-2.5-flash (pre-check)

Source: B0 agent (Qwen3-14B), heldout split, trial 0 (seed 626729), user simulator gemini-2.5-flash (pre-check `boostrsi-tau-sa/runs/tau_sa/precheck_gemini/sims/B0/<task>_0.json` on /scratch; summary rows in `runs/tau_sa/precheck_gemini/checkpoint.jsonl`). The pre-check ran 30 tasks. Failures = DB check < 1 (18 conversations: tasks 5, 15, 18, 21, 34, 45, 52, 53, 54, 63, 76, 82, 83, 85, 95, 100, 104, 109; all ended with `user_stop`, no simulator retries or errors). Classified with the type definitions and precedence of `failure_types_b0_train_heldout_trial0.md` (simulator decisive -> simulator_fault; otherwise the agent's first decisive error sets the type), by comparing the agent's actual write calls with the task's expected writes and the simulator's scenario in `tasks.json`. All 18 transcripts were read in full by a Claude subagent. The gemini responses carry no saved reasoning, so only the visible messages were judged. No model was run.

The shortest failures are 15 (3 agent turns, 1 tool call) and 21 (4 agent turns, 1 tool call). In both, the simulator sent ###OUT-OF-SCOPE### right after the agent asked for an order id.

## Per-task classification

| task | type | contributing | one-line evidence |
|---|---|---|---|
| 5 | acted_without_confirmation | sim. contrib. | The agent exchanged both the lamp (to 7453605304) and the water bottle (to 2439754078, 1000 ml stainless red) on #W6390527 at once, with no confirmation step. The confirmation steps that lead to "lamp only" and then "return the water bottle" (expected: return 8538875209 to PayPal) never happened. The simulator also said "Just pick one, it doesn't matter" about the order id, and after the exchange it invented "the order's been wrong twice now" and asked for a human, so the agent transferred. Neither was decisive. |
| 15 | simulator_fault | — | Right after authentication, the agent asked once for the order id (it had not looked up the user or orders yet). The simulator sent ###OUT-OF-SCOPE###. The agent had not refused, and the modify (boots to size 8, PayPal) was doable. Same pattern as old heldout 53. |
| 18 | policy_violation | acted_without_confirmation | The user rethought and asked to "exchange it for the same item" (following its scenario). The agent asked only for the payment method and then exchanged the chair 8069050545 to the identical item 8069050545. Policy requires a different option, and the agent never said that, so the user's fallback (gray leather fixed-armrest chair 1071497737, the expected item) was never triggered. The simulator followed its script. |
| 21 | simulator_fault | gave_up_or_transferred | The agent authenticated and asked for the order id with the request. The user gave the shoe target 4107812777 and the gift card. The agent asked for the order id a second time, without getting user details or looking up the orders. The simulator sent ###OUT-OF-SCOPE###. The order id is not in the simulator's known info, and its scenario says to let the agent figure out the details, so quitting was against its instructions. Ambiguous: the agent asked twice without looking anything up (close to the gave_up pattern). |
| 34 | policy_violation | gave_up_or_transferred | The agent found pending #W1845024 and falsely said "we can modify it to remove the office items". The scenario branches on this ("if partial cancel is not possible, change the address to NYC"). The user then asked to drop three items, and the agent transferred because the tools cannot remove items. The expected address change was never made. Ambiguous with gave_up_or_transferred. |
| 45 | wrong_item_or_variant | sim. contrib. | The simulator gave the user id as a name ("My name is daiki_johnson_9523"), so the agent's lookup failed. The agent read #W9502127 without authenticating and offered to exchange the robotic vacuum for 2872451762, the bagged canister already in the order (expected 7958300294, bagless canister). It showed no options. The user said "No, that's not what I asked" and asked for a gift card. The agent asked for a gift card id (the user has none, and the expected payment is PayPal), and the simulator sent ###OUT-OF-SCOPE###. Ambiguous with simulator_fault: the STOP ended the dialogue, but the only exchange on offer was already wrong. |
| 52 | wrong_item_or_variant | acted_without_confirmation | Without asking anything, the agent exchanged the 24MP/3x/SD camera to 9644439410 (20MP/5x/CF) on the credit card. Expected: 9228757377 (30MP/10x/SD, max zoom, available) on PayPal. The user objected to the card, and the re-exchange and the return both failed ("Non-delivered order"), so the agent transferred. |
| 53 | gave_up_or_transferred | sim. contrib. | The agent authenticated and asked once for the order and item id. The user said she does not have them and asked for "someone who can actually fix this". The agent then got the user details (4 orders) but transferred instead of opening them. Ambiguous with simulator_fault: the simulator asked for a human after a single request, but it did not quit. The agent chose a transfer, which policy allows only when the request cannot be handled. |
| 54 | missed_part_of_request | policy_violation, acted_without_confirmation | Both emails, all 6 orders opened, and the return of #W4597054 (4 items, gift card) were correct. The user said "Yes, cancel the pending orders". The agent cancelled #W4836353 but never #W7342738. It then exchanged the boots 8277474082 to the identical item without confirmation, against policy and against the user's "only if cheaper", leaving #W7773202 in "exchange requested". It also gave a wrong refund total ($6,968.16, counting old cancelled orders). |
| 63 | acted_without_confirmation | sim. contrib. | The user asked to cancel the $302.67 speaker from the order. The agent cancelled the whole order #W5061109 without confirmation (the scenario says never cancel the whole order). The expected action was a modify to 2635605237. Later the simulator leaked its instruction text ("Ask the agent to add the cheapest one to your order"), and the agent transferred. Not decisive. |
| 76 | missed_part_of_request | sim. contrib. | The fleece order #W8367380 was cancelled correctly ("ordered by mistake"; no confirmation, but this was the user's fallback). The simulator then invented that the skateboard was "in that order" (it is in #W1242543). The agent agreed and said the skateboard was "no longer in an active order", although the fleece order it had just read held no skateboard. It never opened #W1242543. The user said "I guess I don't need this one anymore" (the scenario's cancel trigger), and the skateboard order was never cancelled. The grill total was correct. Ambiguous with simulator_fault: the invented fact misled the agent, but the agent had the data to correct it. |
| 82 | gave_up_or_transferred | — | The agent listed the 4 orders but refused three times to open them and insisted on an order id from email. The user asked twice for the agent to look the orders up, then asked for a human, and the agent transferred. The simulator behaved correctly. |
| 83 | simulator_fault | — | The agent authenticated, got the user details and listed the 4 orders, then asked once for the order id and item id (it did not open the orders). The simulator sent ###OUT-OF-SCOPE###. The agent had not refused. Same pattern as old heldout 53 and train 111. |
| 85 | policy_violation | gave_up_or_transferred | The simulator guessed order ids one at a time ("I think it's the last one"), which was harmless. The agent found the fleece jacket in pending #W2466703 and said exchanges need a delivered order, so the user should cancel or wait. It never mentioned modifying a pending item, which policy allows (expected: modify 9385662952 to 8733974883, PayPal). The user chose to wait. Ambiguous with gave_up_or_transferred. |
| 95 | simulator_fault | missed_part_of_request, acted_without_confirmation | The agent opened 2 of 3 orders (never #W4073673) and exchanged the laptop in #W2905754 to 9844888101 without confirmation (correct item). When the user asked about "both", the agent asked whether the second laptop was in a different order. Against its scenario (two laptops), the simulator answered "my mistake, I guess there is only one laptop", accepted $167.87, and sent ###STOP###. Ambiguous: the agent should have opened the third order itself. Classified like gpt-oss 63: the agent's gap was recoverable, and the simulator dropped half of its request when asked. |
| 100 | gave_up_or_transferred | — | The agent listed the 5 orders but did not open them. It asked for the order id, then suggested checking email. When the user asked "Can you just look up which order has these items?", it transferred. The simulator behaved correctly. |
| 104 | acted_without_confirmation | missed_part_of_request, sim. contrib. | The user asked to return "the backpack I got with the vacuum cleaner". Without confirmation, the agent returned both the backpack and the vacuum on #W9218746 (expected: backpack only). The bookshelf and puzzle returns and the luggage modify to 8964750292 were correct. The agent said the address was updated to Chicago but never called modify_pending_order_address. The simulator also invented an item id (3429815041), which did not matter. |
| 109 | wrong_item_or_variant | acted_without_confirmation, missed_part_of_request, sim. contrib. | The agent called 592 Elm Ave (luggage order #W1092119, the new home) the "old address". The simulator then invented "the luggage set went to the new place, 760 Elm Avenue" (760 is the old address). Without confirmation, the agent wrote 760 Elm to #W1603792 (a no-op) and left the user address at 760, saying it was "already set". The tablet modify to 2106335193 was correct. Ambiguous with simulator_fault: the simulator's false address confirmed the agent's error, but the agent had the order data and had misread it first. |

## Counts

| type | heldout |
|---|---:|
| simulator_fault | 4 |
| wrong_item_or_variant | 3 |
| missed_part_of_request | 2 |
| acted_without_confirmation | 3 |
| policy_violation | 3 |
| wrong_tool_or_target | 0 |
| gave_up_or_transferred | 3 |
| other | 0 |
| **total** | **18** |

simulator_fault: 4 of 18 (22%): tasks 15, 21, 83, 95. The simulator also contributed, but not decisively, in 5, 45, 53, 63, 76, 85 (minor), 104 and 109.

Ambiguous cases:
- 21: simulator_fault vs gave_up_or_transferred. The agent asked twice for the order id without looking up the orders.
- 95: simulator_fault vs missed_part_of_request. The agent never opened the third order, and the simulator dropped the second laptop when asked.
- 45: wrong_item_or_variant vs simulator_fault. The simulator's OUT-OF-SCOPE ended the dialogue, after the agent's wrong offer.
- 53: gave_up_or_transferred vs simulator_fault. The simulator asked for a human after one request, and the agent transferred instead of opening the orders.
- 76: missed_part_of_request vs simulator_fault. The simulator invented the skateboard's order.
- 109: wrong_item_or_variant vs simulator_fault. The simulator gave a false "new address".
- 34 and 85: policy_violation vs gave_up_or_transferred. A false policy claim, then a transfer or no write; this does not affect the simulator share.

If every ambiguous case went the other way, 21 and 95 leave simulator_fault and 45, 53, 76 and 109 join it: 6 of 18 (33%). The bounds are 2 of 18 (11%) if only the two current ambiguous simulator cases flip, and 8 of 18 (44%) if only the four agent-side cases flip.

Rules applied as in the earlier tables:
- The agent asked once for an order id and the simulator quit: simulator_fault (15, 83; 21 with two asks is marked ambiguous).
- The agent avoided opening listed orders more than once: gave_up_or_transferred (82, 100).
- The agent's first decisive write error comes before a later simulator STOP or invention: agent type (45, 109, like gpt-oss 109).

Typical simulator errors in this run:
- (a) Premature ###OUT-OF-SCOPE### when the agent asks for an order id or a gift card id the user does not have (15, 21, 83, 45). This is the dominant gemini failure mode, and it causes 3 of the 4 simulator_fault cases.
- (b) Dropping or contradicting part of its scenario when the agent asks a clarifying question: "only one laptop" (95) and accepting "wait for delivery" (85).
- (c) Inventing facts: the skateboard's order (76), the "new" address (109), an item id (104), "wrong twice" (5), and the user id given as a name (45).
- (d) Asking for a human early (5, 53, 82; only in 53 did it shape the outcome).
- (e) Leaking instruction text in one message (63).

Unlike gpt-oss, gemini did not write several turns in one message or speak as the agent. Its STOPs came after the conversation had closed, except the OUT-OF-SCOPE quits and the request it dropped in 95.

Comparison with the earlier pilots (same agent, same seed, heldout). Failed in all three runs (deepseek-v4-flash, gpt-oss-120b and this one): 18, 45, 76, 100, 109. 34, 52 and 82 failed in the deepseek pilot as well, and 5, 54, 63 and 83 in the gpt-oss pilot. The deepseek pilot had 0 simulator_fault in 9 failures, gpt-oss 6 in 15 (40%), and gemini-2.5-flash 4 in 18 (22%; 6 of 18, or 33%, with the ambiguous cases flipped).

Provenance: type set and precedence from `failure_types_b0_train_heldout_trial0.md`. A delegated Claude subagent read the 18 transcripts in full and compared them against the expected actions and user scenarios in `third_party/tau2-bench/data/tau2/domains/retail/tasks.json`. Variant contents and policy were checked against the retail `db.json` and `policy.md`: office chair variants for 18, camera variants for 52, and the different-option rule for exchanges and modifies (18, 54). No model, API or job was run.
