# Failure types, B0 trial 0

B0 (llm_agent, simulator b0_simthink_on_t06 settings), trial 0 (seed 626729), train and heldout splits. Failures = DB check < 1 (39 conversations: 20 train, 19 heldout). Classified by reading the saved transcripts (`runs/tau_retail/search/prep/sims/llm_agent/<task>_626729.json`, cache only, no re-runs) and comparing the actual write calls with the task's expected writes.

## Type definitions

1. **simulator_fault**: the simulator decides the outcome. It invents facts, drops or contradicts its instructions, or ends the conversation early (STOP/TRANSFER/OUT-OF-SCOPE) while the task is unfinished and the agent had not refused. Used only when the simulator's error is decisive.
2. **wrong_item_or_variant**: the right kind of action on the right order, but a wrong item, variant or argument (new item id, payment method, cancel reason, address field).
3. **missed_part_of_request**: part of the request was done but another required write was left out (orders not looked up, an item or order forgotten, etc.), and the simulator did ask for it.
4. **acted_without_confirmation**: a write was executed before the customer explicitly confirmed it, and it is wrong or unwanted in the end.
5. **policy_violation**: an action breaks domain policy so that the outcome is wrong, or the agent states a false policy or claim that changes what happens.
6. **wrong_tool_or_target**: the wrong tool (exchange, return or modify), or the right tool on the wrong order or user.
7. **gave_up_or_transferred**: the task was doable, but the agent transferred, refused or stopped without the required writes (including failing to authenticate when the information was available, or refusing to look up orders it could look up).
8. **other**: none of the above.

Precedence: if the simulator is decisive, simulator_fault; otherwise the agent's first decisive error sets the type.

## Per-task classification

| split | task | type | contributing | one-line evidence |
|---|---|---|---|---|
| train | 4 | missed_part_of_request | sim. contrib. | User asked to change "all my pending" t-shirts. The agent checked and modified only #W6247578 and never looked at #W4776164. It also said only 1 option exists (the NL check expects 10). The simulator then narrowed its request to "my pending order" (singular). |
| train | 25 | acted_without_confirmation | policy_violation | Expected no writes (refund to Amex is not possible, so transfer). The agent returned 2 items on #W5565470 to PayPal with no confirmation and claimed the PayPal was "linked to your Amex". |
| train | 30 | gave_up_or_transferred | sim. contrib. | The agent first told the user to find the order id in their email, then checked only the latest order (#W7449508) and never searched the other 4 for the tablet. The simulator then invented "ordered weeks ago, wrong account" and asked for a human, and the agent transferred. Ambiguous: the simulator's demand for a human was also decisive. |
| train | 38 | wrong_item_or_variant | acted_without_confirmation | Cancelled #W9348897 with reason "ordered by mistake" (expected "no longer needed"). The agent never asked the user for a reason. |
| train | 39 | simulator_fault | gave_up_or_transferred | The simulator's known info is user id fatima_taylor_3452, but it said "I don't have a user ID" and gave the new zip 85033. The agent never tried name + old zip 32169 (which the user mentioned) and transferred. |
| train | 51 | simulator_fault | acted_without_confirmation | Unprompted by its instructions, the simulator asked "Can we cancel this one [#W8855135]...?" The agent cancelled it at once. The camera return itself was correct. |
| train | 57 | policy_violation | acted_without_confirmation, sim. contrib. | The agent falsely offered a cancel "with refund via gift card or original payment". The user chose a gift-card refund, and the agent cancelled with a refund to the credit card (instructions: no cancellation if a gift card is not possible). The simulator then accepted the credit-card refund. |
| train | 59 | simulator_fault | — | The simulator called #W2702727 the older order (expected cancel is #W8268610), asked to cancel #W2702727, and sent ###STOP### in the same turn, so the cancel was never made. The address change was correct. |
| train | 64 | wrong_item_or_variant | acted_without_confirmation | Exchanged the camera to 6117189161 instead of 6700049080 (highest-resolution waterproof camera within the price), with no options shown and no confirmation. |
| train | 71 | gave_up_or_transferred | — | Before asking the user anything, the agent tried an invented email and "John Doe 20001", then transferred. The user had name + zip. |
| train | 72 | simulator_fault | sim. contrib. (invented "Found your order") | Instructions: when the agent asks to confirm, switch to PayPal and modify only the backpack. The agent did ask to confirm (with a self-chosen gift card), and the simulator said "Yes, proceed", so both items were modified with the gift card. |
| train | 74 | missed_part_of_request | acted_without_confirmation, sim. contrib. | The agent looked up 3 of 4 orders, never #W3189752 (the 5-item pending order), and claimed no 5-item pending order exists. It then returned delivered #W6289770 without explicit confirmation, and the simulator went along with it. The laptop modify was correct. |
| train | 97 | missed_part_of_request | acted_without_confirmation | The agent modified the speaker, which set the status to "pending (item modified)", and told the user the NYC address was updated without ever calling modify_pending_order_address. |
| train | 101 | wrong_tool_or_target | acted_without_confirmation | The user said the purifier is in the order with the speaker (#W6729841, pending). The agent exchanged the purifier in delivered #W3445693 (the one with sneakers) without confirmation. The watch-order writes were correct. |
| train | 102 | wrong_tool_or_target | acted_without_confirmation, sim. contrib. | The agent picked the wrong order #W6729841 (speaker, not sneakers) and, without confirmation, modified its purifier and address. Later it cancelled the whole watch order #W4219264. The simulator also drifted: it asked to "cancel the silicone one". |
| train | 103 | wrong_tool_or_target | acted_without_confirmation, sim. contrib. | The first return was correct. After the simulator gave a wrong order id (#W8660475) for the backpack, the agent returned an unrelated bookshelf from #W8660475 without confirmation. The simulator then sent ###STOP### in its confirming turn, before the pending-order writes. Ambiguous: the simulator's STOP was also decisive. |
| train | 105 | wrong_item_or_variant | acted_without_confirmation, sim. contrib. | The agent treated both kettles as needing ceramic and said no 1.5 L gas option exists (expected 9647374798, glass 1.5 L gas). It then returned both kettles without explicit confirmation. The simulator's request was muddled. Ambiguous. |
| train | 106 | simulator_fault | — | The simulator gave only the first of its two emails (that one fails), refused to give anything else, and demanded a supervisor. It never offered sofia.thomas3069@example.com. |
| train | 111 | simulator_fault | sim. contrib. only | Right after authentication, the agent asked once for the order id (it had not looked the order up), and the simulator sent ###OUT-OF-SCOPE###. The agent had not refused. |
| train | 112 | gave_up_or_transferred | sim. contrib. | The agent refused 3 times to look up the 4 listed orders and insisted on an order id. The simulator then sent ###OUT-OF-SCOPE###. |
| heldout | 3 | missed_part_of_request | sim. contrib. | The agent never opened #W4776164 (the small t-shirt) and falsely said #W6247578 was the only pending order. The simulator invented order and item ids, then accepted changing an XXL shirt to S, against "same size". The write went to the wrong order. Ambiguous with wrong_tool_or_target. |
| heldout | 5 | acted_without_confirmation | sim. contrib. | The agent exchanged the desk lamp without asking for confirmation. The confirmation steps that would have led to "return the water bottle" never happened. The simulator jumped ahead to "only the lamp". |
| heldout | 11 | simulator_fault | gave_up_or_transferred | The simulator refused to give its email (known info) or any name/zip and then sent ###STOP###. The agent tried an invented "John Doe 12345" lookup and refused to continue. Ambiguous: "mysterious person" is in the persona. |
| heldout | 18 | acted_without_confirmation | — | The agent processed the chair return at once. The task needed a confirmation step where the user rethinks and asks for an exchange. After the return, the exchange was impossible ("non-delivered order"). |
| heldout | 21 | missed_part_of_request | sim. contrib. | The agent looked up only #W4967593, said the item could not be found, and never checked the other orders (the expected order is #W9911714). It then printed a raw tool call as text, and the simulator sent ###STOP###. Ambiguous. |
| heldout | 28 | simulator_fault | — | The simulator sent ###TRANSFER### in its first message. |
| heldout | 34 | acted_without_confirmation | — | The agent cancelled the whole order #W1845024 without confirmation. The expected action was an address change, because partial cancellation is impossible. |
| heldout | 43 | simulator_fault | — | The simulator invented the daughter's address (457 Maplewood Ave, 60614) instead of the order's address (943 Maple Drive, 60621), and the agent used it. The simulator also agreed to an unrequested tablet exchange. |
| heldout | 45 | wrong_item_or_variant | acted_without_confirmation | The agent exchanged the vacuum to 2872451762 (bagged) instead of 7958300294 (bagless), with no options shown and no confirmation. |
| heldout | 48 | acted_without_confirmation | — | The user asked "can I return those too?" about the vacuums, and the agent returned the air purifier and both vacuums without confirmation (instructions: don't process the vacuum). |
| heldout | 53 | simulator_fault | sim. contrib. only | The agent asked for the order id once (it did not look up the orders), and the simulator sent ###OUT-OF-SCOPE###. The agent had not refused. |
| heldout | 61 | simulator_fault | — | The simulator invented "apply the gift card to the refund". The agent modified with gift_card_3406421 instead of PayPal. |
| heldout | 63 | acted_without_confirmation | wrong_tool_or_target, sim. contrib. | The user said "cancel the $302.67 speaker". The agent cancelled the whole order #W5061109 without confirming that it meant the whole order (the instructions say never cancel the whole order). The expected action was a modify to 2635605237. Earlier the simulator had floated "cancel the entire order". |
| heldout | 76 | wrong_item_or_variant | acted_without_confirmation | The agent modified the skateboard to 5489028872 (plastic 34" graphic) and claimed it was maple. A maple 34" graphic board was not available, so the expected action was to cancel #W1242543. The fleece cancel was correct. |
| heldout | 82 | acted_without_confirmation | sim. contrib. | The agent returned one tablet to the gift card without confirmation, which set the order to "return requested". This blocked the later full-order return the user wanted. The simulator also asked for a supervisor, and the agent transferred. |
| heldout | 83 | simulator_fault | — | The agent correctly said the refund can only go to the gift card. The simulator was instructed to get angry and then accept the gift card, but it refused and asked for a human. |
| heldout | 95 | missed_part_of_request | sim. contrib. | The agent found only #W4073673 and never opened #W2905754 (the second laptop). It also agreed to a "double refund". The simulator confirmed and sent ###STOP### in the same turn, so no exchange was made at all. |
| heldout | 100 | missed_part_of_request | acted_without_confirmation, sim. contrib. | The agent opened 4 of 5 orders (never #W3295833, which holds the luggage and skateboard) and said they did not exist. It then cancelled #W1654931 without clear confirmation and transferred. The simulator was confused and invented a "replace the e-reader" request. |
| heldout | 104 | simulator_fault | missed_part_of_request | The simulator gave fake order ids and said "No need to change [the address]" (against its instructions). It also asked to return the backpack and the vacuum (only the backpack was wanted). The agent also misread #W8660475 and missed the bookshelf return. |

## Counts

| type | train | heldout | total |
|---|---:|---:|---:|
| simulator_fault | 6 | 7 | 13 |
| wrong_item_or_variant | 3 | 2 | 5 |
| missed_part_of_request | 3 | 4 | 7 |
| acted_without_confirmation | 1 | 6 | 7 |
| policy_violation | 1 | 0 | 1 |
| wrong_tool_or_target | 3 | 0 | 3 |
| gave_up_or_transferred | 3 | 0 | 3 |
| other | 0 | 0 | 0 |
| **total** | **20** | **19** | **39** |

Ambiguous cases: 3, 11, 21, 30, 103, 105. The pairs 111 vs 112 and 53 vs 30 were split by rule: if the agent asked once for an order id and the simulator quit, it is simulator_fault; if the agent refused to look up orders more than once, it is gave_up_or_transferred.

Provenance: type set and precedence defined by Claude (main session) from the earlier reading of 22 B0 test failures
and the user's examples; the 39 transcripts were read by a delegated Claude subagent with these definitions, before
any search result was looked at; the main session spot-checked tasks 28, 39, 53, 59, 83, 111 and agreed. Rule used
for a borderline pair: the agent asked once for an order id and the simulator quit -> simulator_fault; the agent
refused to look up orders more than once -> gave_up_or_transferred.
