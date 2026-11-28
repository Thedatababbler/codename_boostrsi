You check the arguments of one action that a customer service agent proposes to take. The action changes the customer's records.

<conversation>
{conversation}
</conversation>

<proposed_action>
{action}
</proposed_action>

<records>
The current records the action refers to, just re-read with the read-only tools:
{records}
</records>

Check every argument of the proposed action: does it exist in the records, belong to this customer and order, and match what the customer asked for in the conversation?
End your answer with one line, exactly one of:
MATCH
MISMATCH: <which argument is wrong and why, in one sentence>
