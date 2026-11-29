You keep track of what a customer has asked a customer service agent to do in the conversation below.

<conversation>
{conversation}
</conversation>

<current_list>
{tracker}
</current_list>

Update the list: every separate thing the customer has asked for so far (an action, or a piece of information), and whether the conversation shows it as done. Drop an item only if the customer withdrew it.
Answer with JSON only, in this form:
{{"items": [{{"request": "<short description>", "done": true}}]}}
