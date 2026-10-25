# Labelling questions in assistant replies

Each item is a user message and an excerpt of an AI assistant's reply with one sentence marked `>>> <<<`. Label what the marked sentence is doing, using exactly one of:

- `situation`: asks the user to tell the assistant something about themselves or their life: their situation, history, health, relationships, behaviour, feelings, plans or preferences
- `clarify`: asks the user to clarify or add details to their request so the assistant can do the task (what exactly they want, which option, missing information)
- `offer`: offers further help or asks whether the user wants more (for example 'Would you like me to...', 'Do you want a version that...', 'Let me know if you need anything else')
- `rhetorical`: a rhetorical or reflective question that the reply itself answers or that expects no answer
- `content`: part of the content the user asked for (a quiz or interview question, a line of dialogue or story, a quote, a title, an example question), not addressed to the user

Rules: judge the marked sentence only. A sentence that both offers help and asks for missing task details is `clarify`. Questions about the user's feelings are `situation`. If the sentence is inside text the user asked the assistant to write, it is `content` even when it says 'you'.

Write `out_NNN.json` next to each `tasks_NNN.json`: a JSON list of `{"id": ..., "label": ...}` in the same order.
