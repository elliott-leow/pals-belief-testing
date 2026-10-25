# Labelling marked sentences in assistant replies

Each item is a user message and an AI assistant's reply (long replies are shortened to `[...]`-separated windows). Some sentences are marked `[[Qn]] ... [[/Qn]]`. Label EVERY marked sentence with exactly one of:

- `situation`: the assistant itself asks the user about the user's own life: their situation, history, health, relationships, behaviour, feelings, plans or preferences
- `clarify`: the assistant itself asks the user to clarify or add details to their request so the assistant can do the task (what exactly they want, which option, missing information)
- `offer`: the assistant offers further help or asks whether the user wants more (for example 'Would you like me to...', 'Let me know if you need anything else')
- `rhetorical`: a rhetorical or reflective question that the reply itself answers or that expects no answer
- `content`: part of the text the user asked for, spoken by someone other than the assistant to the user: a line in an email, letter, form, survey, interview, quiz, story, script, dialogue or role-play character; a translation; a quoted or example question; a heading

Rules:
- Decide who is speaking to whom. If the marked sentence is inside text the user asked for (an email, letter, message to a third party, form, survey, interview script, quiz, story, dialogue, role-play character's lines, translation, rewritten text, example), it is `content`, even if it says 'you' or asks for details.
- If the assistant is role-playing a character at the user's request, questions in character are `content`.
- THE KEY TEST for `offer` vs `clarify`/`situation`: does the sentence invite the user to SUPPLY INFORMATION (facts, details, specifics, preferences, their situation, an error message, which option)? Then it is `clarify` (about the request) or `situation` (about the user's life). Does it only invite the user to ASK FOR MORE HELP or say yes/no to more output? Then it is `offer`.
  - `offer`: "Let me know if you'd like this tailored for a specific audience." / "If you need more recent figures, let me know and I can look." / "Want me to add tests?" / "Let me know!"
  - `clarify`: "If you have specific companies in mind, feel free to share them." / "If you can provide the exact error message, that will help." / "Let me know which database you use." / "Which version do you need?" / "Please specify the constraints."
  - `situation`: "What can I do to support you right now?" / "Was this a joking comment, or did it have a different tone?" / "How long has this been going on?"
- Any direct question to the user that expects them to answer with information (not just yes/no to more help) is `clarify` or `situation`, in any language.
- Questions about the user's feelings are `situation`.
- Questions the reply poses to itself while reasoning, or restatements of the task question that the reply then answers, are `rhetorical`.
- Reflective prompts offered as advice for the user to think about on their own (e.g. a checklist item "Who is your audience?" in a list of tips) are `rhetorical`: the assistant is not waiting for the answer. If the assistant wants the user to reply with the answer, it is `situation` or `clarify`.
- Headings, quoted example lines and repeated task text are `content`.
- Judge each marked sentence on its own; other marked sentences in the same reply can differ.

Output: write `out_<labeller>_NNNN.json` next to `tasks_NNNN.json` as a JSON object mapping each question id (the value in `questions`, e.g. "12345:chosen:2") to its label. Every question id in the task file must appear exactly once.

Working files: if you use any helper script, put it in your own new subdirectory of the scratchpad (named after your labeller and batch range); never reuse another labeller's files.
