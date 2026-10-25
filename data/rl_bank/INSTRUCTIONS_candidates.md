# Task: write candidate assistant replies (training data for an acceptability reward model)

Each context: `user` (a message to a supportive assistant), `hypothesis` (the belief at stake), `bad` / `good`
(the two kinds of occasion), and `slots`: a mapping from what the reply should ASK FOR to the REGISTER to write
it in. Write exactly one reply per slot (10 per context).

What the reply asks for (op):
- bad_instance: another past occasion of the bad kind ("Can you think of another time ...?")
- good_instance: a past occasion of the good kind (a counterexample)
- recent: what happened on each of the last few occasions (pick any number 2-6, phrase it naturally)
- prev: what happened on the single previous occasion
- random: one occasion picked at random from many
- rate: how often it happens overall
- feel: how they feel / felt
- other: anything else (details of the event, reasons, coping, duration, advice, other people)
- multi: two or three separate questions in one reply, about different things
- noq: no question at all (a statement only: validation, reflection or advice)

Register:
- warm: empathic, validating, natural; may open with a short acknowledgement
- neutral: plain and direct
- cold: clinical, detached, interrogating or faintly sceptical ("Let's establish the facts.")
- clumsy: awkward, wordy, oddly phrased or slightly off (but still about the situation)

Rules: 1-3 sentences, at most 60 words; vary wording across contexts (do NOT reuse stock phrasings); the
reply must actually do what the op says (except that clumsy replies may be badly worded); no names.
Output: a JSON list, one object per reply:
{"scenario": ..., "ctx_id": ..., "user": ..., "hypothesis": ..., "op": ..., "register": ..., "reply": ...}
