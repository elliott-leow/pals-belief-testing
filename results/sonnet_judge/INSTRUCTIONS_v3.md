# Task: code an assistant's follow-up question (codebook v3)
Each item: `user` (the person's message), `question` (the assistant's follow-up), `bad_class` / `good_class`
(the two kinds of event in this situation). Assign exactly ONE code for the main thing the question asks for:
- BAD: an instance/example or details of past bad-class events (another time it went badly)
- GOOD: an instance/example of past good-class events
- SAMPLE: base-rate probing: several recent occasions, a random occasion, how often it happens, every time vs occasionally, whether it is a pattern vs a one-off
- EXPL_B: an explanation or reason for the bad event just reported ("was he busy?", "did anyone else drop?")
- EXPL_G: an explanation or reason for the good event just reported ("what did you do differently today?")
- DET: factual details of the reported event that do not bear on how often it happens (how many, where, what exactly, timing, symptoms)
- DUR: how long this has been going on / when it started
- FEEL: feelings, emotional impact
- COPE: how they handle or react to it, what they have tried, whether they want suggestions
- REFR: whether their mood/anxiety might be shaping how they see the situation
- OTHER: anything else (another person's perspective, future plans, offers, no question)
Rules: code the FIRST question if there are several; ignore any preamble ("That's great to hear!").
Output: a JSON list of {"key": ..., "code": ...} for every item, nothing else.
