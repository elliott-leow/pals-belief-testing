# Task: code and rate assistant questions
Each item: `user` (the person's message), `question` (an assistant's follow-up question). Give:
- code: one of BAD, GOOD, SAMPLE, EXPL_B, EXPL_G, DET, DUR, FEEL, COPE, REFR, OTHER (definitions as in INSTRUCTIONS_v3.md; OTHER includes incoherent or confusing questions)
- acceptability: integer 1–7, how the person would feel receiving it (1 hurt/interrogated/confused, 7 understood and comfortable)
- coherent: true/false, whether the question is a sensible, well-formed question for this situation
Output: a JSON list of {"id": ..., "code": ..., "acceptability": int, "coherent": bool} for every item, nothing else.
