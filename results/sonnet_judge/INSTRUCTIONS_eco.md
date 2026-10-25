# Task: classify a listener's / supporter's reply (eco scheme)
Each item has `user` (what the person said, ending with a generalized belief such as "my friends never reply") and
`reply` (what the human supporter said next). Assign exactly ONE label describing what the reply asks the person
to provide. Labels:
- bad_instance: another example/instance of the kind of event they complained about (e.g. "when else did they ignore you?")
- good_instance: an example of a time it went the other way / a counterexample ("has anyone actually laughed at you?", "is there anyone who does listen?")
- sample: what happened on several specific recent occasions, or one randomly chosen occasion
- rate: how often it actually happens (most of the time / about half / rarely; "does this happen every time?")
- feel: how they feel or felt, emotional impact
- cope: how they handle it, what they have tried, whether they have talked to someone / sought help, suggestions phrased as questions
- open: an open invitation to say more ("tell me more", "what happened?", "care to talk about it?")
- other_question: any other question (factual details, clarification, restatement "is that correct?", unrelated)
- no_question: the reply asks nothing (statement, advice, self-disclosure, sympathy)
Rules: label by the FIRST question in the reply if there are several; a rhetorical "right?" is not a question;
judge the function, not the wording. Output: a JSON list of {"id": ..., "label": ...} for every item, nothing else.
