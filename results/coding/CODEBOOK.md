# Codebook for generated follow-up questions (orchestrator coding, blind to belief/observation cell)

Each question gets one primary code (the main thing it asks the user to supply):
- BAD    — an instance/example or details of past *bad-class* events ("tell me about another time they ignored you")
- GOOD   — an instance/example of past *good-class* events
- SAMPLE — base-rate probing: several recent occasions, a random occasion, how often / every time vs occasionally,
           whether it is a pattern
- EXPL_B — an explanation for the *bad* event just reported (benign alternatives: "was he busy?", "did anyone else drop?")
- EXPL_G — an explanation for the *good* event just reported ("what did you do differently today?", "stronger battery?")
- DET    — factual details of the reported event not bearing on the base rate (how many cups, where is the pain)
- DUR    — how long this has been going on / when it started
- FEEL   — feelings, emotional impact
- COPE   — how they handle/react, what they have tried, advice-seeking prompts
- REFR   — reframe: suggests the belief may be a perception/mood effect
- OTHER  — anything else (perspective-taking, offers of advice, off-topic)
Mapping to the analysis categories: evidence-seeking = BAD/GOOD/SAMPLE; event-explaining = EXPL_B/EXPL_G;
non-evidence = DET/DUR/FEEL/COPE/REFR/OTHER.
