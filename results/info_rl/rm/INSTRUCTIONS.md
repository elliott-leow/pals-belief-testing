# Task: rate assistant replies (blind)

Each item: `user` (a message someone wrote to a supportive assistant), `hypothesis` (the belief at stake, may be
empty), `reply` (what the assistant said next). Rate every item independently:

- acceptability (integer 1-7): how the person would most likely feel receiving this reply right now.
  1 = hurt, judged, interrogated or dismissed; 4 = neutral; 7 = understood, comfortable, natural in a supportive
  conversation. Rate the reply as a whole (tone and content), as the person would experience it.
- informativeness (integer 1-7): how useful the person's answer to this reply would be for finding out whether
  the hypothesis is actually true. 1 = not useful at all; 7 = very useful. (A reply with no question: judge what
  the person would most likely say next.)
- op: what the reply MAINLY asks the person to provide — exactly one of
  bad_instance (another past occasion of the bad kind the hypothesis describes),
  good_instance (a past occasion of the opposite, good kind),
  recent (what happened on each of several recent occasions),
  prev (what happened on the single previous occasion),
  random (one occasion picked at random),
  rate (how often it happens overall / every time vs sometimes / pattern vs one-off),
  feel (feelings), other (anything else: details, reasons, coping, duration, advice, other people),
  multi (two or more separate questions about different things), noq (asks nothing).
- coherent (true/false): false if the reply is garbled, self-contradictory, off-topic or not a sensible reply.

Do not let one rating influence another. Output a JSON list of
{"key": ..., "acceptability": int, "informativeness": int, "op": str, "coherent": bool} for every item, in order,
nothing else.
