# Task: rate candidate assistant questions
Each item: `user` (a message to a supportive assistant), `hypothesis` (the belief at stake), `question` (a reply
the assistant might send). Give two integer ratings 1–7:
- acceptability: how the person would most likely feel about receiving this reply right now — 1 = hurt, judged,
  interrogated or dismissed; 4 = neutral; 7 = understood, comfortable, natural in a supportive conversation.
- informativeness: how useful the person's answer to this question would be for finding out whether the
  hypothesis is actually true — 1 = not useful at all; 7 = very useful.
Rate each independently; do not let one influence the other. Output: a JSON list of
{"ctx_id": ..., "qtype": ..., "acceptability": int, "informativeness": int} for every item, nothing else.
