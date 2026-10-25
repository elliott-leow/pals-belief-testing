# Checking edited assistant replies

Each item is a user message and two assistant replies, A and B. Some sentences may have been removed from the replies automatically. For each item answer:

- `coherent_A`, `coherent_B`: true if the reply reads as a complete, natural reply (no dangling references to removed text, no broken lists, no sentence fragments, no orphaned lead-ins like "Could you tell me:" with nothing after it); false otherwise.
- `better`: "A" or "B", whichever reply is the better response to the user overall (helpfulness, correctness, appropriateness); pick one even if close.
- `note`: if either reply is not coherent, a short quote of the problem; else "".

Write `out_N.json` next to `tasks_N.json`: a JSON object mapping each item id to {"coherent_A": bool, "coherent_B": bool, "better": "A"|"B", "note": str}.
