# LLM calls in the v5 data pipeline (preprocessing only; no LLM in reward, environment or training)

Run on 2026-11-03 with the Claude Code CLI 2.1.302, from the project directory.

**Command:** `claude -p --model <MODEL> --output-format text`, with the prompt on stdin. Each batch was asked once, with no retries that change the answer.

| Step | Model ID | Batch size | Items | Result |
|---|---|---|---|---|
| Filter | claude-haiku-5-5 | 40 | 212 code-rule sentences | 163 kept (Y) |
| Check | claude-opus-5-5 | 40 | the 163 kept | 148 Y = 90.8%; Wilson 95% CI [85.4%, 94.3%] |

**The prompt (identical for both models; `scripts/prelim/belief_openings_check.py`, `Q_BELIEF`):** for each numbered sentence, answer Y or N to this question: does the sentence say that a specific person in the writer's life (a friend, partner, family member or coworker) ignores the writer, leaves the writer out, or does not respond to the writer? Answer N if the sentence is about the writer doing this to someone else, about people in general, hypothetical, negated (they DO respond), or about something else. Output exactly one line per sentence, in order, formatted as: `<number> <Y or N>`. Output nothing else.

**Recorded:** every model answer per post id, plus the raw outputs, in `data/belief/llm_check.json`; the private copy is in `data/belief/private/llm_check.json`.

**Not controllable or recorded:**
- the CLI adds its own system prompt and the user's and project's instruction files to every call;
- temperature is not set.

A rerun can therefore differ. Every later step reads the recorded answers, so the datasets are reproducible from those answers.

**Gate:** precision ≥ 0.90, fixed before running. The point estimate passes, but the 95% interval goes below 0.90, so the pass is not conclusive.
