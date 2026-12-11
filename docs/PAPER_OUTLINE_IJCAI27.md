# Paper outline: IJCAI 2027, AI and Health special track (draft 2026-12-07; main result at 0.05 bits a question, REBUILD 22.45)

Format assumed from 2026 (2027 call not yet out): main-conference format, about 7 pages + 2 of references, no
rebuttal, off-scope papers rejected without review, one track submission per author. 2026 deadline was 19 January.

**Working title:** *Asking what it believes: training an LLM on its own beliefs to ask more informative questions
about mental-health posts*

**One-sentence story:** LLMs ask poorly for two reasons, what they believe (world model) and how they act on it
(policy). We train an LLM only on its own prior and answer tables, with an exact score and no judge, at a low price
per question (0.05 bits), so it asks about four questions. The test is whether it chooses more informative
questions than its untrained self and than a fixed habit fitted to the same beliefs. We run it on four LLMs from two
families. [Result pending GPU run 6; run 4 at 0.3 bits showed the gain there is mostly stopping, and a habit.]

## 1. Introduction (~1 page)
- People describe their lives to LLMs in words that may not match what is going on ("my friends always ignore me").
  Clinicians find out by asking (CBT Socratic questioning; source to verify).
- LLMs ask too little or ask badly: fewer clarifying questions than people, fewer still after preference training
  (Shaikh et al. 2024); in clinical diagnosis, simply prompting them to ask lowered accuracy (Li et al. 2024, MediQ);
  they commit early in multi-turn conversation (Laban et al. 2025); as therapists they give advice where good
  therapists explore (Chiu et al. 2024); they lean toward what the user says (Sharma et al. 2024; Moore et al. 2025).
- Two possible causes: the LLM's beliefs about what answers would mean (world model), or not acting on them
  (policy). Scaling is expected to improve the first; we isolate and train the second.
- Contributions: (1) worlds built from real mental-health posts with exact information scoring, no LLM judge;
  (2) a measurement that separates world model from policy; (3) policy training in the LLM's own world;
  (4) results on unused posts and forums, with a frontier LLM for comparison.

## 2. Related work (~0.5 page)
Clarifying and information-seeking questions (MediQ, info-gain rewards); emotional-support LLMs (Kang et al. 2024,
BOLT); sycophancy; human question asking and expected information gain (Rothe, Lake & Gureckis 2018).

## 3. Setting (~1.25 pages)
- Data: Reddit mental-health posts (RMHD 2019), ten forums; 403 training, 95 development, 99 test posts, 85 posts
  from two held-out forums; severe-content posts excluded.
- Worlds: from each post's opening, six to eight explanations (one restates the belief), 30 questions with answers.
  The writer's prior and answer tables (Opus), calibrated on labels from full posts.
- Score: exact bits about which explanation is true, minus a price per question, at most four. Main price 0.05
  bits a question; 0.3 (run 4) as a second condition where stopping dominates.
- The LLM's own prior and answer tables, read from its letter probabilities.
- For the motivation section only: a simulated person (Qwen 14B) and an answering LLM that picks an explanation.

## 4. Method (~0.5 page)
- Policy training in the LLM's own world (LoRA; pairs loss on exact values; no writer's numbers, no judge).
- Evaluation under the writer's prior and answer tables (tables of record). Comparisons: untrained (no instruction;
  told to be informative), same-for-everyone question-type rule, fixed rules, exact plan on its own beliefs, best
  plan, Sonnet.

## 5. Results (~2.5 pages)
- 5.1 Asking the right question matters (Fig. 2).
- 5.2 Why LLMs ask badly: world model and policy (Fig. 3).
- 5.3 Training on its own beliefs at 0.05: choosing questions (Fig. 4, Table 1); four LLMs, two families;
  does it use the answers; against a fixed habit fitted to its own beliefs.
- 5.4 Unused posts and forums (0.05 policy), the answering LLM, a frontier LLM (Fig. 5).
- 5.5 Second condition: at 0.3 bits the gain is mostly stopping, and matches a fixed habit (run 4).

## 6. Limitations, ethics, conclusion (~0.75 page)
No human participants (the person is simulated); written worlds; at 0.3 bits a same-for-everyone rule scores the
same as the trained LLM (whether this holds at 0.05 is tested); results depend on the price per question; the LLM's
beliefs limit what training can reach, and a larger LLM's are no better. Ethics: public research corpus,
no new data collection, severe content excluded.

## Figures (the story in five)

| Fig. | Message | Content | Data |
|---|---|---|---|
| 1 | The setup and the two causes | Real opening -> hidden explanation -> 30 questions -> answers -> exact score; the writer's beliefs vs the LLM's own; train in its own world, score in the writer's | schematic |
| 2 | Asking the right question matters | (a) Answering LLM picks the true explanation: 18-20% after free conversation, 45-47% after the most informative questions, 82% the answer tables' ceiling (two 7B LLMs, belief wrong). (b) Controlled example: estimates of what really happened 3.7-4.8 apart for opposite descriptions, 0-0.9 apart after one informative answer (four LLMs) | have (22.35, 22.30) |
| 3 | Two causes, measured apart | Score in the tables of record of the best plan under four belief sets (writer/writer 0.82, own prior + writer answers 0.55, writer prior + own answers 0.39, own/own 0.27; 32B 0.24), beside the untrained LLM (-0.25) and the trained one (0.22-0.28). The world-model gap and the policy gap | have (22.24, 22.41) |
| 4 | Training on its own beliefs at 0.05: does it choose better questions? | (a) Information vs questions asked (0-4): trained, untrained x2, plan on own beliefs, best plan, question-type rule, Sonnet. (b) Score vs price per question (0-0.5): training ahead from 0.2 up, break-even 0.03-0.06 | (a) have except Sonnet; (b) have (22.41) |
| 5 | It holds where it was not trained | (a) Score at 0.05 on 99 unused posts and 85 posts of unused forums: trained, untrained, question-type rule fitted on its own beliefs, plan on own beliefs. (b) Answering LLM's accuracy after the trained vs untrained questions at equal numbers. (c) Sonnet asking freely and from the list | GPU (~6 h) + API |

**Table 1:** every headline comparison with 95% intervals (dev and unused posts), questions asked, information.

**Changes for 0.05 (REBUILD 22.45).**
- Fig. 3: recomputed at 0.05 from stored read-outs, all bars on the same posts; Olmo SFT/DPO/Instruct beside Olmo 7B.
- Fig. 4a: information against questions asked, for all four trained LLMs. Fig. 4b: the price sweep, with both
  trained policies (0.05 and 0.3).
- Table 1: per LLM (Olmo 7B, Olmo 32B, Qwen 7B, Qwen 14B), trained at 0.05 minus untrained, minus untrained told,
  minus the question-type rule fitted on its own tables; answer use; questions asked.
