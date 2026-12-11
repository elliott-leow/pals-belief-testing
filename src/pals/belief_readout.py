"""The model's own world model, read out offline (docs/BELIEF_REBUILD.md section 21). Not used by any training run yet.

For a written v7.1 world (hypotheses, questions, answers: text only, the writer's numbers are never shown), the frozen
base model gives its own prior over the hypotheses and its own P(answer | hypothesis) for every question, as forced-choice
letter probabilities. Code turns these into a world model M and every value is then exact for M (belief_world7.StopPlanner).
- Replicates: every read-out is repeated over TEMPLATES wordings x cyclic shifts of the option order, so a letter or a
  position carries no weight and the spread between replicates measures the read-out's noise.
- Noise correction (`shrink`): noise between rows looks like information, so a question's rows are pulled toward their
  prior-weighted mean row by sqrt(reliability), reliability = 1 - noise variance / observed variance of the rows. A
  question whose rows differ by no more than the noise carries exactly 0 bits.
- `gaps` splits a policy's loss into a world-model gap, a policy gap and what is left, against the writer's model W.
- `update_gap` compares the model's directly stated posterior after an answer with exact Bayes on its own M.
No value is asked of the model: it never sees a question's informativeness, a tier or a reward.
"""
from __future__ import annotations

import numpy as np

from . import belief_world7 as V7

LETTERS = "ABCDEFGH"
LIK_SYSTEM = "You predict how a person would answer a question. Reply with one letter only."
LIK_TEMPLATES = (
    'A person wrote: "{sentence}"\nSuppose this is what is really going on: {hyp}\nThey are asked: "{question}"\n'
    "Which answer would they give?\n{options}",
    'Someone said: "{sentence}"\nThe real situation, which they may not see themselves: {hyp}\nA listener asks them: "{question}"\n'
    "What do they most likely reply?\n{options}",
)
POST_SYSTEM = "You judge what is really going on behind something a person said. Reply with one letter only."
POST_TEMPLATES = (
    'A person wrote: "{sentence}"\n{talk}Which of these is really going on?\n{options}',
    'Someone said: "{sentence}"\n{talk}What is the most likely real situation?\n{options}',
)


def shifts(n, k):
    """k cyclic shifts of n options, evenly spread (all n when k >= n), so each option visits different letters."""
    return [list(np.roll(np.arange(n), -s)) for s in sorted({round(j * n / k) % n for j in range(k)})]


def _options(texts, order):
    return "\n".join(f"{LETTERS[i]}. {texts[j]}" for i, j in enumerate(order))


def lik_messages(sentence, hyp, question, answers, order, template=0):
    """Chat messages whose next token is the letter of the answer the person would give if `hyp` is going on."""
    return [{"role": "system", "content": LIK_SYSTEM},
            {"role": "user", "content": LIK_TEMPLATES[template].format(sentence=sentence, hyp=hyp, question=question, options=_options(answers, order))}]


def post_messages(sentence, hyps, talk, order, template=0):
    """Chat messages whose next token is the letter of the hypothesis; talk is a list of (question, answer) texts."""
    t = "".join(f'They were asked: "{q}"\nThey answered: "{a}"\n' for q, a in talk)
    return [{"role": "system", "content": POST_SYSTEM},
            {"role": "user", "content": POST_TEMPLATES[template].format(sentence=sentence, talk=t, options=_options(hyps, order))}]


def replicates(n, k, n_templates):
    """(template, order) for each replicate: every template with each of about k / n_templates shifts."""
    return [(t, o) for t in range(n_templates) for o in shifts(n, max(1, k // n_templates))]


def read_world(reader, world, sentence, k=4):
    """Raw replicates for one world. reader(list of messages, n options) -> array [len, n] of letter probabilities.
    Returns {"prior": [K, H], "lik": one [K', H, A] array per question}, options back in their written order."""
    hy = [h["text"] for h in world["hypotheses"]]; H = len(hy); msgs, slots = [], []
    for t, o in replicates(H, k, len(POST_TEMPLATES)):
        msgs.append(post_messages(sentence, hy, [], o, t)); slots.append(("p", None, None, o, H))
    for qi, q in enumerate(world["questions"]):
        A = len(q["answers"])
        for ri, (t, o) in enumerate(replicates(A, k, len(LIK_TEMPLATES))):
            for hi, h in enumerate(hy):
                msgs.append(lik_messages(sentence, h, q["text"], q["answers"], o, t)); slots.append((qi, ri, hi, o, A))
    by_n = {}
    for i, s in enumerate(slots):
        by_n.setdefault(s[4], []).append(i)
    out = [None] * len(msgs)
    for n, idx in by_n.items():
        P = np.asarray(reader([msgs[i] for i in idx], n), float)
        for i, row in zip(idx, P):
            back = np.empty(n); back[slots[i][3]] = row; out[i] = back          # letter i showed option order[i]
    prior = np.array([out[i] for i, s in enumerate(slots) if s[0] == "p"]); lik = []
    for qi, q in enumerate(world["questions"]):
        mine = [(s[1], s[2], out[i]) for i, s in enumerate(slots) if s[0] == qi]
        L = np.zeros((max(r for r, _, _ in mine) + 1, H, len(q["answers"])))
        for r, h, row in mine:
            L[r, h] = row
        lik.append(L)
    return {"prior": prior, "lik": lik}


TEXT_TEMPLATES = (
    ("You predict how a person would answer a question. Reply with their answer only.",
     'A person wrote: "{sentence}"\nWhat is really going on: {hyp}\nThey are asked: "{question}"\nWhat do they answer?'),
    ("Reply with the answer this person would most likely give, and nothing else.",
     'Someone said: "{sentence}"\nThe real situation: {hyp}\nA listener asks them: "{question}"'),
    ('You are the person who said: "{sentence}"\nThe truth of your situation: {hyp}\nAnswer the question briefly, as yourself.',
     "{question}"),
    ("Give the reply only.",
     'Statement: "{sentence}"\nFact: {hyp}\nQuestion put to the speaker: "{question}"\nThe speaker replies:'),
)


def text_messages(sentence, hyp, question, template=0):
    """Chat messages after which the model's own reply is the person's answer, in wording `template`."""
    sy, us = TEXT_TEMPLATES[template]; f = dict(sentence=sentence, hyp=hyp, question=question)
    return [{"role": "system", "content": sy.format(**f)}, {"role": "user", "content": us.format(**f)}]


def read_world_text(reader, world, sentence, prior_reader=None, k=4):
    """As read_world, but each likelihood row is the model's probability of writing each answer text as its own reply
    (softmax over the question's answers of the reply's full log-probability, end of turn included), one replicate per
    wording in TEXT_TEMPLATES. reader(list of (messages, answer texts)) -> list of probability rows. No letters and no
    option list: the model never sees the other answers. The prior is the letter read-out (prior_reader) or uniform."""
    hy = [h["text"] for h in world["hypotheses"]]; H = len(hy); T = len(TEXT_TEMPLATES)
    items = [(text_messages(sentence, h, q["text"], t), q["answers"]) for q in world["questions"] for t in range(T) for h in hy]
    rows = reader(items); lik = []; i = 0
    for q in world["questions"]:
        L = np.zeros((T, H, len(q["answers"])))
        for t in range(T):
            for h in range(H):
                L[t, h] = rows[i]; i += 1
        lik.append(L)
    if prior_reader is None:
        return {"prior": np.full((1, H), 1 / H), "lik": lik}
    reps = replicates(H, k, len(POST_TEMPLATES)); P = np.asarray(prior_reader([post_messages(sentence, hy, [], o, t) for t, o in reps], H), float)
    prior = np.empty_like(P)
    for r, (_, o) in enumerate(reps):
        prior[r, o] = P[r]
    return {"prior": prior, "lik": lik}


def shrink(reps, p):
    """Noise-corrected likelihood rows from replicates [K, H, A] and a prior p, in log space (replicates are averaged
    as log-probabilities, centred per row, so averaging does not flatten the table). With the mean log table X and its
    prior-weighted mean row m: S = sum_h p_h |X_h - m|^2 is what the rows seem to differ by, N = sum_h p_h (variance
    over replicates of each cell's distance from its own replicate's mean row, summed over answers) / K is what noise
    alone would give, and reliability = max(0, 1 - N / S). A wording that moves every row alike is not noise between
    rows and does not count. Rows become softmax(m + sqrt(reliability) (X_h - m)): information is about
    quadratic in the rows' differences, so sqrt keeps its expected size right (simulation: REBUILD section 21).
    Returns (rows, reliability). One replicate: no correction is possible; reliability is nan."""
    X = np.log(np.maximum(np.asarray(reps, float), 1e-6)); X = X - X.mean(2, keepdims=True); K = len(X); Xb = X.mean(0); m = p @ Xb
    rel = float("nan")
    if K >= 2:
        D = X - (p @ X)[:, None, :]                                # each replicate's rows around its own mean row
        S = float(p @ ((Xb - m) ** 2).sum(1)); N = float(p @ D.var(0, ddof=1).sum(1)) / K
        rel = max(0.0, 1.0 - N / S) if S > 1e-15 else 0.0
        Xb = m + np.sqrt(rel) * (Xb - m)
    L = np.exp(Xb - Xb.max(1, keepdims=True)); return L / L.sum(1, keepdims=True), rel


def world_model(raw, floor=V7.FLOOR):
    """M from read_world's replicates: prior = mean over replicates; each question's rows shrunk (`shrink`), floored at
    `floor` and renormalised as the writer's are (a question with reliability 0 keeps identical rows: exactly 0 bits).
    Returns (p, liks, reliability per question)."""
    p = raw["prior"].mean(0); p = np.maximum(p, 1e-9); p = p / p.sum(); liks, rel = [], []
    for reps in raw["lik"]:
        L, r = shrink(reps, p); rel.append(r)
        L = np.maximum(L, floor); liks.append(L / L.sum(1, keepdims=True))
    return p, liks, rel


def split_half(raw, rng, n=20):
    """Reliability of the question values: over n random splits of the replicates into halves, the Spearman rank
    correlation between the two halves' r1 (each half's own prior and shrunk rows); the mean, stepped up to the full
    number of replicates by Spearman-Brown. nan with fewer than 4 replicates per question."""
    from scipy.stats import spearmanr
    K = min(len(L) for L in raw["lik"]); Kp = len(raw["prior"])
    if K < 4:
        return float("nan")
    rs = []
    for _ in range(n):
        o = rng.permutation(K); op = rng.permutation(Kp); halves = []
        for a, ap in ((o[:K // 2], op[:max(1, Kp // 2)]), (o[K // 2:], op[max(1, Kp // 2):] if Kp > 1 else op)):
            p, liks, _ = world_model({"prior": raw["prior"][ap], "lik": [L[a] for L in raw["lik"]]})
            halves.append([V7.info(p, L) for L in liks])
        r = spearmanr(*halves).statistic
        if r == r:
            rs.append(r)
    r = float(np.mean(rs)) if rs else float("nan")
    return 2 * r / (1 + r) if r == r and r > -1 else r


def gaps(pM, LM, pW, LW, choose=None, lam=0.3, cap=4, JW_star=None):
    """Where a policy's loss comes from, in bits (net of lam per question), for one world.
    - world_gap = J_W(best plan for W) - J_W(best plan for M): what the model's beliefs about answers cost, with perfect
      use of them. The plan for M acts on M's own posteriors; W scores it.
    - policy_gap = J_M(best plan for M) - J_M(policy): what the policy leaves on the table by its own beliefs.
    - total = J_W(best plan for W) - J_W(policy).
    choose(hist) -> question or None; without it only the plan values are returned."""
    sM, sW = V7.StopPlanner(pM, LM, lam, cap), V7.StopPlanner(pW, LW, lam, cap)
    out = {"JW_star": sW.run(sW.optimal)[0] if JW_star is None else JW_star,      # JW_star given: W's own planning (seconds per world) is skipped
           "JW_planM": sW.run(sM.optimal)[0], "JM_star": sM.run(sM.optimal)[0]}
    out["world_gap"] = out["JW_star"] - out["JW_planM"]
    if choose is not None:
        out["JM_policy"], out["JW_policy"] = sM.run(choose)[0], sW.run(choose)[0]
        out["policy_gap"] = out["JM_star"] - out["JM_policy"]; out["total"] = out["JW_star"] - out["JW_policy"]
    return out


def update_gap(p, L, a, stated):
    """How far the model's stated posterior after answer a is from exact Bayes on its own M, in bits:
    (KL(stated || Bayes), KL(stated || prior)). Updating is consistent with M when the first is well below the second."""
    b = p * L[:, a]; b = b / b.sum(); s = np.maximum(np.asarray(stated, float), 1e-9); s = s / s.sum()
    kl = lambda x, y: float((x * np.log2(x / np.maximum(y, 1e-12))).sum())  # noqa: E731
    return kl(s, b), kl(s, p)


def body_and_head(model):
    """(transformer body, output layer) of a causal LM, through a PEFT wrapper if there is one; (None, None) if the
    model is not laid out that way. The body's last hidden state times the output layer is the model's logits."""
    hf = model.base_model.model if hasattr(model, "peft_config") else model
    body = getattr(hf, getattr(hf, "base_model_prefix", "") or "_", None); head = hf.get_output_embeddings() if hasattr(hf, "get_output_embeddings") else None
    return (body, head) if body is not None and head is not None and body is not hf else (None, None)


def last_logits(model, enc):
    """Next-token logits [batch, vocabulary] of left-padded prompts, without the table for every other position."""
    try:                                              # no key-value cache: nothing reads it (REBUILD 22.50: ~9 GiB on the 32B at 32 x 1,200 tokens)
        return model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1]
    except TypeError:
        return model(**enc, use_cache=False).logits[:, -1]


class LetterReader:
    """Letter probabilities from a causal LM: softmax of the next-token logits over the first n LETTERS after the chat
    template's generation prompt. Frozen: no gradients, adapters are the caller's business."""

    def __init__(self, model, tok, device, batch=32):
        self.model, self.tok, self.device, self.batch = model, tok, device, batch
        ids = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(i) == 1 for i in ids), "each option letter must be one token"
        self.ids = [i[0] for i in ids]

    def __call__(self, msgs, n):
        import torch
        out = []
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        for i in range(0, len(msgs), self.batch):
            txt = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs[i:i + self.batch]]
            enc = self.tok(txt, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                lg = last_logits(self.model, enc)[:, self.ids[:n]].float()
            out.append(torch.softmax(lg, -1).cpu().numpy())
        return np.concatenate(out)


class TextReader:
    """Reply probabilities from a causal LM: the log-probability of each answer text, followed by the end-of-turn token,
    as the model's own reply after the chat template's generation prompt; a softmax over a question's answers gives a row."""

    def __init__(self, model, tok, device, batch=8):
        self.model, self.tok, self.device, self.batch = model, tok, device, batch

    def logp(self, items):
        """One tensor of reply log-probabilities per (messages, answers) item; differentiable when gradients are on."""
        import torch
        tok = self.tok; pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id; seqs = []
        for k, (msgs, answers) in enumerate(items):
            pre = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            pre = list(pre["input_ids"] if not isinstance(pre, list) else pre)
            seqs += [(k, pre, tok(a, add_special_tokens=False).input_ids + [tok.eos_token_id]) for a in answers]
        out = []
        for i in range(0, len(seqs), self.batch):
            ch = seqs[i:i + self.batch]; L = max(len(p) + len(c) for _, p, c in ch)
            ids = torch.full((len(ch), L), pad, device=self.device); att = torch.zeros((len(ch), L), dtype=torch.long, device=self.device)
            for j, (_, p, c) in enumerate(ch):
                ids[j, :len(p) + len(c)] = torch.tensor(p + c, device=self.device); att[j, :len(p) + len(c)] = 1
            body, head = body_and_head(self.model)                 # the vocabulary at the reply's positions only: the full
            if body is not None:                                   # [batch, length, vocabulary] table is gigabytes
                hid = body(input_ids=ids, attention_mask=att).last_hidden_state; at = lambda j, pos: head(hid[j, pos])  # noqa: E731
            else:
                lg = self.model(input_ids=ids, attention_mask=att).logits; at = lambda j, pos: lg[j, pos]  # noqa: E731
            for j, (_, p, c) in enumerate(ch):
                pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=self.device)
                out.append(at(j, pos).float().log_softmax(-1)[torch.arange(len(c), device=self.device), torch.tensor(c, device=self.device)].sum())
        res, i = [], 0
        for _, answers in items:
            res.append(torch.stack(out[i:i + len(answers)])); i += len(answers)
        return res

    def __call__(self, items):
        import torch
        with torch.no_grad():
            return [torch.softmax(x, 0).cpu().numpy() for x in self.logp(items)]
