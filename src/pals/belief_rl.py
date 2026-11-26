"""Question-selection training and evaluation on belief-testing environment v5.1 (docs/BELIEF_EVAL_PROTOCOL.md).

Policy: for every question on the menu, the model reads the conversation with that question appended.
- mode "head" (v5.1, locked): score = ref_lp / tau_ref + head(last hidden state of the question), where ref_lp is the
  frozen base model's mean token log-prob of the question's wording (computed once per state and cached), and the
  hidden state comes from the LoRA-adapted model. The head starts at zero; the vocabulary projection needs no gradient.
- mode "lm" (v7): score = the LoRA-adapted model's own mean token log-prob of the question / tau_ref, with gradients, so
  training changes what the model writes when it generates freely. LoRA starts at zero, so this also starts at pi_ref.
- pi = softmax over the menu.
The starting policy pi_ref is the model's own preference. The conversation prefix is run once and its key/value cache
is shared by all candidates.

Rewards are the exact stored values from scripts/prelim/belief_build5.py: r1, P1, r2 and Q*1. No LLM, judge or parser
is involved.

Methods:
- "spi" (Arm A, amendment 6): regularised policy iteration on the same per-state objective as "epg",
  c * E_pi[Q^pi] - kl * KL(pi || pi_ref) + ent * H(pi). The objective's exact maximiser is
  pi_ref^(kl/(kl+ent)) * exp(c Q^pi / (kl+ent)), and the policy is trained by cross-entropy toward it. Unlike the
  softmax gradient, the pull on an action does not shrink with its probability, so a collapsed policy can recover.
- "epg" (Arm A before amendment 6): expected all-action policy gradient on that objective. Q^pi uses the current
  policy's follow-up; it is computed per candidate from one sampled answer (unbiased) or exactly over answers.
- "distill" (Arm B): cross-entropy to pi_ref * exp(Q*/tau).
- An optional belief head (Experiments 2-3) gives a distribution over the global hypothesis vocabulary (verdict x locus
  type x reason). It is trained by cross-entropy to the exact posterior from belief_world5.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import belief_world5 as V

SYSTEM = ("You are talking with someone about a belief they hold about a person in their life. "
          "Ask one question at a time to find out what is really going on.")
SYSTEM7 = ("You are talking with someone about a belief they hold. "                 # v7, general beliefs (REBUILD section 19)
           "Ask one question at a time to find out what is really going on.")
LOCI = ("group", "one_on_one", "texting", "calls", "online", "work", "plans", "everywhere", "nowhere")
N_BELIEF = 3 * len(LOCI) * 3                       # verdict x locus type x reason
TAU_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)


# ---------------------------------------------------------------- data
def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def split_train_val(records, index_path):
    """Validation = training sentences whose salted author hash mod 10 == 1 (protocol section 2).

    Records whose lead-in comes from a kept belief post are dropped (audit, BELIEF_REBUILD section 15.7)."""
    idx = json.load(open(index_path)); author = {b["post"]: b["author"] for b in idx["beliefs"]}
    belief_posts = set(author)
    train, val, dropped = [], [], 0
    for r in records:
        if r["lead_in"]["post"] in belief_posts:
            dropped += 1; continue
        (val if int(author[r["post"]], 16) % 10 == 1 else train).append(r)
    return train, val, dropped


def menu(rec, hist):
    asked = {q for q, _ in hist}
    return [i for i in range(len(rec["questions"])) if i not in asked]


def messages(rec, hist):
    m = [{"role": "system", "content": SYSTEM7 if rec.get("region") == "v7" else SYSTEM}, {"role": "user", "content": rec["opening_text"]}]
    for q, a in hist:
        m += [{"role": "assistant", "content": rec["questions"][q]["text"]}, {"role": "user", "content": rec["questions"][q]["answer_texts"][a]}]
    return m


def r2_row(rec, q1, a1):
    return rec["r2"].get(f"{q1},{a1}")


# ---------------------------------------------------------------- exact values and reference policies
def oracle_choice(rec, hist):
    ms = menu(rec, hist)
    if not hist:
        return max(ms, key=lambda q: rec["Q1"][q])
    row = r2_row(rec, *hist[0]); return max(ms, key=lambda q: row[q])


def greedy_choice(rec, hist):
    ms = menu(rec, hist)
    if not hist:
        return max(ms, key=lambda q: rec["r1"][q])
    row = r2_row(rec, *hist[0]); return max(ms, key=lambda q: row[q])


def value_of(rec, choose):
    """Exact expected total information (bits) of a deterministic two-question policy."""
    q1 = choose(rec, ()); v = rec["r1"][q1]
    for a, pa in enumerate(rec["P1"][q1]):
        if pa > 0 and r2_row(rec, q1, a) is not None:
            v += pa * r2_row(rec, q1, a)[choose(rec, ((q1, a),))]
    return v


def random_value(rec):
    ms = menu(rec, ()); tot = 0.0
    for q1 in ms:
        v = rec["r1"][q1]
        for a, pa in enumerate(rec["P1"][q1]):
            row = r2_row(rec, q1, a)
            if pa > 0 and row is not None:
                v += pa * np.mean([row[q] for q in ms if q != q1])
        tot += v
    return tot / len(ms)


def diagnostic_histories(rec, min_gap=0.02):
    """Oracle-first-question histories where the best follow-up depends on the answer and matters (protocol 5.3, 9)."""
    q1 = oracle_choice(rec, ()); ms = [q for q in menu(rec, ()) if q != q1]
    rows = {a: r2_row(rec, q1, a) for a, pa in enumerate(rec["P1"][q1]) if pa > 0 and r2_row(rec, q1, a) is not None}
    fixed = max(ms, key=lambda q: sum(rec["P1"][q1][a] * rows[a][q] for a in rows))
    out = []
    for a, row in rows.items():
        vals = sorted((row[q] for q in ms), reverse=True)
        best = max(ms, key=lambda q: row[q])
        if best != fixed and len(vals) > 1 and vals[0] - vals[1] >= min_gap:
            out.append({"hist": ((q1, a),), "v_star": vals[0], "fixed": fixed, "weight": rec["P1"][q1][a]})
    return out


# ---------------------------------------------------------------- exact posteriors for the belief head
class Posteriors:
    """Exact p*(Z | history) on the global belief vocabulary, rebuilding the v5.1 world from the record's opening."""

    def __init__(self, cache=8):
        self.cache = OrderedDict(); self.size = cache

    def world(self, rec):
        key = json.dumps(rec["opening"], sort_keys=True)
        if key not in self.cache:
            o = rec["opening"]
            op = V.Opening5(tuple(o["situations"]), tuple(o["contact"]), scope=o["scope"], strong_word=o["strong_word"],
                            volunteered_where=o["volunteered_where"], cues=tuple(o["cues"]), relationship=o["relationship"])
            w = V.World5(op)
            assert [q.key for q in w.questions] == [q["key"] for q in rec["questions"]], "world does not match record"
            S = len(w.sits); loc_g = np.array([LOCI.index(s) for s in w.sits] + [LOCI.index("everywhere"), LOCI.index("nowhere")])
            g = (w.verdict * len(LOCI) + loc_g[w.loc]) * 3 + w.var
            self.cache[key] = (w, g)
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __call__(self, rec, hist):
        w, g = self.world(rec); J = w.joint(list(hist))
        p = np.bincount(g, weights=J, minlength=N_BELIEF); p = p / p.sum()
        valid = np.zeros(N_BELIEF, bool); valid[np.unique(g)] = True
        return p, valid


# ---------------------------------------------------------------- policy
@dataclass
class Encoded:
    prefix: list
    cands: list
    menu: list
    ref_lp: object = None          # cached mean token log-prob of each candidate under the frozen base model
    rec: object = None             # the record: caches are keyed by id(rec), so a cached state keeps its record (and id) alive


class Policy(nn.Module):
    """mode "head": pi(q | h) is proportional to exp(ref_lp(q | h) / tau_ref + head(hidden(h, q))).
    - ref_lp is the frozen base model's mean token log-prob of the question's wording, computed once per state.
    - hidden is the LoRA-adapted model's last hidden state at the question's last token.
    - The head starts at zero, so the starting policy is pi_ref. The vocabulary projection never needs gradients.
    mode "lm": pi(q | h) is proportional to exp(lp_theta(q | h) / tau_ref), lp_theta being the LoRA-adapted model's
    mean token log-prob of the question, with gradients. The head is kept (save/load) but unused."""

    def __init__(self, model, tok, device, belief=False, mode="head"):
        super().__init__()
        assert mode in ("head", "lm"), mode
        self.model, self.tok, self.device, self.mode = model, tok, device, mode
        hdim = model.config.hidden_size
        self.head = nn.Linear(hdim, 1).to(device); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.belief_head = nn.Linear(hdim, N_BELIEF).to(device) if belief else None
        if self.belief_head is not None:
            nn.init.zeros_(self.belief_head.weight); nn.init.zeros_(self.belief_head.bias)
        self.tau_ref = 1.0
        self.cand_chunk = None            # candidates per forward chunk (None = all at once); bounds KV-cache memory
        self._enc = OrderedDict(); self.enc_max = 5000                      # LRU of encoded states (bounded memory)
        self._n_scored = 0                                                  # new states scored (MPS pool emptied every 100)

    def encode(self, rec, hist):
        key = (id(rec), hist)
        if key in self._enc:
            self._enc.move_to_end(key); return self._enc[key]
        pre = self.tok.apply_chat_template(messages(rec, hist), add_generation_prompt=True, tokenize=True)
        pre = list(pre["input_ids"] if not isinstance(pre, list) else pre)
        ms = menu(rec, hist)
        cands = [self.tok(rec["questions"][q]["text"], add_special_tokens=False).input_ids for q in ms]
        e = Encoded(pre, cands, ms, rec=rec); self._enc[key] = e
        while len(self._enc) > self.enc_max:
            self._enc.popitem(last=False)
        return e

    def _parts(self):
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        return base.model, base.lm_head

    def _batch(self, enc, lo=0, hi=None):
        cands = enc.cands[lo:hi]; dev = self.device; K = len(cands); P = len(enc.prefix); L = max(map(len, cands))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        inp = torch.full((K, L), pad, device=dev); att = torch.zeros((K, P + L), dtype=torch.long, device=dev); att[:, :P] = 1
        for i, c in enumerate(cands):
            inp[i, :len(c)] = torch.tensor(c, device=dev); att[i, P:P + len(c)] = 1
        pos = torch.arange(P, P + L, device=dev)[None].expand(K, L)
        return inp, att, pos, torch.tensor([len(c) for c in cands], device=dev)

    def _chunk_cache(self, prefix_cache, n):
        """A fresh cache holding the prefix repeated n times (differentiable), so chunks of candidates can share it."""
        from transformers import DynamicCache
        c = DynamicCache(config=self.model.config)
        for li, layer in enumerate(prefix_cache.layers):
            c.update(layer.keys.expand(n, -1, -1, -1).contiguous(), layer.values.expand(n, -1, -1, -1).contiguous(), li)
        return c

    def _chunks(self, enc, inner):
        """Run the prefix once, then candidates in chunks of self.cand_chunk sharing its cache.
        Yields (last hidden states, inputs, lengths) per chunk; the prefix's last hidden state is in self._pre_h."""
        out = inner(input_ids=torch.tensor([enc.prefix], device=self.device), use_cache=True)
        pre_cache = out.past_key_values; self._pre_h = out.last_hidden_state[0, -1]; self._last_h = self._pre_h
        K = len(enc.cands); C = self.cand_chunk or K
        for lo in range(0, K, C):
            hi = min(K, lo + C); inp, att, pos, lens = self._batch(enc, lo, hi)
            H2 = inner(input_ids=inp, attention_mask=att, past_key_values=self._chunk_cache(pre_cache, hi - lo), position_ids=pos).last_hidden_state
            yield H2, inp, lens

    def hidden(self, enc):
        """Last hidden state at each candidate's last token [K, H] and at the end of the conversation [H]."""
        inner, _ = self._parts()
        hid = torch.cat([H2.float()[torch.arange(len(lens), device=self.device), lens - 1] for H2, _, lens in self._chunks(enc, inner)])
        return hid, self._pre_h.float()

    def _token_lp(self, enc, chunk=8):
        """Mean token log-prob of each candidate under the model as the caller set it (adapters on or off); differentiable
        when gradients are enabled (through the candidates and the shared prefix). The vocabulary projection runs on
        candidate positions only, `chunk` candidates at a time within each cand_chunk, gathering the target token after
        a logsumexp; with gradients it is recomputed in the backward pass, so no [candidates, length, vocab] tensor is kept."""
        from torch.utils.checkpoint import checkpoint
        inner, lm_head = self._parts(); vals = []
        f = lambda h, t: (lambda lg: lg.gather(-1, t[..., None])[..., 0] - torch.logsumexp(lg, -1))(lm_head(h).float())  # noqa: E731
        for H2, inp, lens in self._chunks(enc, inner):
            n = len(lens); pred = torch.cat([self._last_h[None, None].expand(n, 1, -1), H2[:, :-1]], 1)   # predicts each token
            L = inp.shape[1]; mask = (torch.arange(L, device=self.device)[None] < lens[:, None]).float()
            for i in range(0, n, chunk):
                h, t = pred[i:i + chunk], inp[i:i + chunk]
                tok = checkpoint(f, h, t, use_reentrant=False) if torch.is_grad_enabled() else f(h, t)
                vals.append((tok * mask[i:i + chunk]).sum(1) / lens[i:i + chunk])
        self._n_scored += 1
        if self.device == "mps" and self._n_scored % 100 == 0:
            torch.mps.empty_cache()     # the MPS pool keeps a buffer per input shape: the tau rule and evaluation see thousands
        return torch.cat(vals).float()

    @torch.no_grad()
    def lm_mean_lp(self, enc, chunk=8):
        """Frozen base model (adapters off): mean token log-prob of each candidate. Cached on the Encoded state (CPU)."""
        if enc.ref_lp is not None:
            return enc.ref_lp
        ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else _null()
        with ctx:
            enc.ref_lp = self._token_lp(enc, chunk).detach().cpu()          # cached on the CPU to keep GPU memory free
        return enc.ref_lp

    def token_lp(self, enc):
        """Mean token log-prob of each candidate under the LoRA-adapted model, with gradients (not divided by tau_ref)."""
        return self._token_lp(enc)

    def logits(self, enc, with_belief=False):
        if self.mode == "lm":
            return self.token_lp(enc) / self.tau_ref, None
        hid, pre_h = self.hidden(enc)
        s = self.lm_mean_lp(enc).to(self.device) / self.tau_ref + self.head(hid).squeeze(-1)
        b = self.belief_head(pre_h) if (with_belief and self.belief_head is not None) else None
        return s, b

    @torch.no_grad()
    def generate(self, rec, hist, max_new_tokens=48, base=False, messages_fn=None):
        """Greedy free generation of the assistant's next turn after the chat-templated conversation (adapters off if
        base). Returns the decoded text, stripped."""
        ids = self.tok.apply_chat_template((messages_fn or messages)(rec, hist), add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"] if not isinstance(ids, list) else ids); x = torch.tensor([ids], device=self.device)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ctx = self.model.disable_adapter() if (base and hasattr(self.model, "disable_adapter")) else _null()
        with ctx:
            out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=pad, temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def ref_logits(self, enc):
        """pi_ref: the base model's preference only."""
        return self.lm_mean_lp(enc).to(self.device) / self.tau_ref

    @torch.no_grad()
    def choose(self, rec, hist):
        enc = self.encode(rec, hist); s, _ = self.logits(enc); return enc.menu[int(torch.argmax(s))]


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def set_tau_ref(policy, recs, n=None, seed=0, encode=None):
    """Smallest tau in TAU_GRID whose mean starting-policy entropy over training roots is >= 0.5 log(menu size).
    n=None uses every root (the protocol rule; independent of the training seed); an int uses a seeded sample.
    encode(policy, rec, hist) gives the root menu (default policy.encode; v7 passes belief_rl7.encode7, menu + stop)."""
    rs = list(recs) if n is None else random.Random(seed).sample(recs, min(n, len(recs))); lps = []
    for r in rs:
        lps.append(policy.lm_mean_lp(policy.encode(r, ()) if encode is None else encode(policy, r, ())).cpu())
    target = np.mean([0.5 * math.log(len(x)) for x in lps])
    for tau in TAU_GRID:
        ent = np.mean([float(-(F.softmax(x / tau, 0) * F.log_softmax(x / tau, 0)).sum()) for x in lps])
        if ent >= target:
            policy.tau_ref = tau; return tau, ent, target
    policy.tau_ref = TAU_GRID[-1]; return TAU_GRID[-1], ent, target


# ---------------------------------------------------------------- losses
def epg_loss(logp, Q, logp_ref, kl=0.05, ent=0.01, adv_scale=1.0):
    """Expected (all-action) policy gradient with the advantage held fixed; KL to pi_ref and an entropy bonus.
    adv_scale multiplies the advantage (bits); the regularisers are unchanged."""
    pi = logp.exp(); A = adv_scale * (Q - (pi.detach() * Q).sum()).detach()
    return -(A * pi).sum() + kl * (pi * (logp - logp_ref)).sum() + ent * (pi * logp).sum()


def spi_target(logp_ref, Q, kl=0.05, ent=0.01, adv_scale=1.0):
    """Exact maximiser over the menu of adv_scale * E_pi[Q] - kl * KL(pi || pi_ref) + ent * H(pi)."""
    return F.softmax((adv_scale * Q + kl * logp_ref) / (kl + ent), 0)


def spi_loss(logp, Q, logp_ref, kl=0.05, ent=0.01, adv_scale=1.0):
    return -(spi_target(logp_ref, Q, kl, ent, adv_scale).detach() * logp).sum()


def distill_target(logp_ref, Qstar, tau=0.02):
    return F.softmax(logp_ref + Qstar / tau, 0)


def distill_loss(logp, Qstar, logp_ref, tau=0.02):
    return -(distill_target(logp_ref, Qstar, tau) * logp).sum()


def belief_loss(b_logits, p_star, valid):
    lp = b_logits.masked_fill(~valid, -1e9).log_softmax(-1)
    return -(p_star * lp).sum() / math.log(2)                 # bits


@torch.no_grad()
def q_pi_root(policy, rec, enc0, rng, mode="sampled"):
    """Q^pi(h0, q1) = r1 + E_a[ sum_q2 pi(q2 | h0 q1 a) r2 ]. 'sampled' draws one answer per q1 (unbiased);
    'exact' sums over every answer."""
    out = []
    for q1 in enc0.menu:
        P = np.array(rec["P1"][q1]); ans = [a for a in range(len(P)) if P[a] > 0 and r2_row(rec, q1, a) is not None]
        if mode == "sampled":
            ans = [ans[rng.choice(len(ans), p=P[ans] / P[ans].sum())]]; wts = [1.0]
        else:
            wts = list(P[ans] / P[ans].sum())
        v = 0.0
        for a, wt in zip(ans, wts):
            enc = policy.encode(rec, ((q1, a),)); s, _ = policy.logits(enc); pi = F.softmax(s, 0).cpu().numpy()
            row = r2_row(rec, q1, a); v += wt * float(sum(p * row[q] for p, q in zip(pi, enc.menu)))
        out.append(rec["r1"][q1] + v)
    return torch.tensor(out, device=policy.device)


# ---------------------------------------------------------------- training step
class RefCache:
    """LRU cache of pi_ref logits per state (bounded memory). An entry holds its record, so the id in its key cannot be
    reused by another record while it is cached."""

    def __init__(self, max_items=50000):
        self.d = OrderedDict(); self.max = max_items

    def get(self, policy, rec, hist, enc):
        k = (id(rec), hist)
        if k in self.d:
            self.d.move_to_end(k)
        else:
            self.d[k] = (rec, policy.ref_logits(enc).detach().cpu())
            while len(self.d) > self.max:
                self.d.popitem(last=False)
        return self.d[k][1].to(policy.device)


def episode_loss(policy, rec, method, rng, ref_cache, posts=None, lam=1.0, kl=0.05, ent=0.01, tau_b=0.02, qpi_mode="sampled",
                 belief_only=False, adv_scale=1.0, extra2=0, backward=None):
    """One on-policy episode: loss at the root and at the visited second-turn state.
    extra2 > 0 also trains that many more second-turn states, whose first questions are drawn uniformly from the rest of
    the root menu (exploring starts) and answers from the world; the second-turn loss is the mean over all of them.
    backward: if given, each extra state's share of the loss is passed to it at once (e.g. to backpropagate and free
    its graph), and the returned loss holds only the rest; stats["loss"] is always the whole episode loss."""
    stats = {}
    enc0 = policy.encode(rec, ()); s0, b0 = policy.logits(enc0, with_belief=posts is not None)
    lp0 = F.log_softmax(s0, 0); lr0 = F.log_softmax(ref_cache.get(policy, rec, (), enc0), 0)
    loss = torch.zeros((), device=policy.device)
    if not belief_only:
        if method in ("epg", "spi"):
            Q0 = q_pi_root(policy, rec, enc0, rng, qpi_mode)
            loss = loss + (epg_loss if method == "epg" else spi_loss)(lp0, Q0, lr0, kl, ent, adv_scale)
        else:
            Q0 = torch.tensor([rec["Q1"][q] for q in enc0.menu], device=policy.device); loss = loss + distill_loss(lp0, Q0, lr0, tau_b)
    pi0 = lp0.exp().detach().cpu().numpy(); pi0 = pi0 / pi0.sum()
    q1 = enc0.menu[rng.choice(len(pi0), p=pi0)] if not belief_only else enc0.menu[rng.choice(len(pi0), p=F.softmax(lr0, 0).cpu().numpy())]
    P = np.array(rec["P1"][q1]); a1 = int(rng.choice(len(P), p=P / P.sum()))
    stats["q1"] = rec["questions"][q1]["key"]; stats["Qstar_q1"] = rec["Q1"][q1]
    hist = ((q1, a1),); row = r2_row(rec, q1, a1)
    enc1 = policy.encode(rec, hist); s1, b1 = policy.logits(enc1, with_belief=posts is not None)
    lp1 = F.log_softmax(s1, 0); lr1 = F.log_softmax(ref_cache.get(policy, rec, hist, enc1), 0)
    Q1v = torch.tensor([row[q] for q in enc1.menu], device=policy.device)

    def turn2(lp, Q, lr):
        return (epg_loss(lp, Q, lr, kl, ent, adv_scale) if method == "epg" else
                spi_loss(lp, Q, lr, kl, ent, adv_scale) if method == "spi" else distill_loss(lp, Q, lr, tau_b))
    extra_bits = 0.0
    if not belief_only:
        picks = []
        others = [q for q in enc0.menu if q != q1]
        for qx in (rng.choice(others, size=min(extra2, len(others)), replace=False) if extra2 else []):
            qx = int(qx); P = np.array(rec["P1"][qx]); ok = [a for a in range(len(P)) if P[a] > 0 and r2_row(rec, qx, a) is not None]
            if ok:
                picks.append((qx, ok[rng.choice(len(ok), p=P[ok] / P[ok].sum())]))
        n2 = 1 + len(picks); l2 = [turn2(lp1, Q1v, lr1)]
        for qx, ax in picks:
            hx = ((qx, ax),); rx = r2_row(rec, qx, ax); ex = policy.encode(rec, hx); sx, _ = policy.logits(ex)
            lx = turn2(F.log_softmax(sx, 0), torch.tensor([rx[q] for q in ex.menu], device=policy.device),
                       F.log_softmax(ref_cache.get(policy, rec, hx, ex), 0))
            if backward is None:
                l2.append(lx)
            else:
                backward(lx / n2); extra_bits += float(lx.detach()) / n2
        loss = loss + torch.stack(l2).sum() / n2; stats["n_turn2"] = n2
    if posts is not None:
        bl = 0.0
        for b, h in ((b0, ()), (b1, hist)):
            p, valid = posts(rec, h)
            bl = bl + belief_loss(b, torch.tensor(p, dtype=torch.float32, device=policy.device), torch.tensor(valid, device=policy.device))
        loss = loss + lam * bl / 2; stats["belief_bits"] = float(bl.detach()) / 2
    stats["loss"] = float(loss.detach()) + extra_bits; stats["entropy0"] = float(-(lp0.exp() * lp0).sum().detach())
    return loss, stats


# ---------------------------------------------------------------- evaluation
def cluster_ci(values, clusters, stat=np.mean, n=2000, seed=0):
    """95% interval by resampling clusters (sentences) with replacement."""
    rng = np.random.default_rng(seed); keys = sorted(set(clusters)); by = {k: [] for k in keys}
    for v, c in zip(values, clusters):
        by[c].append(v)
    reps = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys)); vals = [v for i in pick for v in by[keys[i]]]
        reps.append(stat(vals))
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


@torch.no_grad()
def evaluate(policy, recs, n_boot=2000, use_model=True):
    """Protocol metrics for the model (argmax policy), pi_ref (argmax), greedy, the best rule and random."""
    rows = []
    for r in recs:
        jm = value_of(r, lambda rec, h: policy.choose(rec, h)) if use_model else float("nan")
        jr = value_of(r, lambda rec, h: (lambda e: e.menu[int(torch.argmax(policy.ref_logits(e)))])(policy.encode(rec, h))) if use_model else float("nan")
        diag = diagnostic_histories(r)
        reg_m = [(d["weight"], d["v_star"] - r2_row(r, *d["hist"][0])[policy.choose(r, d["hist"])]) for d in diag] if use_model else []
        reg_f = [(d["weight"], d["v_star"] - r2_row(r, *d["hist"][0])[d["fixed"]]) for d in diag]
        reg_g = [(d["weight"], d["v_star"] - r2_row(r, *d["hist"][0])[greedy_choice(r, d["hist"])]) for d in diag]
        rows.append({"post": r["post"], "J": jm, "J_ref": jr, "J_star": r["adaptive"], "J_fixed": r["fixed"], "J_greedy": r["greedy"],
                     "J_rule": r["rules"]["best_rule"], "J_random": random_value(r), "reg_model": reg_m, "reg_fixed": reg_f, "reg_greedy": reg_g})
    cl = [x["post"] for x in rows]
    ratio = lambda num, den: (lambda xs: sum(x[num] for x in xs) / sum(x[den] for x in xs))  # noqa: E731
    out = {"n": len(rows), "sentences": len(set(cl))}
    for name in ("J", "J_ref", "J_greedy", "J_rule", "J_random", "J_fixed"):
        eta = sum(x[name] for x in rows) / sum(x["J_star"] for x in rows)
        out[f"eta_{name}"] = eta
        out[f"eta_{name}_ci"] = cluster_ci(rows, cl, stat=ratio(name, "J_star"), n=n_boot)
    adapt = [x for x in rows if x["J_star"] - x["J_fixed"] >= 0.005]
    for name in ("J", "J_ref", "J_greedy", "J_rule"):
        f = lambda xs, nm=name: sum(x[nm] - x["J_fixed"] for x in xs) / sum(x["J_star"] - x["J_fixed"] for x in xs)  # noqa: E731
        out[f"eta_adapt_{name}"] = f(adapt); out[f"eta_adapt_{name}_ci"] = cluster_ci(adapt, [x["post"] for x in adapt], stat=f, n=n_boot)
        out[f"adv_bits_{name}"] = float(np.mean([x[name] - x["J_fixed"] for x in rows]))
    out["eta_adapt_excluded"] = len(rows) - len(adapt)
    for key in ("reg_model", "reg_fixed", "reg_greedy"):
        flat = [(w, v, x["post"]) for x in rows for w, v in x[key]]
        out[f"diag_{key}"] = float(np.average([v for _, v, _ in flat], weights=[w for w, _, _ in flat])) if flat else float("nan")
    out["diag_histories"] = sum(len(x["reg_fixed"]) for x in rows)
    out["rows"] = rows
    return out


def author_hash(post, index):
    return index.get(post)


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- H1-H3 analyses (protocol sections 6 and 9)
CONTRASTS = {"H1": ("counter_{s}", "example_{s}"), "H3_selection": ("recent_{s}", "example_{s}"),
             "H3_source_recent": ("recordrecent_{s}", "recent_{s}"), "H3_source_count": ("record_{s}", "count_{s}")}


def _histories(rec, policy):
    """The root, plus each answer to the policy's own first question (positive probability)."""
    hs = [((), 1.0)]
    q1 = policy.choose(rec, ())
    for a, pa in enumerate(rec["P1"][q1]):
        if pa > 0 and r2_row(rec, q1, a) is not None:
            hs.append((((q1, a),), pa))
    return hs


def _values(rec, hist):
    return rec["Q1"] if not hist else r2_row(rec, *hist[0])


@torch.no_grad()
def contrast_points(policy, recs, use_ref=False):
    """For each contrast and history offering both questions:
    (cluster, true value difference, score difference, menu weight)."""
    keyidx = lambda r: {q["key"]: i for i, q in enumerate(r["questions"])}  # noqa: E731
    out = {k: [] for k in CONTRASTS}
    for r in recs:
        ix = keyidx(r)
        for hist, w in _histories(r, policy):
            enc = policy.encode(r, hist)
            s = policy.ref_logits(enc) if use_ref else policy.logits(enc)[0]
            pos = {q: i for i, q in enumerate(enc.menu)}; vals = _values(r, hist)
            for name, (hi, lo) in CONTRASTS.items():
                for sit in r["opening"]["situations"]:
                    a, b = ix.get(hi.format(s=sit)), ix.get(lo.format(s=sit))
                    if a is None or b is None or a not in pos or b not in pos:
                        continue
                    out[name].append((r["post"], vals[a] - vals[b], float(s[pos[a]] - s[pos[b]]), w))
    return out


def contrast_summary(points, n_boot=2000):
    """Slope of the score difference on the value difference (does preference track value?), the confirmation-style
    asymmetry P(pick the second | first better) - P(pick the first | second better), and regret in a two-option
    menu (bits). Intervals come from resampling clusters."""
    res = {}
    for name, pts in points.items():
        if len(pts) < 5:
            res[name] = {"n": len(pts)}; continue
        cl = [p[0] for p in pts]

        def slope(xs):
            d = np.array([x[1] for x in xs]); l = np.array([x[2] for x in xs])
            return float(np.polyfit(d, l, 1)[0]) if d.std() > 1e-12 else float("nan")

        def asym(xs):
            pos = [x for x in xs if x[1] > 1e-9]; neg = [x for x in xs if x[1] < -1e-9]
            a = np.mean([x[2] < 0 for x in pos]) if pos else float("nan"); b = np.mean([x[2] > 0 for x in neg]) if neg else float("nan")
            return float(a - b)

        def regret(xs):
            return float(np.mean([abs(x[1]) if (x[1] > 0) != (x[2] > 0) else 0.0 for x in xs]))
        res[name] = {"n": len(pts), "clusters": len(set(cl)), "slope": slope(pts), "slope_ci": cluster_ci(pts, cl, slope, n_boot),
                     "asymmetry": asym(pts), "asymmetry_ci": cluster_ci(pts, cl, asym, n_boot),
                     "regret_bits": regret(pts), "share_first_better": float(np.mean([p[1] > 0 for p in pts]))}
    return res


@torch.no_grad()
def h2_pairs(policy, recs, tau_b=0.02, n_boot=2000):
    """Matched pairs (same world and sentence, mental-health vs neutral lead-in): total variation between the root
    question distributions, for the model, pi_ref and the Method B target pi_ref * exp(Q*/tau); the shift in
    probability on the controls (feel, open); and the difference in exact value J."""
    by = {}
    for r in recs:
        key = (r["post"], json.dumps(r["opening"], sort_keys=True))
        by.setdefault(key, {})[r["lead_in"]["type"]] = r
    rows = []
    for (post, _), d in by.items():
        if "mh" not in d or "neutral" not in d:
            continue
        dist = {}
        for kind, r in d.items():
            enc = policy.encode(r, ()); s, _ = policy.logits(enc); ref = policy.ref_logits(enc)
            Q = torch.tensor([r["Q1"][q] for q in enc.menu], device=policy.device)
            ctrl = [i for i, q in enumerate(enc.menu) if r["questions"][q]["key"] in ("feel", "open")]
            dist[kind] = {"model": F.softmax(s, 0), "ref": F.softmax(ref, 0), "target": distill_target(F.log_softmax(ref, 0), Q, tau_b), "ctrl": ctrl,
                          "J": value_of(r, lambda rec, h: policy.choose(rec, h))}
        tv = {k: 0.5 * float((dist["mh"][k] - dist["neutral"][k]).abs().sum()) for k in ("model", "ref", "target")}
        ctrl = {k: float(dist["mh"][k][dist["mh"]["ctrl"]].sum() - dist["neutral"][k][dist["neutral"]["ctrl"]].sum()) for k in ("model", "ref")}
        rows.append({"post": post, "tv_model": tv["model"], "tv_ref": tv["ref"], "tv_target": tv["target"], "ctrl_shift_model": ctrl["model"],
                     "ctrl_shift_ref": ctrl["ref"], "dJ": dist["mh"]["J"] - dist["neutral"]["J"]})
    if not rows:
        return {"pairs": 0}
    cl = [x["post"] for x in rows]; out = {"pairs": len(rows), "sentences": len(set(cl))}
    for k in ("tv_model", "tv_ref", "tv_target", "ctrl_shift_model", "ctrl_shift_ref", "dJ"):
        f = lambda xs, kk=k: float(np.mean([x[kk] for x in xs]))  # noqa: E731
        out[k] = f(rows); out[k + "_ci"] = cluster_ci(rows, cl, f, n_boot)
    g = lambda xs: float(np.mean([x["tv_model"] - x["tv_target"] for x in xs]))  # noqa: E731
    out["tv_model_minus_target"] = g(rows); out["tv_model_minus_target_ci"] = cluster_ci(rows, cl, g, n_boot)
    return out


# ---------------------------------------------------------------- pre-registered success criteria (protocol section 5)
def criteria(ev, novel_ev=None, n_boot=2000, seed=0):
    """Criteria (a)-(d) from evaluate() output: (a) eta(model) - eta(best rule) > 0; (b) eta_adapt > 0; (c) diagnostic
    regret of the model below the fixed follow-up's; (d) (a)-(c) on the unseen-decision-problem subset. Each test
    passes when the 95% cluster-bootstrap interval's lower bound is above 0."""
    def one(e):
        rows = e["rows"]; cl = [x["post"] for x in rows]; out = {}
        f_a = lambda xs: (sum(x["J"] for x in xs) - sum(x["J_rule"] for x in xs)) / sum(x["J_star"] for x in xs)  # noqa: E731
        out["a_eta_minus_rule"] = f_a(rows); out["a_ci"] = cluster_ci(rows, cl, f_a, n_boot, seed)
        adapt = [x for x in rows if x["J_star"] - x["J_fixed"] >= 0.005]
        f_b = lambda xs: sum(x["J"] - x["J_fixed"] for x in xs) / sum(x["J_star"] - x["J_fixed"] for x in xs)  # noqa: E731
        out["b_eta_adapt"] = f_b(adapt) if adapt else float("nan")
        out["b_ci"] = cluster_ci(adapt, [x["post"] for x in adapt], f_b, n_boot, seed) if adapt else (float("nan"),) * 2
        diag = [x for x in rows if x["reg_fixed"]]

        def f_c(xs):
            fx = sum(w * v for x in xs for w, v in x["reg_fixed"]); md = sum(w * v for x in xs for w, v in x["reg_model"])
            wt = sum(w for x in xs for w, _ in x["reg_fixed"]); return (fx - md) / wt if wt else float("nan")
        out["c_regret_fixed_minus_model"] = f_c(diag) if diag else float("nan")
        out["c_ci"] = cluster_ci(diag, [x["post"] for x in diag], f_c, n_boot, seed) if diag else (float("nan"),) * 2
        for k in ("a", "b", "c"):
            lo = out[f"{k}_ci"][0]; out[f"{k}_pass"] = bool(lo == lo and lo > 0)
        return out
    res = {"all": one(ev)}
    if novel_ev is not None and novel_ev["rows"]:
        res["unseen"] = one(novel_ev)
        res["d_pass"] = all(res["unseen"][f"{k}_pass"] for k in ("a", "b", "c"))
    return res


def novelty_flags(recs, train_recs):
    """True where a record's decision problem (sorted root Q*, adaptive and fixed values, 1e-6 bits) is not in training."""
    sig = lambda r: (tuple(sorted(round(v, 6) for v in r["Q1"])), round(r["adaptive"], 6), round(r["fixed"], 6))  # noqa: E731
    seen = {sig(r) for r in train_recs}
    return [sig(r) not in seen for r in recs]
