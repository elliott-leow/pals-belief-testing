"""Which training method improves the questioning policy and leaves the world model alone (docs/BELIEF_REBUILD.md
section 22; small local models, not the GPU experiment). No LLM gives a reward: values are exact, from the writer's
tables (W) or from the frozen base model's own read-out table (M, belief_readout).

Usage: PYTHONPATH=src python scripts/prelim/policy_wm_exp.py CMD --model HF_NAME [--device mps|cuda] [--readout letters|text]
  facts              is the read-out a valid instrument: both read-outs and a direct question against the fact table of
                     scripts/prelim/simple_worlds.py (448 facts the model should know)
  preview            read-out quality of the base model on 12 training worlds
  base               read out the base model's world model for all 134 worlds (cached), set tau_ref and the sharpness
  train --arm ARM    train one arm, score its policy and read its world model again on the development worlds
  report             the table of all finished arms and the section-22 decision rule
Arms: distill_W, dpo_W, distill_M, dpo_M, distill_W_anchor, dpo_W_anchor, head_frozen.
Data: train/validation worlds outside the held-out subreddits only (private/v71/exp_build); dev = validation + the 34
train worlds listed in data/belief/v71_dev_posts.json (drawn once by random.Random(22); worlds written later only add to
training; the extra development worlds of data/belief/v71_dev_posts2.json, if present, are taken out of training too).
Output: private/v71/exp_policy_wm/<model tag>/.
Since 2026-11-14 (REBUILD 22.5/22.6) `train` also: holds out --select training worlds and keeps the weights of the pass
whose first move is worth most on them; logs a curve per pass (select, training and development worlds); saves a
checkpoint per pass and continues from it; scores the policy on training worlds; scores it with the opening hidden and
blind to the last answer; reports fixed baselines that need no model; saves the trained weights.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pals import belief_readout as RO  # noqa: E402
from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402
import simple_worlds as SW  # noqa: E402

DATA = ROOT / "data/belief/private/v71/exp_build"
OUT = ROOT / "data/belief/private/v71/exp_policy_wm"
ARMS = ("distill_W", "dpo_W", "distill_M", "dpo_M", "distill_W_anchor", "dpo_W_anchor", "head_frozen", "dpo_d_anchor", "top_d_anchor", "topgen_d_anchor", "dpo_d_M_anchor", "soft_d_anchor", "soft_d_M_anchor", "softk_d_anchor")
D_ARMS = ("dpo_d_anchor", "top_d_anchor", "topgen_d_anchor", "dpo_d_M_anchor", "soft_d_anchor", "soft_d_M_anchor", "softk_d_anchor")   # run 3 (REBUILD 22.13): the policy chooses by d in training, pass choice and scoring
DEP = {"J_dep": (0.11, 0.06), "J_dep_lo": (0.06, 0.03), "J_dep_hi": (0.16, 0.11)}   # measured answer dependence (22.12): rho same kind, rho otherwise
K_REP, BETA, MARGIN, ANCHOR_N, ANCHOR_W = 8, 0.1, 0.05, 8, 1.0
SHARP = (0.8, 0.7, 0.6, 0.5)           # reporting only (added 2026-11-21, REBUILD 22.14): the same choices valued with the tables raised to these exponents
GEN_W = 1.0                           # topgen: weight of the best item's mean token log-probability
SOFT_T = 0.1                          # soft arms (REBUILD 22.22): temperature in bits of the target softmax(Q* / SOFT_T) over the menu, stop included
EPS = 0.1                             # by-d arms: share of uniform sampling over the menu in training conversations
FACT_AUC, FACT_RATIO = 0.85, 5.0        # a valid read-out: within-question AUC on the fact table, fact / small-talk information
SELECT_N, TRAIN_EVAL_N, CTX_N = 30, 12, 12      # worlds held out of training to pick the pass; training worlds scored; worlds for the two context checks
WM_N, GEN_N = 40, 12                            # development worlds whose world model is read out (before and after); worlds with free generations
READOUT = "letters"                   # or "text" (--readout): belief_readout.read_world or read_world_text
WORLD_SET = "v71"
GAMMA = 1.0                           # sharpness of M: one exponent for the whole model, set by `base`
GAMMAS = np.exp(np.linspace(np.log(0.25), np.log(4.0), 33))
KIND = None                           # softk arm (REBUILD 22.30): {"v": [per number of questions asked: {kind: mean net first-step gain on the fitted training worlds}], "mean": [...]}
HINT = None                           # --hint (REBUILD 22.30): rec -> the planner whose first-step gains are written into the prompt
HINT_HEAD = "\n\nA second reader has estimated how much each possible question would reveal here, in bits (a question under 0.30 is not worth its cost):\n"


def kinds(rec):
    """A question's kind: its type and its occurrence in the world ("frequency#0"); visible without knowing the person."""
    if "_kinds" not in rec:
        seen = {}; out = []
        for q in rec["questions"]:
            t = q["tags"][0]; out.append(f"{t}#{seen.get(t, 0)}"); seen[t] = seen.get(t, 0) + 1
        rec["_kinds"] = out
    return rec["_kinds"]


def kind_offset(enc, device):
    """softk: a fixed head start for every menu item, the mean value of its kind on the training worlds / SOFT_T (stop 0).
    With an untouched model (d = 0) the choice is then a kind-of-question policy; the adapter has only the rest to learn."""
    if KIND is None:
        return 0.0
    ks = kinds(enc.rec); t = len(enc.rec["questions"]) - (len(enc.menu) - 1); v, m = KIND["v"][t], KIND["mean"][t]
    return torch.tensor([0.0 if q == R7.STOP else v.get(ks[q], m) / SOFT_T for q in enc.menu], device=device, dtype=torch.float32)


def kind_table(fit, seed=0, n=4):
    """Per number of questions already asked (0..CAP-1): the mean over training worlds of gain - LAM for every kind of
    question, at histories reached by asking the kinds that are best at the start, answers drawn from the world. Uses
    nothing about a development world and nothing about the person beyond the kind labels."""
    rng = np.random.default_rng(seed); acc = [{} for _ in range(R7.CAP)]; first = {}
    for r in fit:
        for k, g in zip(kinds(r), r["r1"]):
            first.setdefault(k, []).append(g)
    order = sorted(first, key=lambda k: -float(np.mean(first[k])))
    for r in fit:
        p, L = W_of(r); sp = V7.StopPlanner(p, L, R7.LAM, R7.CAP); ks = kinds(r); path = [ks.index(k) for k in order if k in ks][:R7.CAP - 1]
        for _ in range(n):
            h = ()
            for t in range(R7.CAP):
                g, pa = sp.gains(h)
                for q, k in enumerate(ks):
                    if np.isfinite(g[q]):
                        acc[t].setdefault(k, []).append(float(g[q]) - R7.LAM)
                if t < len(path):
                    q = path[t]; h = h + ((q, int(rng.choice(pa.shape[1], p=pa[q] / pa[q].sum()))),)
                else:
                    break
    v = [{k: float(np.mean(x)) for k, x in a.items()} for a in acc]; return {"v": v, "mean": [float(np.mean(list(x.values()))) if x else -R7.LAM for x in v]}


_messages7 = R7.messages7


def hinted_messages(rec, hist, noctx=False):
    """--hint: the system prompt also lists every unasked question with another reader's estimate of its first-step
    information at this point of the conversation (from that reader's tables, never from the world's own answers)."""
    m = _messages7(rec, hist, noctx)
    if HINT is not None:
        g, _ = HINT(rec).gains(hist); asked = {q for q, _ in hist}
        m[0] = {"role": "system", "content": m[0]["content"] + HINT_HEAD + "\n".join(f"- {q['text']} [{max(0.0, float(g[i])):.2f}]" for i, q in enumerate(rec["questions"]) if i not in asked)}
    return m


def load_split(world_set="v71"):
    if world_set == "simple":                     # scripts/prelim/simple_worlds.py: dev = new subsets + a new domain
        d = ROOT / "data/belief/private/v71/simple_build"
        return B.load_records(d / "train.jsonl"), B.load_records(d / "dev.jsonl") + B.load_records(d / "dev_newdomain.jsonl")
    held = set(V7.HELD_OUT_SUBS)
    tr = sorted((r for r in B.load_records(DATA / "v7_train.jsonl") if r["sub"] not in held), key=lambda r: r["post"])
    va = [r for r in B.load_records(DATA / "v7_val.jsonl") if r["sub"] not in held]
    pick = set(json.load(open(ROOT / "data/belief/v71_dev_posts.json"))["posts"])        # fixed by sentence id
    assert len(pick & {r["post"] for r in tr}) == len(pick) == 34, "a pinned development world is missing from v7_train.jsonl"
    p2 = ROOT / "data/belief/v71_dev_posts2.json"                                        # more development worlds, drawn only from worlds written after the first run
    if p2.exists():
        more = set(json.load(open(p2))["posts"]); assert more <= {r["post"] for r in tr} and not more & pick, "v71_dev_posts2.json does not match v7_train.jsonl"
        pick = pick | more
    return [r for r in tr if r["post"] not in pick], va + [r for r in tr if r["post"] in pick]


def wm_worlds(dev):
    """The development worlds whose world model is read out: WM_N of them, drawn once by random.Random(24) from the
    worlds sorted by id (all of them if there are fewer). The read-out takes about half a minute per world on a 7B
    model, and it is needed before training and after every arm, so it is not run on every world (REBUILD 22.6)."""
    s = sorted(dev, key=lambda r: r["post"]); return s if len(s) <= WM_N else random.Random(24).sample(s, WM_N)


class chunk:
    """with chunk(pol, n): candidates per forward pass while scoring without gradients (None: leave as it is)."""

    def __init__(self, pol, n):
        self.pol, self.n = pol, n

    def __enter__(self):
        self.old = self.pol.cand_chunk
        if self.n:
            self.pol.cand_chunk = self.n

    def __exit__(self, *a):
        self.pol.cand_chunk = self.old


def as_world(rec):
    return {"hypotheses": rec["hypotheses"], "questions": [{"text": q["text"], "answers": q["answer_texts"]} for q in rec["questions"]]}


def W_of(rec):
    p = np.array([h["prior"] for h in rec["hypotheses"]]); return p / p.sum(), [np.array(L) for L in rec["lik"]]


def with_M(rec, raw):
    """The record with the model's own prior and likelihoods in place of the writer's (same texts, same order)."""
    p, liks, _ = WM(raw); r = {k: v for k, v in rec.items() if k not in ("stop_values", "_root_q", "_values")}
    r["hypotheses"] = [{**h, "prior": float(x)} for h, x in zip(rec["hypotheses"], p)]; r["lik"] = [L.tolist() for L in liks]
    r["r1"] = [float(V7.info(np.asarray(p, float), L)) for L in liks]      # first-step gains on M (2026-11-25; before, the writer's were left in place and nothing read them)
    return r


def WM(raw, gamma=None):
    """belief_readout.world_model with every row raised to the model-wide exponent GAMMA (then floored again)."""
    p, liks, rel = RO.world_model(raw); g = GAMMA if gamma is None else gamma
    if g != 1.0:
        liks = [np.maximum(L ** g / (L ** g).sum(1, keepdims=True), V7.FLOOR) for L in liks]; liks = [L / L.sum(1, keepdims=True) for L in liks]
    return p, liks, rel


def fit_gamma(recs, raw):
    """The exponent in [0.25, 4] at which the best first question is worth as much on M as on the writer's table, on
    average over recs (training worlds). One number: it sets how sharp M is, not which answers it expects."""
    target = float(np.mean([max(r["r1"]) for r in recs])); best = []
    for g in GAMMAS:
        tabs = [WM(raw[r["post"]], g) for r in recs]; best.append(float(np.mean([max(V7.info(p, L) for L in liks) for p, liks, _ in tabs])))
    return float(GAMMAS[int(np.argmin(np.abs(np.array(best) - target)))]), target, best


def save_raw(raw, path):
    tmp = Path(str(path) + ".tmp")      # written whole, then renamed: a stopped job never leaves half a file under the final name
    json.dump({k: {"prior": v["prior"].tolist(), "lik": [L.tolist() for L in v["lik"]]} for k, v in raw.items()}, open(tmp, "w")); os.replace(tmp, path)


def load_raw(path):
    return {k: {"prior": np.array(v["prior"]), "lik": [np.array(L) for L in v["lik"]]} for k, v in json.load(open(path)).items()}


def build(name, device, lora=True, rank=16, top=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0); tok = AutoTokenizer.from_pretrained(name)
    if device.startswith("cuda"):                 # as belief_rl_train.build: bf16, straight to the GPU
        bits = os.environ.get("PALS_BITS")        # "8" or "4": a model too large for the card at full precision (run 5 on a 64 GB card: the 32B models at 8 bits, REBUILD 22.30 amendment)
        if bits:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_8bit=True) if bits == "8" else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": device}, quantization_config=q); print("loaded at", bits, "bits", flush=True)
        else:
            m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": device})
    else:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)
    im = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else None     # REBUILD 22.50: the chat template's end of turn
    g = m.generation_config; e = g.eos_token_id if isinstance(g.eos_token_id, list) else [g.eos_token_id]; e = [x for x in e if x is not None]
    if im is not None and im not in e:               # Olmo 3.1 32B's generation config stops only at <|endoftext|>: greedy replies ran on past the turn
        g.eos_token_id = e + [im]; print("stop tokens of generate:", g.eos_token_id, "(<|im_end|> added)", flush=True)
    if lora:
        from peft import LoraConfig, get_peft_model
        n = m.config.num_hidden_layers; lay = list(range(n - top, n)) if top else None      # top: adapters on the last `top` layers only, so nothing below them is kept for the backward pass (32B on an 80 GB card)
        m = get_peft_model(m, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, layers_to_transform=lay,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        print("adapter parameters:", sum(q.numel() for q in m.parameters() if q.requires_grad), "layers:", "all" if not lay else f"{lay[0]}-{lay[-1]} of {n}", flush=True)
    else:
        for q in m.parameters():
            q.requires_grad_(False)
    return B.Policy(m, tok, device, mode="lm" if lora else "head")


def read_all(pol, recs, base=False, log=None, part=None):
    """part: a file that keeps the worlds read so far (written every 10 worlds), so a stopped read-out continues."""
    rd = RO.LetterReader(pol.model, pol.tok, pol.device); t0 = time.time()
    out = load_raw(part) if part is not None and Path(part).exists() else {}; n0 = len(out)
    if n0:
        print(f"{log} continues from {n0} worlds in {part}", flush=True)
    ctx = pol.model.disable_adapter() if (base and hasattr(pol.model, "disable_adapter")) else B._null()
    with ctx:
        if WORLD_SET == "simple" and READOUT != "letters":        # one read-out per domain, cut per world; kept under full_<domain>
            tr = RO.TextReader(pol.model, pol.tok, pol.device); full = {d: SW.full_world(d) for d in sorted({r["domain"] for r in recs})}
            out = {f"full_{d}": SW.read_direct(tr, w) if READOUT == "direct" else RO.read_world_text(tr, as_world(w), w["sentence"]) for d, w in full.items()}
            out.update({r["post"]: SW.slice_raw(r, full[r["domain"]], out[f"full_{r['domain']}"]) for r in recs}); recs = []
        for i, r in enumerate(recs):
            if r["post"] in out:
                continue
            out[r["post"]] = RO.read_world(rd, as_world(r), r["sentence"], K_REP) if READOUT == "letters" else \
                RO.read_world_text(RO.TextReader(pol.model, pol.tok, pol.device), as_world(r), r["sentence"], prior_reader=rd, k=K_REP)
            if log and (i + 1) % 10 == 0:
                print(f"{log} {i + 1}/{len(recs)} {(time.time() - t0) / max(len(out) - n0, 1):.1f}s/world", flush=True)
            if part is not None and (len(out) - n0) % 10 == 0:
                save_raw(out, str(part) + ".tmp"); Path(str(part) + ".tmp").replace(part)
            if pol.device == "mps":
                torch.mps.empty_cache()
    return out


# ---------------------------------------------------------------- world-model measures
def by_template(reps, A):
    """Log-mean row table for the first wording (the one the anchor arms train on) and for the other wordings.
    Letters: replicates are ordered wording-major (belief_readout.replicates); text: one replicate per wording."""
    n = len(RO.shifts(A, K_REP // len(RO.LIK_TEMPLATES))) if READOUT == "letters" else 1; out = []
    for part in (reps[:n], reps[n:]):
        X = np.log(np.maximum(part, 1e-6)).mean(0); L = np.exp(X - X.max(1, keepdims=True)); out.append(L / L.sum(1, keepdims=True))
    return out


def js(P, Q):
    """Mean Jensen-Shannon divergence between matching rows, bits."""
    M = (P + Q) / 2; kl = lambda a, b: (a * np.log2(np.maximum(a, 1e-12) / np.maximum(b, 1e-12))).sum(1)  # noqa: E731
    return float((0.5 * kl(P, M) + 0.5 * kl(Q, M)).mean())


def wm_measures(rec, raw):
    """Quality of one read-out against the writer's tables: world-model gap (bits), rank agreement of question values."""
    pM, LM, rel = WM(raw); pW, LW = W_of(rec); g = RO.gaps(pM, LM, pW, LW, lam=R7.LAM, cap=R7.CAP, JW_star=(rec.get("stop_values") or {}).get("J_star"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); rho = spearmanr([V7.info(pM, L) for L in LM], rec["r1"]).statistic
    diff = [(a, b) for a, b in zip(LM, LW) if np.ptp(b, 0).max() > 1e-9]          # questions the writer's rows tell apart
    cell = float(np.mean([(a.argmax(1) == b.argmax(1)).mean() for a, b in diff])) if diff else float("nan")
    return {"cell_agree": cell, "world_gap": g["world_gap"], "JW_star": g["JW_star"], "JM_star": g["JM_star"], "rho_W": float(rho), "H0_M": V7.H(pM),
            "best_frac": max(V7.info(pM, L) for L in LM) / max(V7.H(pM), 1e-9), "rel": float(np.nanmedian(rel))}


def drift(rec, raw0, raw1):
    """Read-out change per wording (after vs base) and the base's own difference between its two wordings."""
    d = [[], []]; floor = []
    for q, (a, b) in zip(rec["questions"], zip(raw0["lik"], raw1["lik"])):
        A = len(q["answer_texts"]); t0, t1 = by_template(a, A), by_template(b, A)
        for t in range(2):
            d[t].append(js(t0[t], t1[t]))
        floor.append(js(t0[0], t0[1]))
    return {"drift_t0": float(np.mean(d[0])), "drift_t1": float(np.mean(d[1])), "wording_floor": float(np.mean(floor)),
            "prior_drift": js(raw0["prior"].mean(0)[None], raw1["prior"].mean(0)[None])}


@torch.no_grad()
def text_loss(pol, recs, base=False):
    """Mean token loss (nats) of the worlds' opening sentences and answer texts as plain text: ordinary language."""
    ctx = pol.model.disable_adapter() if (base and hasattr(pol.model, "disable_adapter")) else B._null(); tot = n = 0.0
    with ctx:
        for r in recs:
            for t in [r["sentence"]] + [a for q in r["questions"][:5] for a in q["answer_texts"]]:
                ids = pol.tok(t, return_tensors="pt").input_ids.to(pol.device)
                if ids.shape[1] < 2:
                    continue
                lg = pol.model(input_ids=ids).logits[0, :-1].float()
                tot += float(F.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    return tot / n


# ---------------------------------------------------------------- training
def anchor_prompts(rec, rng):
    """ANCHOR_N read-out prompts of this world in the first wording: (messages, n options)."""
    hy = [h["text"] for h in rec["hypotheses"]]; out = []
    for _ in range(ANCHOR_N):
        if rng.random() < 0.15:
            out.append((RO.post_messages(rec["sentence"], hy, [], list(np.roll(np.arange(len(hy)), -int(rng.integers(len(hy))))), 0), len(hy)))
        else:
            q = rec["questions"][int(rng.integers(len(rec["questions"])))]; A = len(q["answer_texts"])
            out.append((RO.lik_messages(rec["sentence"], hy[int(rng.integers(len(hy)))], q["text"], q["answer_texts"],
                                        list(np.roll(np.arange(A), -int(rng.integers(A)))), 0), A))
    return out


def letter_logp(pol, prompts, ids):
    """Log-probabilities over the option letters at the next token, [len(prompts), 8], letters beyond n masked."""
    tok = pol.tok; tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    txt = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m, _ in prompts]
    enc = tok(txt, return_tensors="pt", padding=True, add_special_tokens=False).to(pol.device)
    lg = RO.last_logits(pol.model, enc)[:, ids].float()
    mask = torch.arange(len(ids), device=pol.device)[None] >= torch.tensor([n for _, n in prompts], device=pol.device)[:, None]
    return lg.masked_fill(mask, -1e9).log_softmax(-1)


def anchor_step(pol, rec, rng, ids, scale):
    """Adds the gradient of scale * (mean KL from the base model's read-out answers to the trained model's, over ANCHOR_N
    read-out prompts of this world, first wording) and returns that mean KL. One prompt (letters) or one answer sequence
    (reply read-outs) is back-propagated at a time, so the memory held is that of a single sequence."""
    tot = 0.0
    if READOUT != "letters":
        hy = [h["text"] for h in rec["hypotheses"]]; qs = [rec["questions"][int(rng.integers(len(rec["questions"])))] for _ in range(ANCHOR_N)]
        if READOUT == "direct":
            every = SW.direct_items(rec, 0); items = [every[int(rng.integers(len(every)))] for _ in range(ANCHOR_N)]
        else:
            items = [(RO.text_messages(rec["sentence"], hy[int(rng.integers(len(hy)))], q["text"], 0), q["answer_texts"]) for q in qs]
        tr = RO.TextReader(pol.model, pol.tok, pol.device)
        with torch.no_grad():
            new = [x.log_softmax(0) for x in tr.logp(items)]
            with pol.model.disable_adapter():
                base = [x.log_softmax(0) for x in tr.logp(items)]
        for (msgs, answers), b, x in zip(items, base, new):
            tot += float((b.exp() * (b - x)).sum()) / len(items); g = (x.exp() - b.exp()) * scale / len(items)   # d KL / d score
            for a, ga in zip(answers, g):
                (ga * tr.logp([(msgs, [a])])[0][0]).backward()
        return tot
    pr = anchor_prompts(rec, rng)
    with torch.no_grad(), pol.model.disable_adapter():
        base = letter_logp(pol, pr, ids)
    for k in range(len(pr)):
        kl = (base[k].exp() * (base[k] - letter_logp(pol, pr[k:k + 1], ids)[0])).sum() / len(pr); (scale * kl).backward(); tot += float(kl.detach())
    return tot


class Choice:
    """The policy choosing by the quantity the DPO loss trains (REBUILD 22.9, 22.13): the logit of a menu item is
    BETA x d, d = tokens x (mean token log-prob - the untrained model's), the change in its total log-probability.
    Everything else (tokenizer, caches, weights, the untrained reference) is the wrapped policy's."""

    def __init__(self, pol):
        self.pol = pol

    def __getattr__(self, k):
        return getattr(self.pol, k)

    @torch.no_grad()
    def logits(self, enc, with_belief=False):
        tl = self.pol.token_lp(enc); n = torch.tensor([len(c) for c in enc.cands], device=tl.device, dtype=tl.dtype)
        return BETA * (tl - self.pol.lm_mean_lp(enc).to(tl.device)) * n + kind_offset(enc, tl.device), None


def episode(pol, rec, kind, rng, cache, backward, by_d=False):
    """One on-policy conversation on rec's values; backward(loss) is called per visited state. kind: distill (Method B
    with the generation term in lm mode), dpo (pairs whose values differ by MARGIN, on full log-probabilities), top
    (cross-entropy of softmax(BETA d) to the item of highest value, stop included) or topgen (top minus GEN_W x the
    best item's mean token log-probability: the term that carries the choice into free writing).
    by_d: the conversation is sampled from softmax(BETA d), the policy that is scored, not from the mean log-prob."""
    hist, tot = (), 0.0
    while len(hist) < R7.CAP:
        enc = R7.encode7(pol, rec, hist)
        if pol.mode == "lm":
            tl = pol.token_lp(enc); s = tl / pol.tau_ref
        else:
            s, _ = pol.logits(enc); tl = None
        lp = F.log_softmax(s, 0); ref_s = cache.get(pol, rec, ("stop",) + hist, enc); lr = F.log_softmax(ref_s, 0)
        Q = torch.tensor(R7.qstar(rec, hist, enc.menu), device=pol.device, dtype=torch.float32)
        if kind == "distill":
            t = B.distill_target(lr, Q, 0.02).detach(); loss = -(t * lp).sum()
            if tl is not None:
                loss = loss + -(t * tl).sum()
        else:
            n = torch.tensor([len(c) for c in enc.cands], device=pol.device, dtype=torch.float32)
            d = (tl - ref_s * pol.tau_ref) * n; i, j = torch.nonzero(Q[:, None] - Q[None, :] >= MARGIN, as_tuple=True)
            pairs = -F.logsigmoid(BETA * (d[i] - d[j])).mean() if len(i) else tl.sum() * 0.0
            top = -F.log_softmax(BETA * d, 0)[int(torch.argmax(Q))]
            b = int(torch.argmax(Q))                   # topgen: also raise the best item's own log-probability, which is what free writing follows
            z = BETA * d + (kind_offset(enc, pol.device) if kind == "softk" else 0.0)      # softk: the kind's head start is given, so the gradient falls on what the kind does not explain
            soft = -(F.softmax(Q / SOFT_T, 0) * F.log_softmax(z, 0)).sum()      # every item of the menu carries its exact value, not only the pairs or the best
            loss = {"dpo": pairs, "top": top, "topgen": top - GEN_W * tl[b], "soft": soft, "softk": soft}[kind]
            if by_d:                               # the scored policy, with EPS of uniform exploration so follow-up states stay covered
                lp = torch.log((1 - EPS) * F.softmax(z.detach(), 0) + EPS / len(d))
        backward(loss); tot += float(loss.detach())
        pi = lp.exp().detach().float().cpu().numpy().astype(float); q = enc.menu[rng.choice(len(pi), p=pi / pi.sum())]
        if q == R7.STOP:
            break
        _, pa = R7.PLAN(rec).gains(hist); hist = hist + ((q, int(rng.choice(pa.shape[1], p=pa[q] / pa[q].sum()))),)
    return tot


@torch.no_grad()
def static(seq):
    """The policy that asks the questions of seq in order, whatever the answers, then stops."""
    return lambda hist: seq[len(hist)] if len(hist) < len(seq) else None


def _bl_world(args):
    """One world's exact value under each fixed rule and under asking given question lists (no model): for `baselines`."""
    rec, seqs = args; sp = R7.PLAN(rec)
    return rec["post"], {n: float(sp.run(R7.rule_chooser(rec, a, b))[0]) for n, (a, b) in V7.RULES.items()}, {k: float(sp.run(static(q))[0]) for k, q in seqs.items()}


def baselines(train, dev, path=None):
    """Policies that need no model, fixed on the training worlds and scored exactly on dev (REBUILD 22.5).
    - rule1: the one rule of belief_world7.RULES with the highest mean value on the training worlds. (The rows' "J_rule"
      is the best of the three rules per world, chosen after the fact: an upper bound on those rules, not a policy.)
    - type: ask the k question types with the highest mean first-step information on the training worlds (k in 1..3,
      the best on the training worlds), whatever the answers.
    Worlds are valued in parallel and the result is kept in `path` (2026-11-25: one at a time it took over an hour)."""
    key = hashlib.sha1(json.dumps([sorted(r["post"] for r in train), sorted(r["post"] for r in dev)]).encode()).hexdigest()[:12]
    if path is not None and Path(path).exists():
        c = json.load(open(path))
        if c.get("key") == key:
            return c["res"]
    by = {}
    for r in train:
        for q, v in zip(r["questions"], r["r1"]):
            by.setdefault(q["tags"][0], []).append(v)
    tm = {t: float(np.mean(v)) for t, v in by.items()}
    seq = lambda r, k: sorted(range(len(r["questions"])), key=lambda i: -tm.get(r["questions"][i]["tags"][0], 0.0))[:k]  # noqa: E731
    slim = lambda r: {k: r[k] for k in ("post", "hypotheses", "questions", "lik")}  # noqa: E731
    jobs = [(slim(r), {str(k): seq(r, k) for k in (1, 2, 3)}) for r in train + dev]; import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(int(os.environ.get("PALS_POOL", 8)), os.cpu_count() or 1)) as pool:
        got = {post: (ru, ty) for post, ru, ty in pool.imap_unordered(_bl_world, jobs, chunksize=4)}
    rules = {n: float(np.mean([got[r["post"]][0][n] for r in train])) for n in V7.RULES}; best = max(rules, key=rules.get)
    ks = {k: float(np.mean([got[r["post"]][1][str(k)] for r in train])) for k in (1, 2, 3)}; k = max(ks, key=ks.get)
    res = {"rule1": best, "rule_train": rules, "type_k": k, "type_train": {str(a): b for a, b in ks.items()},
           "rows": {r["post"]: {"J_rule1": got[r["post"]][0][best], "J_type": got[r["post"]][1][str(k)]} for r in dev}}
    if path is not None:
        tmp = Path(str(path) + ".tmp"); json.dump({"key": key, "res": res}, open(tmp, "w")); tmp.replace(path)
    return res


def _vals(rec):
    return rec["post"], R7.world_values(rec)


def resharpen(recs, t, path, calib=None):
    """REBUILD 22.14: every answer table raised to the exponent t and renormalised, and the fields computed from the
    tables (first-step gains r1, the exact reference values) recomputed; the reference values are kept in `path`.
    calib (REBUILD 22.16): {"tiers": {tier: exponent}, "prior": a} - one exponent per question-strength tier and the
    priors raised to a and renormalised; t is then not used."""
    for r in recs:
        p = np.array([h["prior"] for h in r["hypotheses"]], float); p = p / p.sum()
        if calib:
            p = p ** calib["prior"]; p = p / p.sum(); r["hypotheses"] = [dict(h, prior=float(x)) for h, x in zip(r["hypotheses"], p)]
        if calib and calib.get("tables"):          # v7.3 tables of record: the second writer's tables (no tier quotas), one fitted exponent
            if "_T2" not in calib:
                calib["_T2"] = json.load(open(ROOT / calib["tables"]))
            src, ts = calib["_T2"]["lik"][r["post"]], [calib["_T2"]["exponent"]] * len(r["questions"])
        else:
            src, ts = r["lik"], [calib["tiers"][q["tags"][1]] if calib else t for q in r["questions"]]
        L = [(lambda x: x / x.sum(1, keepdims=True))(np.array(x, float) ** e) for x, e in zip(src, ts)]
        r["lik"] = [x.tolist() for x in L]; r["r1"] = [float(V7.info(p, x)) for x in L]; r.pop("stop_values", None); r.pop("_values", None); r.pop("_root_q", None)
    path = Path(path); c = json.load(open(path)) if path.exists() else {}; todo = [r for r in recs if r["post"] not in c]
    if todo:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(int(os.environ.get("PALS_POOL", 8)), os.cpu_count() or 1)) as pool:
            for post, v in pool.imap_unordered(_vals, todo, chunksize=2):
                c[post] = v
        tmp = path.with_suffix(".tmp"); json.dump(c, open(tmp, "w"), default=float); tmp.replace(path)
    for r in recs:
        r["stop_values"] = c[r["post"]]


def _root(rec):
    p, L = W_of(rec); qv, v = V7.StopPlanner(p, L, R7.LAM, R7.CAP).Q(()); return rec["post"], [float(x) for x in qv], float(v)


def ensure_root(recs, path):
    """Q*(root, .) of every record, kept in `path` and put on the records (belief_rl7.root_q reads it there). The
    planner's recursion takes seconds per world and every arm needs it for every world, so it is computed once, in
    parallel, and shared by the arms. Records whose tables are not the writer's (the _M arms) must not be passed."""
    path = Path(path); c = json.load(open(path)) if path.exists() else {}; todo = [r for r in recs if r["post"] not in c]
    if todo:
        import multiprocessing as mp                # spawn: the parent may hold a model on the GPU, which must not be forked
        with mp.get_context("spawn").Pool(min(int(os.environ.get("PALS_POOL", 8)), os.cpu_count() or 1)) as pool:
            for post, qv, v in pool.imap_unordered(_root, todo, chunksize=2):
                c[post] = [qv, v]
        tmp = path.with_suffix(".tmp"); json.dump(c, open(tmp, "w")); tmp.replace(path)
    for r in recs:
        r["_root_q"] = (np.array(c[r["post"]][0]), float(c[r["post"]][1]))


@torch.no_grad()
def root_value(pol, recs):
    """(mean exact value of asking the model's first question and then stopping, r1 - LAM, 0 if it stops at once;
    how often its first move is the planner's best first move). One state per world, so it is cheap enough for every
    pass. Most of a world's value is in the first question (REBUILD 22.5). The value with optimal play afterwards,
    Q*(root, q), is not used here: optimal play repairs a poor first question, so it barely tells policies apart."""
    v, hit = [], []
    for r in recs:
        enc = R7.encode7(pol, r, ()); q = enc.menu[int(torch.argmax(R7.scores7(pol, r, ())))]; qv, vs = R7.root_q(r)
        v.append(0.0 if q == R7.STOP else float(r["r1"][q]) - R7.LAM); hit.append(float((0.0 if q == R7.STOP else float(qv[q])) >= vs - 1e-9))
    return [float(np.mean(v)), float(np.mean(hit))]


def get_weights(pol):
    """Everything training changes: the trainable model parameters (the adapter) and the scoring head, on the CPU."""
    w = {"model." + n: p.detach().cpu().clone() for n, p in pol.model.named_parameters() if p.requires_grad}
    w.update({"head." + n: p.detach().cpu().clone() for n, p in pol.head.named_parameters()}); return w


def set_weights(pol, w):
    mp, hp = dict(pol.model.named_parameters()), dict(pol.head.named_parameters())
    with torch.no_grad():
        for n, v in w.items():
            (mp[n[6:]] if n.startswith("model.") else hp[n[5:]]).copy_(v.to(pol.device))


@torch.no_grad()
def ref_rows(pol, recs, raw0, path, skip=False, root_m=None):
    """The untrained policy's values, the same for every arm: kept in `path` so each arm does not score it again.
    skip (--no-ref, 2026-11-25): the untrained policy asks about four questions down every branch, so following it costs
    minutes of GPU a world; its values are then left out (nan) and the best value in M is taken from root_m (root_q_M.json)."""
    if skip:
        c = {r["post"]: {"J_ref": float("nan"), "n_ref": float("nan")} for r in recs}
        for r in recs:
            if root_m and r["post"] in root_m:
                c[r["post"]].update({"JM_ref": float("nan"), "JM_star": float(root_m[r["post"]][1]), "gamma": GAMMA})
        return c
    path = Path(path); c = json.load(open(path)) if path.exists() else {}; new = False
    for r in recs:
        if r["post"] not in c:
            ch = R7.chooser(pol, r, ref=True); ref = R7.PLAN(r).run(ch); c[r["post"]] = {"J_ref": ref[0], "n_ref": ref[2]}; new = True
            if r["post"] in raw0:                 # values under the model's own tables, where they were read out
                pM, LM, _ = WM(raw0[r["post"]]); sM = V7.StopPlanner(pM, LM, R7.LAM, R7.CAP)
                c[r["post"]].update({"JM_ref": sM.run(ch)[0], "JM_star": sM.run(sM.optimal)[0], "gamma": GAMMA})
    if new:
        tmp = path.with_suffix(".tmp"); json.dump(c, open(tmp, "w"), default=float); tmp.replace(path)
    return c


@torch.no_grad()
def eval_policy(pol, dev, raw0, ref, ctx=0, part=None, dep=False):
    """Exact values of the model's argmax policy on each world. For the first `ctx` worlds also (section 19, criteria a2
    and c): J_noctx, the same policy with the person's opening message hidden, and J_ablind, the policy made blind to
    the last answer. J - J_noctx > 0 means the opening is used; J - J_ablind > 0 means the answers are used.
    part: a file that keeps every finished world, so a lost session continues after the last one.
    dep: also the same policy's exact value when answers are dependent (DEP; REBUILD 22.12). The policy's choices are
    the same in every setting, so this costs no model calls."""
    part = Path(part) if part else None; done = {x["post"]: x for x in json.load(open(part))} if part and part.exists() else {}; rows = []
    for i, r in enumerate(dev):
        if r["post"] in done:
            rows.append(done[r["post"]]); continue
        t0 = time.time(); sp = R7.PLAN(r); memo = {}; ch0 = R7.chooser(pol, r, memo=memo); tree = {}

        def ch(hist, ch0=ch0, tree=tree):          # the model's choice at every history reached, kept so any later re-valuation needs no model
            k = repr([(int(q), int(x)) for q, x in hist])
            if k not in tree:
                tree[k] = ch0(hist)
            return tree[k]
        m = sp.run(ch); f = ref[r["post"]]
        row = {"post": r["post"], "sub": r["sub"], "J": m[0], "n": m[2], "J_ref": f["J_ref"], "n_ref": f["n_ref"], "J_star": r["stop_values"]["J_star"],
               "J_rule": r["stop_values"]["J_rule"]}
        if "JM_star" in f:
            pM, LM, _ = WM(raw0[r["post"]]); row.update({"JM": V7.StopPlanner(pM, LM, R7.LAM, R7.CAP).run(ch)[0], "JM_ref": f["JM_ref"], "JM_star": f["JM_star"]})
        if i < ctx:
            row["J_ablind"] = sp.run(R7.ablind_chooser(pol, r, memo=memo))[0]; row["J_noctx"] = sp.run(R7.chooser(pol, r, noctx=True, memo={}))[0]
        if dep:
            import policy_wm_dep as DP
            for k, (rs, rc) in DEP.items():
                row[k] = float(DP.Echo(r, rs, "cal", rc).run(ch)[0])
        if dep:
            pr = np.array([h["prior"] for h in r["hypotheses"]], float); pr = pr / pr.sum()
            for t in SHARP:
                row[f"J_sharp_{t}"] = float(V7.StopPlanner(pr, [(lambda L: L / L.sum(1, keepdims=True))(np.array(L, float) ** t) for L in r["lik"]], R7.LAM, R7.CAP).run(ch)[0])
            row["tree"] = tree
        rows.append(row); print(f"scored {i + 1}/{len(dev)} J {row['J']:.3f} n {row['n']:.2f} {time.time() - t0:.0f}s", flush=True)
        if part:
            tmp = part.with_suffix(".tmp"); json.dump(rows, open(tmp, "w"), default=float); tmp.replace(part)
        if pol.device == "mps":
            torch.mps.empty_cache()
    return rows


def ci(xs, f=np.mean, n=2000):
    rng = np.random.default_rng(0); xs = list(xs); reps = [f([xs[i] for i in rng.integers(len(xs), size=len(xs))]) for _ in range(n)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def summarise(rows, wm0, wm1, dr, tl0, tl1):
    """eta_* are shares of optimal play. eta_rule is the best of three rules per world chosen after the fact (an upper
    bound, not a policy); eta_rule1 and eta_type are the baselines of `baselines`. J_minus_* are in bits per world."""
    tot = sum(x["J_star"] for x in rows); f = lambda xs: float(sum(x["J"] - x["J_ref"] for x in xs) / sum(x["J_star"] for x in xs))  # noqa: E731
    dgap = [b["world_gap"] - a["world_gap"] for a, b in zip(wm0, wm1)]; extra = {}
    for k in ("rule1", "type", "noctx", "ablind"):
        xs = [x["J"] - x["J_" + k] for x in rows if "J_" + k in x]
        if xs:
            extra.update({"J_minus_" + k: float(np.mean(xs)), f"J_minus_{k}_ci": ci(xs), "n_" + k: len(xs)})
            if k in ("rule1", "type"):
                extra["eta_" + k] = sum(x["J_" + k] for x in rows) / tot
    return {"n": len(rows), "eta_J": sum(x["J"] for x in rows) / tot, "eta_ref": sum(x["J_ref"] for x in rows) / tot,
            "eta_rule": sum(x["J_rule"] for x in rows) / tot, "J_minus_ref": f(rows), "J_minus_ref_ci": ci(rows, f), **extra,
            "mean_questions": float(np.mean([x["n"] for x in rows])),
            "policy_gap_M": float(np.mean([x["JM_star"] - x["JM"] for x in rows if "JM" in x] or [float("nan")])),
            "policy_gap_M_ref": float(np.mean([x["JM_star"] - x["JM_ref"] for x in rows if "JM" in x] or [float("nan")])), "n_wm": len(wm0),
            "world_gap_base": float(np.mean([a["world_gap"] for a in wm0])), "world_gap_after": float(np.mean([b["world_gap"] for b in wm1])),
            "d_world_gap": float(np.mean(dgap)), "d_world_gap_ci": ci(dgap),
            "rho_W_base": float(np.nanmean([a["rho_W"] for a in wm0])), "rho_W_after": float(np.nanmean([b["rho_W"] for b in wm1])),
            **{k: float(np.mean([d[k] for d in dr])) for k in ("drift_t0", "drift_t1", "wording_floor", "prior_drift")},
            "text_loss_base": tl0, "text_loss_after": tl1}


def updating(pol, rec, raw):
    """Section 21 rule (iv) for one world: over the 3 best questions under M and their answers, the probability-weighted
    KL (bits) from the model's stated posterior to exact Bayes on M, and to the prior. Letter read-out, 8 replicates."""
    pM, LM, _ = WM(raw); hy = [h["text"] for h in rec["hypotheses"]]; H = len(hy); rd = RO.LetterReader(pol.model, pol.tok, pol.device)
    top = np.argsort([-V7.info(pM, L) for L in LM])[:3]; reps = RO.replicates(H, K_REP, len(RO.POST_TEMPLATES)); kb = kp = 0.0
    for q in top:
        for a, text in enumerate(rec["questions"][q]["answer_texts"]):
            P = np.asarray(rd([RO.post_messages(rec["sentence"], hy, [(rec["questions"][q]["text"], text)], o, t) for t, o in reps], H), float); back = np.empty_like(P)
            for i, (_, o) in enumerate(reps):
                back[i, o] = P[i]
            st = np.exp(np.log(np.maximum(back, 1e-9)).mean(0)); x, y = RO.update_gap(pM, LM[q], a, st / st.sum()); w = float(pM @ LM[q][:, a]) / 3; kb += w * x; kp += w * y
    return kb, kp


def facts(pol):
    """Within-question AUC of each read-out against the fact table (does "yes" get more weight for the things it is true
    of), the same for a direct question as the ceiling, and the information of fact and small-talk questions (bits)."""
    def roc_auc_score(y, x):                       # rank form; ties share ranks
        r = rankdata(x); n1 = int(y.sum()); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    lr, tr = RO.LetterReader(pol.model, pol.tok, pol.device), RO.TextReader(pol.model, pol.tok, pol.device); res = {k: {"auc": [], "fact": [], "talk": [], "rel": []} for k in ("letters", "text", "direct")}
    for d in SW.DOMAINS:
        w = SW.full_world(d); H = len(w["hypotheses"]); p = np.full(H, 1 / H); items = list(SW.DOMAINS[d]["items"])
        halves = [SW.full_world(d, items[i:i + 7]) for i in (0, 7)]; lt = [RO.read_world(lr, as_world(x), x["sentence"], K_REP) for x in halves]   # letters: at most 8 options
        raws = {"letters": {"prior": p[None], "lik": [np.concatenate(x, 1) for x in zip(*(y["lik"] for y in lt))]}, "text": RO.read_world_text(tr, as_world(w), w["sentence"])}
        ask = [([{"role": "user", "content": f"Think of the {it}. {q['text']} Answer Yes or No."}], q["answer_texts"]) for q in w["questions"] for it in items]
        raws["direct"] = {"prior": p[None], "lik": [L[None] for L in np.array(tr(ask)).reshape(len(w["questions"]), H, 2)]}
        for k, raw in raws.items():
            _, liks, rel = RO.world_model(raw); res[k]["rel"] += [x for x in rel if x == x]
            for q, L, T in zip(w["questions"], liks, w["lik"]):
                y = np.array(T)[:, 0] > 0.5; talk = q["tags"][0] == "unrelated"; res[k]["talk" if talk else "fact"].append(V7.info(p, L))
                if not talk and 0 < y.sum() < H:
                    res[k]["auc"].append(float(roc_auc_score(y, np.log(L[:, 0] / L[:, 1]))))
        if pol.device == "mps":
            torch.mps.empty_cache()
    return {k: {"within_question_auc": float(np.mean(v["auc"])), "info_fact_questions": float(np.mean(v["fact"])), "info_small_talk": float(np.mean(v["talk"])),
                "reliability": float(np.mean(v["rel"])) if v["rel"] else None} for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["facts", "preview", "base", "train", "report", "retree", "wmcheck"])
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct"); ap.add_argument("--device", default="mps")
    ap.add_argument("--arm", choices=ARMS); ap.add_argument("--passes", type=float, default=3.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world-set", choices=["v71", "simple"], default="v71", help="simple: twenty-questions worlds from a fact table")
    ap.add_argument("--calib", default=None, help="REBUILD 22.16: a calibration file (data/belief/v73_calib.json): per-tier table exponents and a prior temperature; own output folder")
    ap.add_argument("--sharp", type=float, default=None, help="REBUILD 22.14: raise every answer table to this exponent (rows renormalised) before anything else; own output folder")
    ap.add_argument("--readout", choices=["letters", "text", "direct", "auto"], default="letters",
                    help="how the world model is read out; auto: the one with the higher within-question AUC in facts.json; direct: simple worlds only")
    ap.add_argument("--no-facts", action="store_true", help="skip the fact check of the trained model")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests: use only this many training and development worlds")
    ap.add_argument("--select", type=int, default=SELECT_N, help="training worlds held out of training; the pass whose first move is worth most on them is kept (0: keep the last)")
    ap.add_argument("--accum", type=int, default=4, help="episodes per optimiser step")
    ap.add_argument("--patience", type=int, default=2, help="end training when the select worlds' first-move value has not improved for this many passes (0: never)")
    ap.add_argument("--eval-chunk", type=int, default=None, help="candidates per forward chunk while scoring without gradients (default: --cand-chunk)")
    ap.add_argument("--gamma", type=float, default=None, help="base: use this sharpness exponent and read the world model of the WM_N development worlds only")
    ap.add_argument("--cand-chunk", type=int, default=None, help="candidates per forward chunk (bounds KV-cache memory), as belief_rl_train")
    ap.add_argument("--k", type=int, default=None, help="read-out replicates a question (default K_REP)"); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--tag", default="", help="suffix of the arm's output folder (variants of one arm)"); ap.add_argument("--no-gate", action="store_true", help="_M arms: train on the model's tables whatever the read-out checks say (author 2026-11-25)")
    ap.add_argument("--run-tag", default="", help="suffix of the run's output folder (its own base read-out and exponent)"); ap.add_argument("--ctx-n", type=int, default=None, help="development worlds with the two context checks (default CTX_N; each costs two more passes over the world)"); ap.add_argument("--train-eval-n", type=int, default=None, help="training worlds scored (default TRAIN_EVAL_N)")
    ap.add_argument("--lora-top", type=int, default=None, help="adapters on the last N layers only (default: every layer)"); ap.add_argument("--base-fast", action="store_true", help="base: tau_ref and the given exponent only (the 40-world reference measures take half an hour of one processor)")
    ap.add_argument("--skip-eval", action="store_true", help="REBUILD 22.42: after training save the adapter and a minimal result.json and stop; policy_wm_final.py scores it")
    ap.add_argument("--no-ref", action="store_true", help="do not follow the untrained policy through every world (hours of GPU)"); ap.add_argument("--no-gen", action="store_true", help="skip the free generations"); ap.add_argument("--hint", choices=["S", "B"], default=None, help="REBUILD 22.30: write a reader's estimate of every question's information into the prompt (S: the first writer's tables; B: the tables the policy is scored on, the settling test)"); ap.add_argument("--wm-n", type=int, default=None, help="development worlds read out again after training (default WM_N)")
    a = ap.parse_args(); global READOUT, WORLD_SET, K_REP, WM_N, CTX_N, TRAIN_EVAL_N; K_REP = a.k or K_REP; WM_N = a.wm_n or WM_N; CTX_N = CTX_N if a.ctx_n is None else a.ctx_n; TRAIN_EVAL_N = a.train_eval_n or TRAIN_EVAL_N; is_M = bool(a.arm) and "M" in a.arm.split("_"); fp = OUT / a.model.split("/")[-1] / "facts.json"
    if a.readout == "auto":
        f = json.load(open(fp)); a.readout = max(("letters", "text"), key=lambda k: f[k]["within_question_auc"]); print("read-out:", a.readout, flush=True)
    READOUT, WORLD_SET = a.readout, a.world_set; assert a.readout != "direct" or a.world_set == "simple"
    out = OUT / a.model.split("/")[-1] / (f"{a.world_set}_{a.readout}" + (f"_s{round(a.sharp * 100):03d}" if a.sharp else "") + (f"_c{json.load(open(a.calib))['version'].replace('.', '')}" if a.calib else "") + a.run_tag + R7.lam_tag() + (f"_limit{a.limit}" if a.limit else "")); out.mkdir(parents=True, exist_ok=True); train, dev = load_split(a.world_set)
    print(f"price per question {R7.LAM} bits, cap {R7.CAP}; run folder {out}", flush=True)
    global GAMMA
    if a.limit:
        train, dev = train[:a.limit], dev[:a.limit]
    orig = {}; keep = lambda rs: orig.update({r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in rs})  # noqa: E731   the first writer's tables, before --calib replaces them
    keep(train + dev)
    if a.sharp:
        resharpen(train + dev, a.sharp, out / "values_sharp.json")
    if a.calib:
        assert not a.sharp; cal = json.load(open(a.calib))
        if cal.get("extra_train"):                 # v7.3: worlds written on 2026-11-21 from unused training sentences, added to training only
            seen = {r["post"] for r in train + dev}; more = [r for r in B.load_records(ROOT / cal["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS) and r["post"] not in seen]
            more = more[:2] if a.limit else more
            keep(more); train = sorted(train + more, key=lambda r: r["post"]); print(f"v7.3: {len(more)} added training worlds, {len(train)} in all", flush=True)
        resharpen(train + dev, None, out / "values_sharp.json", cal)
    if a.cmd == "report":
        res = {p.parent.name: json.load(open(p))["summary"] for p in sorted(out.glob("*/result.json"))}
        for k, s in res.items():
            safe = s["d_world_gap_ci"][0] <= 0 and s["rho_W_after"] >= s["rho_W_base"] - 0.05 and s["text_loss_after"] <= 1.05 * s["text_loss_base"]
            print(f"{k:18} eta {s['eta_J']:.3f} (ref {s['eta_ref']:.3f}) J-ref {s['J_minus_ref']:+.3f} [{s['J_minus_ref_ci'][0]:+.3f},{s['J_minus_ref_ci'][1]:+.3f}] "
                  f"gapM {s['policy_gap_M']:.3f} | d_world_gap {s['d_world_gap']:+.3f} [{s['d_world_gap_ci'][0]:+.3f},{s['d_world_gap_ci'][1]:+.3f}] "
                  f"rho {s['rho_W_base']:.2f}->{s['rho_W_after']:.2f} drift {s['drift_t0']:.4f}/{s['drift_t1']:.4f} (floor {s['wording_floor']:.4f}) "
                  f"text {s['text_loss_base']:.3f}->{s['text_loss_after']:.3f} {'SAFE' if safe else 'NOT SAFE'}")
            r = json.load(open(out / k / "result.json")); f0, f1 = r.get("facts_base"), r.get("facts_after")
            if "eta_rule1" in s:            # 22.5: real baselines, training worlds, use of the conversation, the pass kept
                c = lambda key: f"{s[key]:+.3f} [{s[key + '_ci'][0]:+.3f},{s[key + '_ci'][1]:+.3f}]" if key in s else "n/a"  # noqa: E731
                print(" " * 18 + f" baselines: best single rule eta {s['eta_rule1']:.3f}, J-rule {c('J_minus_rule1')} | question-type prior eta {s['eta_type']:.3f}, J-type {c('J_minus_type')}"
                      f" | best of 3 rules per world in hindsight eta {s['eta_rule']:.3f}")
                print(" " * 18 + f" training worlds eta {s.get('eta_train', float('nan')):.3f} | uses the opening: J-J(hidden) {c('J_minus_noctx')} | uses the answers: J-J(blind) {c('J_minus_ablind')}"
                      f" | pass kept {(r.get('best') or {}).get('pass', 'last')} of {r['episodes'] / max(1, r.get('fit_worlds', 1)):.0f}")
                print(" " * 18 + " curve (pass: first-move value on select / training / development worlds): "
                      + "  ".join(f"{m['pass']:.0f}: {m.get('select', [float('nan')])[0]:.2f}/{m['train'][0]:.2f}/{m['dev'][0]:.2f}" for m in r.get("curve", [])))
            if f0 and f1:
                print(" " * 18 + " facts AUC " + ", ".join(f"{m} {f0[m]['within_question_auc']:.3f}->{f1[m]['within_question_auc']:.3f}" for m in ("direct", "letters", "text")))
        return
    global HINT, KIND
    if a.hint:
        assert a.tag and a.calib and a.cmd in ("train", "retree"), "--hint needs --calib and its own --tag"; hp = {}

        def HINT(rec, hp=hp):
            if a.hint == "B":
                return R7.PLAN(rec)
            if rec["post"] not in hp:
                p, L = orig[rec["post"]]; hp[rec["post"]] = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP)
            return hp[rec["post"]]
        R7.messages7 = hinted_messages; print(f"hint: every prompt lists the questions with the gains of reader {a.hint}", flush=True)
    pol = build(a.model, a.device, lora=a.arm != "head_frozen", rank=a.rank, top=a.lora_top); pol.train(False); pol.cand_chunk = a.cand_chunk
    if a.cmd == "facts":
        rep = {"model": a.model, **facts(pol)}; (out.parent / "facts.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1)); return
    if a.cmd == "preview":
        recs = random.Random(21).sample(train, min(12, len(train))); t0 = time.time(); raw = read_all(pol, recs); secs = (time.time() - t0) / len(recs); rng = np.random.default_rng(0)
        ms = [wm_measures(r, raw[r["post"]]) for r in recs]; sh = [RO.split_half(raw[r["post"]], rng) for r in recs]
        un = []
        for r in recs:
            pM, LM, _ = WM(raw[r["post"]])
            un += [V7.info(pM, L) / V7.H(pM) for q, L in zip(r["questions"], LM) if q["tags"][0] == "unrelated"]
        up = [updating(pol, r, raw[r["post"]]) for r in recs] if a.world_set == "v71" else []; H0 = [V7.H(WM(raw[r["post"]])[0]) for r in recs]
        bf = [m["best_frac"] for m in ms]; unr = [max([V7.info(*WM(raw[r["post"]])[:1], L) / V7.H(WM(raw[r["post"]])[0]) for q, L in zip(r["questions"], WM(raw[r["post"]])[1]) if q["tags"][0] == "unrelated"] or [0.0]) for r in recs]
        rules = {"i_split_half_ge_0.7": bool(np.nanmedian(sh) >= 0.7), "ii_unrelated_le_0.02_in_9": int(sum(u <= 0.02 for u in unr)),
                 "iii_not_empty_in_8": int(sum(h >= 1.0 and b >= 0.10 for h, b in zip(H0, bf))), "iv_updating_in_8": int(sum(x < y for x, y in up)) if up else None,
                 "update_kl_to_bayes": float(np.mean([x for x, _ in up])) if up else None, "update_kl_to_prior": float(np.mean([y for _, y in up])) if up else None}
        rules["pass"] = bool(rules["i_split_half_ge_0.7"] and rules["ii_unrelated_le_0.02_in_9"] >= 9 and rules["iii_not_empty_in_8"] >= 8 and (not up or rules["iv_updating_in_8"] >= 8))
        rep = {"model": a.model, "rules_section_21": rules, "secs_per_world": secs, "split_half_median": float(np.nanmedian(sh)), "split_half": [None if x != x else round(x, 3) for x in sh],
               **{k: float(np.nanmedian([m[k] for m in ms])) for k in ("rel", "H0_M", "best_frac", "rho_W", "cell_agree", "world_gap", "JW_star", "JM_star")},
               "unrelated_frac_median": float(np.median(un)), "unrelated_le_0.02": int(sum(u <= 0.02 for u in un))}
        (out / "preview.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1)); return
    bp = out / "readout_base.json"
    if a.cmd == "base":
        part = out / "readout_base.part.json"                                      # the stored file is what every arm reads
        wm = wm_worlds(dev); todo = wm if a.gamma else train + dev      # --gamma given: only the development worlds used for the world-model checks are read
        save_raw(read_all(pol, todo, base=True, log="base read-out", part=part), bp); raw0 = load_raw(bp); part.unlink(missing_ok=True)
        with chunk(pol, a.eval_chunk):
            tau, ent, target = B.set_tau_ref(pol, train, encode=R7.encode7)
        if a.base_fast:
            assert a.gamma; (out / "base.json").write_text(json.dumps({"tau_ref": tau, "train": len(train), "dev": len(dev), "gamma": a.gamma, "gamma_given": True, "k": K_REP, "fast": True}, indent=1)); print("BASE", tau, a.gamma, flush=True); return
        raw_ms = [wm_measures(r, raw0[r["post"]]) for r in wm]
        GAMMA, g_target, g_curve = (a.gamma, None, None) if a.gamma else fit_gamma(train, raw0); ms = [wm_measures(r, raw0[r["post"]]) for r in wm]
        info = {"tau_ref": tau, "train": len(train), "dev": len(dev), "wm_worlds": len(wm), "gamma": GAMMA, "gamma_given": bool(a.gamma), "gamma_target_bits": g_target, "gamma_curve": g_curve,
                "dev_base_gamma1": {k: float(np.nanmean([m[k] for m in raw_ms])) for k in raw_ms[0]}, "dev_base": {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}}
        (out / "base.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1)); return
    raw0 = load_raw(bp); info = json.load(open(out / "base.json")); pol.tau_ref, GAMMA = info["tau_ref"], info["gamma"]
    if is_M and a.no_gate:                                 # the model's world is what it is (author 2026-11-25): the training worlds that were read out
        n0 = len(train); train = [r for r in train if r["post"] in raw0]; print(f"{a.arm}: {len(train)} of {n0} training worlds have the model's tables", flush=True); assert len(train) >= 60
    if is_M and any(r["post"] not in raw0 for r in train):
        print(f"NOT RUN {a.arm}: this run did not read the model's tables for the training worlds", flush=True); return
    if is_M and not a.limit and not a.no_gate:              # the model's own table is trained on only if it passed its checks
        if not (out / "preview.json").exists():
            print(f"NOT RUN {a.arm}: no preview of the read-out in this run", flush=True); return
        f = json.load(open(fp))[READOUT]; pv = json.load(open(out / "preview.json"))["rules_section_21"]
        if not (pv["pass"] and f["within_question_auc"] >= FACT_AUC and f["info_fact_questions"] >= FACT_RATIO * f["info_small_talk"]):
            print(f"NOT RUN {a.arm}: the read-out failed its checks (facts {f}, section-21 rules {pv})", flush=True); return
    kind = a.arm.split("_")[0] if a.arm.split("_")[0] in ("dpo", "top", "topgen", "soft", "softk") else "distill"; anchor = a.arm.endswith("_anchor")
    by_d = a.arm in D_ARMS; act = Choice(pol) if by_d else pol      # act: the policy that is sampled, picked by and scored
    if a.cmd == "retree":      # a finished arm's choices at every history of the development worlds (no training): for re-valuation under other tables
        d = out / (a.arm + a.tag); set_weights(pol, torch.load(d / "weights.pt")); ensure_root(train + dev, out / "root_q.json"); KIND = json.load(open(d / "kind_offsets.json")) if kind == "softk" else None
        with chunk(pol, a.eval_chunk):
            rows = eval_policy(act, dev, raw0, json.load(open(out / "ref_rows.json")), ctx=0, part=d / "rows_tree.part.json", dep=True)
        json.dump(rows, open(d / "rows_tree.json", "w"), default=float); print("RETREE", a.arm, float(np.mean([x["J"] for x in rows])), flush=True); return
    if a.cmd == "wmcheck":     # REBUILD 22.48 V5: the belief check that --skip-eval left out, for a trained adapter (no training, no policy score)
        d = out / (a.arm + a.tag); set_weights(pol, torch.load(d / "weights.pt", map_location="cpu")); pol.train(False)
        wm = [r for r in wm_worlds(dev) if r["post"] in raw0]; R = {}
        for k, base in (("base", True), ("after", False)):              # the same worlds, the same session: adapter off, then on
            f = d / f"wm_read_{k}.json"
            if not f.exists():
                save_raw(read_all(pol, wm, base=base, log=f"belief check, adapter {'off' if base else 'on'}", part=d / f"wm_read_{k}.part.json"), f)
                (d / f"wm_read_{k}.part.json").unlink(missing_ok=True)
            R[k] = load_raw(f)
        m0, m1, ms = ([wm_measures(r, X_[r["post"]]) for r in wm] for X_ in (R["base"], R["after"], raw0))
        dr = [drift(r, R["base"][r["post"]], R["after"][r["post"]]) for r in wm]; ds = [drift(r, raw0[r["post"]], R["base"][r["post"]]) for r in wm]   # ds: the base read in this session against the stored one
        with torch.no_grad():
            tl0, tl1 = text_loss(pol, dev, base=True), text_loss(pol, dev)
            with pol.model.disable_adapter():
                f0 = facts(pol)
            f1 = facts(pol)
        gap = [y["world_gap"] - x["world_gap"] for x, y in zip(m0, m1)]; mean = lambda xs, k: float(np.nanmean([x[k] for x in xs]))  # noqa: E731
        res = {"model": a.model, "run": out.name, "arm": a.arm + a.tag, "worlds": len(wm), "lam": R7.LAM, "gamma": GAMMA, "k": K_REP,
               "d_world_gap": float(np.mean(gap)), "d_world_gap_ci": ci(gap), "world_gap_base": mean(m0, "world_gap"), "world_gap_after": mean(m1, "world_gap"), "world_gap_stored": mean(ms, "world_gap"),
               "rho_W_base": mean(m0, "rho_W"), "rho_W_after": mean(m1, "rho_W"), "cell_agree_base": mean(m0, "cell_agree"), "cell_agree_after": mean(m1, "cell_agree"),
               **{k: mean(dr, k) for k in ("drift_t0", "drift_t1", "wording_floor", "prior_drift")}, "session_drift_t0": mean(ds, "drift_t0"), "session_prior_drift": mean(ds, "prior_drift"),
               "text_loss_base": tl0, "text_loss_after": tl1, "facts_base": f0, "facts_after": f1,
               "per_world": [{"post": r["post"], **{f"{k}_base": x[k] for k in ("world_gap", "rho_W")}, **{f"{k}_after": y[k] for k in ("world_gap", "rho_W")}, **z} for r, x, y, z in zip(wm, m0, m1, dr)]}
        json.dump(res, open(d / "wmcheck.json.tmp", "w"), indent=1, default=float); os.replace(d / "wmcheck.json.tmp", d / "wmcheck.json")
        print("WMCHECK DONE", a.arm + a.tag, json.dumps({k: v for k, v in res.items() if k not in ("per_world", "facts_base", "facts_after")}, default=float), flush=True); return
    d = out / (a.arm + a.tag); d.mkdir(exist_ok=True); ck = d / "ckpt"; ck.mkdir(exist_ok=True); st = ck / "state.json"
    rng = np.random.default_rng(a.seed); perm = [train[i] for i in rng.permutation(len(train))]; n_sel = min(a.select, len(perm) // 3)
    sel, fit = (perm[len(perm) - n_sel:], perm[:len(perm) - n_sel]) if n_sel else ([], perm); tr_eval = fit[:TRAIN_EVAL_N]      # sel: never trained on, picks the pass
    ensure_root(train + dev, out / "root_q.json")
    data = [with_M(r, raw0[r["post"]]) for r in fit] if is_M else fit
    if kind == "softk":                           # from the fitted training worlds only: the select and development worlds take no part
        KIND = kind_table(fit, a.seed); json.dump(KIND, open(d / "kind_offsets.json", "w"), indent=1)
        print("softk: kinds with a positive head start by questions asked:", [sum(x > 0 for x in v.values()) for v in KIND["v"]], "of", len(KIND["v"][0]), flush=True)
    if is_M:                                      # the pass is chosen in the model's own world too: select and curve worlds carry M's values
        sel_c, tr_c, dev_c = [[with_M(r, raw0[r["post"]]) for r in rs if r["post"] in raw0] for rs in (sel, tr_eval, dev)]
        ensure_root(data + sel_c + tr_c + dev_c, out / "root_q_M.json")     # in parallel and kept: one at a time in the training loop it cost about 20 s a world
    else:
        sel_c, tr_c, dev_c = sel, tr_eval, None
    params = [q for q in pol.model.parameters() if q.requires_grad] if a.arm != "head_frozen" else list(pol.head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr if a.arm != "head_frozen" else 1e-3, weight_decay=0.0); cache = B.RefCache()
    n_ep = int(a.passes * len(data)); t0 = time.time(); curve, best, ep0, stopped = [], None, 0, None
    if st.exists():                               # a session was lost during this arm: continue after the last finished pass
        s = json.load(open(st)); set_weights(pol, torch.load(ck / "last.pt")); ep0, curve, best, stopped = s["ep"], s["curve"], s["best"], s.get("stopped"); rng.bit_generator.state = s["rng"]
        print(f"continuing {a.arm} after episode {ep0} of {n_ep} (the optimiser's moments start again)", flush=True)
        if stopped:
            ep0 = n_ep                            # training had already ended early: go straight to scoring
    pol.train(True); opt.zero_grad()
    for ep in range(ep0 + 1, n_ep + 1):
        rec = data[(ep - 1) % len(data)]; loss = episode(pol, rec, kind, rng, cache, backward=lambda l: (l / 4).backward(), by_d=by_d); al = 0.0
        if anchor:
            al = anchor_step(pol, rec, rng, RO.LetterReader(pol.model, pol.tok, pol.device).ids, ANCHOR_W / 4)
        if ep % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        if pol.device == "mps":
            torch.mps.empty_cache()
        if ep % 25 == 0:
            print(f"ep {ep}/{n_ep} {(time.time() - t0) / max(1, ep - ep0):.2f}s/ep loss {loss:.3f} anchor {al:.4f}", flush=True)
        if ep % len(data) == 0 or ep == n_ep:      # end of a pass: the curve, a checkpoint, the pass to keep, and whether to go on
            pol.train(False)
            with chunk(pol, a.eval_chunk):
                m = {"ep": ep, "pass": ep / len(data), **{k: root_value(act, rs) for k, rs in (("select", sel_c), ("train", tr_c), ("dev", dev), ("devM", dev_c)) if rs}}
            curve.append(m); torch.save(get_weights(pol), ck / "last.pt.tmp"); os.replace(ck / "last.pt.tmp", ck / "last.pt")   # a stop mid-write leaves the old file
            if sel and (best is None or m["select"][0] > best["value"]):
                best = {"value": m["select"][0], "ep": ep, "pass": m["pass"]}; shutil.copy(ck / "last.pt", ck / "best.pt.tmp"); os.replace(ck / "best.pt.tmp", ck / "best.pt")
            if (out / f"STOP_{a.arm}{a.tag}").exists():   # the person watching the curve ends the arm here (docs/COLAB_HANDOFF.md section 4)
                stopped = "stop file"
            elif sel and a.patience and best and (ep - best["ep"]) >= a.patience * len(data):
                stopped = f"no better first move on the select worlds for {a.patience} passes"
            tmp = ck / "state.tmp"; json.dump({"ep": ep, "curve": curve, "best": best, "stopped": stopped, "rng": rng.bit_generator.state}, open(tmp, "w")); tmp.replace(st)
            print("CURVE", a.arm, json.dumps(m), flush=True); pol.train(True); opt.zero_grad()
            if stopped:
                print(f"training of {a.arm} ends after pass {m['pass']:.0f}: {stopped}", flush=True); break
    pol.train(False); train_secs = time.time() - t0; done_ep = curve[-1]["ep"] if curve else n_ep
    if sel and best and best["ep"] != done_ep:    # the development worlds take no part in this choice
        set_weights(pol, torch.load(ck / "best.pt")); print(f"keeping the weights after pass {best['pass']:.0f} (best first move on the {len(sel)} select worlds)", flush=True)
    if a.skip_eval:                               # REBUILD 22.42: the adapter only; policy_wm_final.py scores it in parallel streams
        res = {"arm": a.arm, "lora_top": a.lora_top, "tag": a.tag, "lr": a.lr, "rank": a.rank, "k": K_REP, "tables": "M" if is_M else "W", "hint": a.hint, "kind_offsets": KIND,
               "model": a.model, "episodes": done_ep, "episodes_planned": n_ep, "stopped": stopped, "accum": a.accum, "train_secs": train_secs, "lam": R7.LAM, "cap": R7.CAP,
               "curve": curve, "best": best, "summary": {"choice": "d" if by_d else "mean"}, "eval": "skipped here; scored by policy_wm_final.py (REBUILD 22.42)"}
        torch.save(get_weights(pol), d / "weights.pt.tmp"); os.replace(d / "weights.pt.tmp", d / "weights.pt")       # result.json last: the job scripts take it as "trained"
        json.dump(res, open(d / "result.json.tmp", "w"), indent=1, default=float); os.replace(d / "result.json.tmp", d / "result.json"); shutil.rmtree(ck)
        print("TRAINED", a.arm, json.dumps({k: res[k] for k in ("episodes", "stopped", "train_secs", "lam")}, default=float), flush=True); return
    bl = baselines(fit, dev, out / f"baselines_s{a.seed}_{len(fit)}.json"); wm = [r for r in wm_worlds(dev) if r["post"] in raw0]
    with chunk(pol, a.eval_chunk):
        ref = ref_rows(pol, dev + tr_eval, raw0, out / "ref_rows.json", a.no_ref, json.load(open(out / "root_q_M.json")) if (a.no_ref and (out / "root_q_M.json").exists()) else None)
        rows = [{**x, **bl["rows"][x["post"]]} for x in eval_policy(act, dev, raw0, ref, ctx=CTX_N, part=d / "rows_dev.part.json", dep=by_d)]; print("policy scored", flush=True)
        rows_tr = eval_policy(act, tr_eval, raw0, ref, part=d / "rows_train.part.json"); print("policy scored on training worlds", flush=True)
        gen = None
        if pol.mode == "lm" and hasattr(pol, "generate") and not a.no_gen:       # what the model writes when it is not given the menu (base and trained)
            gen_rows, gen = R7.free_generation7(pol, dev, GEN_N, np.random.default_rng(0)); json.dump(gen_rows, open(d / "generation.json", "w"), indent=1)
    raw1 = raw0 if a.arm == "head_frozen" else read_all(pol, wm, log="after read-out")
    wp = out / "wm_base.json"; wc = json.load(open(wp)) if wp.exists() else {}        # the base measures are the same for every arm
    if any(r["post"] not in wc for r in wm):
        wc.update({r["post"]: wm_measures(r, raw0[r["post"]]) for r in wm if r["post"] not in wc}); json.dump(wc, open(wp, "w"), default=float)
    wm0 = [wc[r["post"]] for r in wm]; wm1 = wm0 if a.arm == "head_frozen" else [wm_measures(r, raw1[r["post"]]) for r in wm]
    dr = [drift(r, raw0[r["post"]], raw1[r["post"]]) for r in wm]
    tl0 = text_loss(pol, dev, base=True); tl1 = tl0 if a.arm == "head_frozen" else text_loss(pol, dev)
    fp = out.parent / "facts.json"; f0 = json.load(open(fp)) if fp.exists() else None
    f1 = None if (a.no_facts or f0 is None) else (f0 if a.arm == "head_frozen" else facts(pol))
    summ = summarise(rows, wm0, wm1, dr, tl0, tl1); summ["eta_train"] = sum(x["J"] for x in rows_tr) / sum(x["J_star"] for x in rows_tr)
    summ["eta_train_ref"] = sum(x["J_ref"] for x in rows_tr) / sum(x["J_star"] for x in rows_tr)
    for k in DEP:
        if all(k in x for x in rows):
            summ[k] = float(np.mean([x[k] for x in rows]))
    summ["J"] = float(np.mean([x["J"] for x in rows])); summ["choice"] = "d" if by_d else "mean"
    res = {"arm": a.arm, "lora_top": a.lora_top, "tag": a.tag, "lr": a.lr, "rank": a.rank, "k": K_REP, "tables": "M" if is_M else "W", "hint": a.hint, "kind_offsets": KIND, "model": a.model, "episodes": done_ep, "episodes_planned": n_ep, "stopped": stopped, "accum": a.accum, "generation": gen, "fit_worlds": len(fit), "select_worlds": [r["post"] for r in sel], "train_secs": train_secs, "summary": summ,
           "curve": curve, "best": best, "baselines": {k: v for k, v in bl.items() if k != "rows"}, "facts_base": f0, "facts_after": f1,
           "rows": rows, "rows_train": rows_tr, "wm_base": wm0, "wm_after": wm1, "drift": dr}
    torch.save(get_weights(pol), d / "weights.pt")                                   # the trained adapter and head
    json.dump(res, open(d / "result.json", "w"), indent=1, default=float); save_raw({k: raw1[k] for k in (r["post"] for r in wm)}, d / "readout_after.json")
    shutil.rmtree(ck)
    print("RESULT", a.arm, json.dumps(res["summary"], default=float), flush=True)


if __name__ == "__main__":
    main()
