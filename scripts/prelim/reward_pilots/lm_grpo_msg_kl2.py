"""Can a real language model learn this reward from text? GRPO on a small pretrained LM reading the masked opening. Action: one catalog question, full text, closed set; log-prob is the model's own token log-probability, normalised over the catalog.
Reward: table lookup of information in nats, no LLM or judge in the loop. Scored on unseen authors by measured gain from the table. Only the last two blocks and the output head train.
Usage: lm_grpo_pilot.py <rmhd_dir> <cross_rmhd.npz> <model> [steps]"""
import copy
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root, npz, name = sys.argv[1], sys.argv[2], sys.argv[3]; STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 120
Z = np.load(npz); G, KL, SS, yc = Z["G"], Z["KL"], Z["S"], Z["yS"]; Q = json.load(open(npz.replace("msg_table2.npz", "cross_rmhd_q.json"))); T = G.shape[1]; PC = 400
csv.field_size_limit(10**8); rng = np.random.default_rng(0)
split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 4]
MASK = re.compile(r"\b(adhd|add|alcohol\w*|drink\w*|sober\w*|anxi\w*|autis\w*|aspergers?|asd|bipolar|manic|mania|bpd|borderline|depress\w*|health ?anxiety|hypochondri\w*|lonel\w*|ptsd|c-?ptsd|trauma\w*|schizo\w*|psychos\w*|social ?anxiety)\b", re.I)
posts = []; labels = []; authors = []; classes = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{root}/*.csv"))
for ci, c in enumerate(classes):
    rows = list(csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace"))); rng.shuffle(rows); got = 0; seen = set()
    for r in rows:
        ss = split(re.sub(r"\br/\w+", "", r.get("post") or "")); a = r.get("author") or ""
        if got >= PC or a in seen or a in ("", "[deleted]") or not (6 <= len(ss) <= 60):
            continue
        posts.append(MASK.sub("this", ss[0])); labels.append(ci); authors.append(a); seen.add(a); got += 1
assert np.array_equal(np.array(labels)[SS], yc), "posts do not line up with the cached table"
posts = [posts[i] for i in SS]; authors = [authors[i] for i in SS]; n = len(posts)
au = np.array(authors); ua = np.random.default_rng(3).permutation(np.unique(au)); te_a = set(ua[:len(ua) // 5]); te = np.array([i for i in range(n) if au[i] in te_a]); tr = np.array([i for i in range(n) if au[i] not in te_a]); print("lr 2e-5, k3 reference KL beta 0.05, per-token normalised, as src/pals/grpo.py"); print("train", len(tr), "test", len(te)); R_ = Z["Rlm"]; SC = 0.5 / R_[tr].std(1).mean(); print("advantage A = s(R - group mean), no std scaling, s =", round(float(SC), 1)); print("reward table, information per question, top:", [(Q[j][:40], round(float(G[tr].mean(0)[j]), 3)) for j in np.argsort(-G[tr].mean(0))[:4]], flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(name); tok.pad_token = tok.pad_token or tok.eos_token; tok.padding_side = "right"; m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev)
for p in m.parameters():
    p.requires_grad = False
blocks = m.model.layers if hasattr(m, "model") and hasattr(m.model, "layers") else m.transformer.h
train = list(blocks[-2:].parameters()) + list(m.get_output_embeddings().parameters())
for p in train:
    p.requires_grad = True
print("model", name, "trainable", sum(p.numel() for p in train), "of", sum(p.numel() for p in m.parameters()), flush=True)
ref_m = copy.deepcopy(m); ref_m.train(False)
for p in ref_m.parameters():
    p.requires_grad = False
qid = [tok(" " + q, add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for q in Q]


def logits_over_catalog(ds, grad=True):
    """Token log-prob of each catalog question after each prompt, normalised over the catalog. Returns batch x T."""
    res = []
    for d in ds:
        pr = tok(f"A person writes: {d[:300]}\nA helpful follow-up question:", add_special_tokens=True)["input_ids"][-80:]; L = max(len(q) for q in qid) + len(pr); ids = torch.full((T, L), tok.pad_token_id); mask = torch.zeros((T, L), dtype=torch.long); lab = torch.zeros((T, L), dtype=torch.bool)
        for j, q in enumerate(qid):
            s = pr + q; ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1; lab[j, len(pr):len(s)] = True
        ids, mask, lab = ids.to(dev), mask.to(dev), lab.to(dev)
        with torch.set_grad_enabled(grad):
            lg = torch.log_softmax(m(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1], -1); tk = lg.gather(2, ids[:, 1:, None])[..., 0]; s = (tk * lab[:, 1:]).sum(1) / lab[:, 1:].sum(1).clamp(min=1); res.append(s * 6.0)
    return torch.stack(res)


def score(idx):
    out = []; tops = np.zeros(T)
    for i in range(0, len(idx), 8):
        b = idx[i:i + 8]; lp = torch.log_softmax(logits_over_catalog([posts[j] for j in b], grad=False), -1).cpu().numpy(); p = np.exp(lp); out.append((p * G[b]).sum(1)); tops += p.sum(0)
    v = np.concatenate(out); return v, tops / len(idx)


def boot(x, y=None):
    z = x if y is None else x - y; b = [z[rng.integers(0, len(z), len(z))].mean() for _ in range(800)]; return f"{z.mean():+.4f} [{np.percentile(b, 2.5):+.4f},{np.percentile(b, 97.5):+.4f}]"


np.random.seed(0); ev = te; s0, t0 = score(ev); print(f"start: measured gain {boot(s0)}; uniform over catalog {boot(G[ev].mean(1))}; top questions {[Q[j][:40] for j in np.argsort(-t0)[:4]]}", flush=True)
o = torch.optim.Adam(train, lr=2e-5); ref = None; t0_ = time.time()
for step in range(1, STEPS + 1):
    b = rng.choice(tr, 4, replace=False); o.zero_grad(); tot = 0.0
    with torch.no_grad():
        P = torch.softmax(logits_over_catalog([posts[j] for j in b], grad=False), -1)
    A = torch.multinomial(P, 8, True).cpu().numpy()
    for k, j in enumerate(b):
        r = torch.tensor(R_[j, A[k]], dtype=torch.float32, device=dev); adv = SC * (r - r.mean())                    # advantages sum to zero, so the catalog normaliser's gradient cancels exactly
        pr = tok(f"A person writes: {posts[j][:300]}\nA helpful follow-up question:", add_special_tokens=True)["input_ids"][-80:]; L = max(len(qid[q]) for q in A[k]) + len(pr); ids = torch.full((8, L), tok.pad_token_id); mask = torch.zeros((8, L), dtype=torch.long); lab = torch.zeros((8, L), dtype=torch.bool)
        for g_, q in enumerate(A[k]):
            sq = pr + qid[q]; ids[g_, :len(sq)] = torch.tensor(sq); mask[g_, :len(sq)] = 1; lab[g_, len(pr):len(sq)] = True
        ids, mask, lab = ids.to(dev), mask.to(dev), lab.to(dev); lg = torch.log_softmax(m(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1], -1); tk = lg.gather(2, ids[:, 1:, None])[..., 0]; nt = lab[:, 1:].sum(1).clamp(min=1); sc = (tk * lab[:, 1:]).sum(1) / nt
        with torch.no_grad():
            tr_ = torch.log_softmax(ref_m(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1], -1).gather(2, ids[:, 1:, None])[..., 0]
        d_ = tr_ - tk; k3 = torch.exp(d_) - d_ - 1; loss = (-(adv * sc).mean() + 0.05 * ((k3 * lab[:, 1:]).sum(1) / nt).mean()) / 4; loss.backward(); tot += float(loss)
    torch.nn.utils.clip_grad_norm_(train, 1.0); o.step()
    if dev == "mps":
        torch.mps.empty_cache()
    if step % 5 == 0:
        print(f"step {step} {time.time() - t0_:.0f}s", flush=True)
    if step % 25 == 0 or step == STEPS:
        v, t = score(ev); print(f"step {step} ({time.time() - t0_:.0f}s): measured gain {boot(v)}; change from start {boot(v, s0)}; controls share {t[-4:].sum():.3f}; top {[(Q[j][:30], round(float(t[j]), 2)) for j in np.argsort(-t)[:3]]}", flush=True)
v, t = score(ev); best = G[tr].mean(0).argmax(); print(f"\nend on unseen authors: measured {boot(v)}; change {boot(v, s0)}; best fixed question from training {boot(G[ev, best])}; RL minus fixed {boot(v, G[ev, best])}; RL minus uniform {boot(v, G[ev].mean(1))}")

v_, t_ = score(ev); lp_ = []
for i in range(0, len(ev), 8):
    lp_.append(torch.softmax(logits_over_catalog([posts[j] for j in ev[i:i + 8]], grad=False), -1).cpu().numpy())
P_ = np.concatenate(lp_); print(f"policy on unseen: entropy {(-(P_ * np.log(np.clip(P_, 1e-12, 1))).sum(1)).mean():.3f}; distinct greedy {len(set(P_.argmax(1).tolist()))}; mean top prob {P_.max(1).mean():.3f}; direct argmax of reward {boot(G[ev, np.where(np.arange(T) >= T - 4, -1e9, R_[ev]).argmax(1)])}")
