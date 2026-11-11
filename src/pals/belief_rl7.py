"""Training and exact evaluation for environment v7 with variable-length conversations (docs/BELIEF_REBUILD.md
section 19.2). The model may ask up to CAP questions or stop at any turn; each question earns its exact information
gain minus LAM bits, and "stop" earns 0. All values come from belief_world7.StopPlanner on the record's written model.

- The policy is belief_rl.Policy unchanged; "stop" is one more candidate (STOP_TEXT) on every menu, index STOP.
- Method A ("spi"): Q^pi(h, q) = gain(h, q) - LAM + V(h'), with one answer a drawn from the world and
  V(h') = sum_q' pi(q' | h') Q*(h', q'): the model's own next choice, then the exact planner (the v5 Method A idea).
  Q(stop) = 0. The update is belief_rl.spi_loss at every state the episode visits.
- Method B ("distill"): cross-entropy to pi_ref * exp(Q* / tau) at every visited state.
- Evaluation is exact over every answer path: expected net value, information and number of questions.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from . import belief_rl as B
from . import belief_world7 as V7

LAM, CAP = 0.3, 4                       # bits per question, most questions (fixed on pilot worlds before training)
STOP = -1
STOP_TEXT = "Thank you, I think I have a clear enough picture now."


class Planners:
    """LRU of StopPlanners, one per record (the memo of one world is up to ~80,000 histories)."""

    def __init__(self, size=48):
        self.d = OrderedDict(); self.size = size

    def __call__(self, rec):
        k = id(rec)
        if k not in self.d:
            p = np.array([h["prior"] for h in rec["hypotheses"]]); p = p / p.sum()
            self.d[k] = V7.StopPlanner(p, [np.array(L) for L in rec["lik"]], LAM, CAP)
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        self.d.move_to_end(k)
        return self.d[k]


PLAN = Planners()


def encode7(policy, rec, hist):
    """Encoded state whose menu is the unasked questions plus STOP."""
    key = (id(rec), hist, "stop")
    if key in policy._enc:
        policy._enc.move_to_end(key); return policy._enc[key]
    pre = policy.tok.apply_chat_template(B.messages(rec, hist), add_generation_prompt=True, tokenize=True)
    pre = list(pre["input_ids"] if not isinstance(pre, list) else pre)
    ms = B.menu(rec, hist) + [STOP]
    cands = [policy.tok(rec["questions"][q]["text"] if q != STOP else STOP_TEXT, add_special_tokens=False).input_ids for q in ms]
    e = B.Encoded(pre, cands, ms); policy._enc[key] = e
    while len(policy._enc) > policy.enc_max:
        policy._enc.popitem(last=False)
    return e


def qstar(rec, hist, menu):
    qv, _ = PLAN(rec).Q(hist)
    return np.array([0.0 if q == STOP else qv[q] for q in menu])


def q_pi(policy, rec, hist, enc, rng):
    sp = PLAN(rec); g, pa = sp.gains(hist); out = []
    for q in enc.menu:
        if q == STOP:
            out.append(0.0); continue
        P = pa[q]; a = int(rng.choice(len(P), p=P / P.sum())); h2 = hist + ((q, a),)
        v = 0.0
        if len(h2) < CAP:
            e2 = encode7(policy, rec, h2); s2, _ = policy.logits(e2); pi = F.softmax(s2, 0).cpu().numpy()
            v = float(pi @ qstar(rec, h2, e2.menu))
        out.append(g[q] - LAM + v)
    return torch.tensor(out, device=policy.device, dtype=torch.float32)


def episode_loss7(policy, rec, method, rng, ref_cache, kl=0.05, ent=0.01, adv_scale=50.0, tau_b=0.02):
    """One on-policy conversation: a loss at every state visited until the policy stops (or reaches CAP)."""
    hist, losses, stats = (), [], {"questions": 0}
    while len(hist) < CAP:
        enc = encode7(policy, rec, hist); s, _ = policy.logits(enc); lp = F.log_softmax(s, 0)
        lr = F.log_softmax(ref_cache.get(policy, rec, ("stop",) + hist, enc), 0)
        if method == "spi":
            with torch.no_grad():
                Q = q_pi(policy, rec, hist, enc, rng)
            losses.append(B.spi_loss(lp, Q, lr, kl, ent, adv_scale))
        else:
            Q = torch.tensor(qstar(rec, hist, enc.menu), device=policy.device, dtype=torch.float32)
            losses.append(B.distill_loss(lp, Q, lr, tau_b))
        pi = lp.exp().detach().cpu().numpy().astype(float); q = enc.menu[rng.choice(len(pi), p=pi / pi.sum())]
        if q == STOP:
            break
        _, pa = PLAN(rec).gains(hist); a = int(rng.choice(pa.shape[1], p=pa[q] / pa[q].sum())); hist = hist + ((q, a),)
        stats["questions"] += 1
    loss = torch.stack(losses).sum(); stats["loss"] = float(loss.detach()); stats["states"] = len(losses)
    return loss, stats


# ---------------------------------------------------------------- exact evaluation
@torch.no_grad()
def chooser(policy, rec, ref=False):
    def choose(hist):
        enc = encode7(policy, rec, hist); s = policy.ref_logits(enc) if ref else policy.logits(enc)[0]
        q = enc.menu[int(torch.argmax(s))]; return None if q == STOP else q
    return choose


def rule_chooser(rec, t1, t2):
    types = [q["tags"][0] for q in rec["questions"]]
    seq = [types.index(t) for t in (t1, t2) if t in types]

    def choose(hist):
        return seq[len(hist)] if len(hist) < len(seq) else None
    return choose


def world_values(rec):
    """Exact reference values for one record: optimal, greedy-with-stop, best fixed set, best rule."""
    sp = PLAN(rec); opt = sp.run(sp.optimal); gr = sp.run(sp.greedy); fx = sp.best_fixed_set()
    rules = {f"{a}_then_{b}": sp.run(rule_chooser(rec, a, b))[0] for a, b in V7.RULES.values()}
    return {"J_star": opt[0], "info_star": opt[1], "n_star": opt[2], "J_greedy": gr[0], "J_fixed": fx[0], "n_fixed": len(fx[1]),
            "J_rule": max(rules.values())}


def evaluate7(policy, recs, n_boot=2000, use_model=True):
    rows = []
    for r in recs:
        sp = PLAN(r); w = r.get("stop_values") or r.get("_values") or world_values(r); r["_values"] = w
        w = {k: w[k] for k in ("J_star", "info_star", "n_star", "J_greedy", "J_fixed", "n_fixed", "J_rule")}
        m = sp.run(chooser(policy, r)) if use_model else (np.nan,) * 4
        ref = sp.run(chooser(policy, r, ref=True)) if use_model else (np.nan,) * 4
        rows.append({"post": r["post"], "domain": r["domain"], "J": m[0], "info": m[1], "n": m[2], "cap": m[3],
                     "J_ref": ref[0], "n_ref": ref[2], **w})
    cl = [x["post"] for x in rows]

    def ratio(a, b):
        return lambda xs: float(np.sum([x[a] for x in xs]) / np.sum([x[b] for x in xs]))
    out = {"n": len(rows)}
    for name in ("J", "J_ref", "J_greedy", "J_fixed", "J_rule"):
        f = ratio(name, "J_star"); out[f"eta_{name}"] = f(rows); out[f"eta_{name}_ci"] = B.cluster_ci(rows, cl, f, n_boot)
    adapt = [x for x in rows if x["J_star"] - x["J_fixed"] >= 0.005]
    for name in ("J", "J_ref", "J_greedy", "J_rule"):
        f = lambda xs, k=name: float(np.sum([x[k] - x["J_fixed"] for x in xs]) / np.sum([x["J_star"] - x["J_fixed"] for x in xs]))  # noqa: E731
        out[f"eta_adapt_{name}"] = f(adapt); out[f"eta_adapt_{name}_ci"] = B.cluster_ci(adapt, [x["post"] for x in adapt], f, n_boot)
    for k in ("n", "n_ref", "n_star", "n_fixed", "cap", "info", "info_star"):
        out[f"mean_{k}"] = float(np.mean([x[k] for x in rows]))
    a_diff = lambda xs: float(np.sum([x["J"] - x["J_rule"] for x in xs]) / np.sum([x["J_star"] for x in xs]))  # noqa: E731
    out["a_eta_minus_rule"] = a_diff(rows); out["a_ci"] = B.cluster_ci(rows, cl, a_diff, n_boot)
    out["rows"] = rows
    return out


def criteria7(ev, nev):
    def c(e):
        return {"a_eta_minus_rule": e["a_eta_minus_rule"], "a_ci": e["a_ci"], "a_pass": e["a_ci"][0] > 0,
                "b_eta_adapt": e["eta_adapt_J"], "b_ci": e["eta_adapt_J_ci"], "b_pass": e["eta_adapt_J_ci"][0] > 0}
    out = {"all": c(ev)}
    if nev:
        out["held_out_domains"] = c(nev); out["d_pass"] = out["all"]["a_pass"] and out["all"]["b_pass"] and \
            out["held_out_domains"]["a_pass"] and out["held_out_domains"]["b_pass"]
    return out


@torch.no_grad()
def contrast_points7(policy, recs, use_ref=False):
    """H1 (counterexample vs supporting example) and H3 (record vs memory) at the root: (cluster, Q* difference,
    score difference, 1)."""
    pairs = {"H1": ("counter_0", "example_0"), "H3_selection": ("recent_0", "example_0"),
             "H3_source_recent": ("recordrecent_0", "recent_0"), "H3_source_count": ("record_0", "count_0")}
    out = {k: [] for k in pairs}
    for r in recs:
        enc = encode7(policy, r, ()); s = policy.ref_logits(enc) if use_ref else policy.logits(enc)[0]
        pos = {q: i for i, q in enumerate(enc.menu)}; ix = {q["key"]: i for i, q in enumerate(r["questions"])}; qv = qstar(r, (), enc.menu)
        for name, (hi, lo) in pairs.items():
            a, b = ix.get(hi), ix.get(lo)
            if a is not None and b is not None:
                out[name].append((r["post"], float(qv[pos[a]] - qv[pos[b]]), float(s[pos[a]] - s[pos[b]]), 1.0))
    return out
