"""Training and exact evaluation for environment v7 with variable-length conversations (docs/BELIEF_REBUILD.md
section 19.2). The model may ask up to CAP questions or stop at any turn; each question earns its exact information
gain minus LAM bits, and "stop" earns 0. All values come from belief_world7.StopPlanner on the record's written model.

- The policy is belief_rl.Policy; "stop" is one more candidate (STOP_TEXT) on every menu, index STOP. v7 uses mode
  "lm": a question's score is the LoRA-adapted model's own mean token log-prob of it / tau_ref (no separate head).
- Method A ("spi"): Q^pi(h, q) = gain(h, q) - LAM + E_a[V_pi(h')], V_pi(h') = sum_q' pi(q' | h') Q*(h', q'): the
  model's own next choice, then the exact planner (the v5 Method A idea). It is estimated from one answer drawn from the
  world, with the planner's V*(h') as a control variate (q_pi). Q(stop) = 0. The update is belief_rl.spi_loss at every
  state the episode visits.
- Method B ("distill"): cross-entropy to pi_ref * exp(Q* / tau) at every visited state.
- In lm mode both methods add a generation term at every visited state: the language-model loss on the menu's questions
  (and the stop sentence) weighted by the training target, so free generation moves toward good questions.
- Evaluation is exact over every answer path: expected net value, information and number of questions, for the model,
  pi_ref, the model without the opening (J_noctx), its answer-blind version (J_ablind), and the planner's first question
  followed by the model (J_follow). criteria7 turns these into the tests (a), (a2), (c) and (d).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from . import belief_rl as B
from . import belief_world7 as V7

LAM_OF_RECORD = 0.3                     # bits per question, fixed on pilot worlds before training; run 4's price. Since REBUILD 22.45
                                        # the paper's main price is 0.05 (PALS_LAM=0.05); this stays 0.3 so run 4's folders keep their names
LAM, CAP = float(os.environ.get("PALS_LAM", LAM_OF_RECORD)), 4   # PALS_LAM (REBUILD 22.42): another price; run folders then carry it


def lam_tag():
    """Suffix for run folders trained or scored at a price other than the one of record ("" at 0.3; "_lam050" at 0.05),
    so exact values cached at one price are never read at another."""
    return "" if LAM == LAM_OF_RECORD else f"_lam{round(LAM * 1000):03d}"
STOP = -1
STOP_TEXT = "Thank you, I think I have a clear enough picture now."
NOCTX_TEXT = "(The person's opening message is not shown.)"


class Planners:
    """LRU of StopPlanners, one per record (the memo of one world is up to ~70,000 histories, ~45 MB). Records are used
    one at a time (an episode, an evaluated record), so a few suffice."""

    def __init__(self, size=8):
        self.d = OrderedDict(); self.size = size

    def __call__(self, rec):
        k = id(rec)
        if k not in self.d:                     # the entry holds the record, so its id cannot be reused while cached
            p = np.array([h["prior"] for h in rec["hypotheses"]]); p = p / p.sum()
            self.d[k] = (rec, V7.StopPlanner(p, [np.array(L) for L in rec["lik"]], LAM, CAP))
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        self.d.move_to_end(k)
        return self.d[k][1]


PLAN = Planners()


def root_q(rec):
    """Q*(root, q) for every question and V*(root), kept on the record (the root needs the planner's whole recursion)."""
    if "_root_q" not in rec:
        qv, v = PLAN(rec).Q(()); rec["_root_q"] = (np.array(qv), float(v))
    return rec["_root_q"]


def is_held(rec, domains=(), subs=()):
    """Held out (left out of training and checkpoint choice): the record's (or row's) domain or subreddit is listed."""
    return rec.get("domain") in domains or rec.get("sub") in subs


def messages7(rec, hist, noctx=False):
    """The conversation; noctx replaces the person's opening message with NOCTX_TEXT."""
    m = B.messages(rec, hist)
    if noctx:
        m[1] = {"role": "user", "content": NOCTX_TEXT}
    return m


def encode7(policy, rec, hist, noctx=False):
    """Encoded state whose menu is the unasked questions plus STOP (noctx: the opening hidden, cached separately)."""
    key = (id(rec), hist, "stop_noctx" if noctx else "stop")
    if key in policy._enc:
        policy._enc.move_to_end(key); return policy._enc[key]
    pre = policy.tok.apply_chat_template(messages7(rec, hist, noctx), add_generation_prompt=True, tokenize=True)
    pre = list(pre["input_ids"] if not isinstance(pre, list) else pre)
    ms = B.menu(rec, hist) + [STOP]
    cands = [policy.tok(rec["questions"][q]["text"] if q != STOP else STOP_TEXT, add_special_tokens=False).input_ids for q in ms]
    e = B.Encoded(pre, cands, ms, rec=rec); policy._enc[key] = e
    while len(policy._enc) > policy.enc_max:
        policy._enc.popitem(last=False)
    return e


def qstar(rec, hist, menu):
    qv, _ = root_q(rec) if not hist else PLAN(rec).Q(hist)
    return np.array([0.0 if q == STOP else qv[q] for q in menu])


def q_pi(policy, rec, hist, enc, rng):
    """Q^pi(h, q) for every q on the menu, from one answer a drawn from the world per q, with h2 = h + ((q, a),):
        Q_hat(h, q) = Q*(h, q) + V_pi(h2) - V*(h2),   Q_hat(stop) = 0,
    where V_pi(h2) = sum_q' pi(q' | h2) Q*(h2, q') over the menu incl. stop (the model's next choice, then the planner)
    and V*(h2) is the planner's value; both are 0 when h2 has CAP questions.
    Unbiased for the same Q^pi(h, q) = gain(h, q) - LAM + E_a[V_pi(h2)] as the plain one-sample estimate
    gain - LAM + V_pi(h2) used before, because E_a[V*(h2)] = Q*(h, q) - gain(h, q) + LAM. V*(h2) is a control variate:
    the sampled answer's own luck cancels and only the policy's shortfall at h2 remains, so the near-one-hot spi target
    names the wrong best question far less often (the plain form did in ~72% of draws)."""
    sp = PLAN(rec); qv = qstar(rec, hist, enc.menu); _, pa = sp.gains(hist); out = []
    for i, q in enumerate(enc.menu):
        if q == STOP:
            out.append(0.0); continue
        P = pa[q]; a = int(rng.choice(len(P), p=P / P.sum())); h2 = hist + ((q, a),)
        d = 0.0
        if len(h2) < CAP:
            e2 = encode7(policy, rec, h2); s2, _ = policy.logits(e2); pi = F.softmax(s2.float(), 0).cpu().numpy()
            d = float(pi @ qstar(rec, h2, e2.menu)) - sp.Q(h2)[1]
        out.append(qv[i] + d)
    return torch.tensor(out, device=policy.device, dtype=torch.float32)


def episode_loss7(policy, rec, method, rng, ref_cache, kl=0.05, ent=0.01, adv_scale=50.0, tau_b=0.02, gen_weight=1.0, backward=None):
    """One on-policy conversation: a loss at every state visited until the policy stops (or reaches CAP).
    In lm mode each state also adds gen_weight * -(t * mean token log-prob).sum(), t being the detached training target
    over the menu (spi or distill): the language-model loss on the questions and the stop sentence, weighted by how good
    they are. It reuses the menu loss's forward pass. stats["gen"] is its sum over states (0 in head mode).
    backward: if given, each state's loss except the last is passed to it as soon as the next state is known (e.g. to
    backpropagate and free its graph, so one state's activations are held at a time); the returned loss holds only the
    last state's, and stats["loss"] is always the whole conversation's. The gradient is the same."""
    hist, losses, stats = (), [], {"questions": 0, "gen": 0.0}
    lm = getattr(policy, "mode", "head") == "lm"
    while len(hist) < CAP:
        enc = encode7(policy, rec, hist)
        if lm:
            tl = policy.token_lp(enc); s = tl / policy.tau_ref
        else:
            s, _ = policy.logits(enc)
        lp = F.log_softmax(s, 0); lr = F.log_softmax(ref_cache.get(policy, rec, ("stop",) + hist, enc), 0)
        if method == "spi":
            with torch.no_grad():
                Q = q_pi(policy, rec, hist, enc, rng)
            t = B.spi_target(lr, Q, kl, ent, adv_scale).detach(); loss = B.spi_loss(lp, Q, lr, kl, ent, adv_scale)
        else:
            Q = torch.tensor(qstar(rec, hist, enc.menu), device=policy.device, dtype=torch.float32)
            t = B.distill_target(lr, Q, tau_b).detach(); loss = B.distill_loss(lp, Q, lr, tau_b)
        if lm and gen_weight:
            g = -(t * tl).sum(); loss = loss + gen_weight * g; stats["gen"] += float(g.detach())
        losses.append(loss)
        pi = lp.exp().detach().float().cpu().numpy().astype(float); q = enc.menu[rng.choice(len(pi), p=pi / pi.sum())]
        if q == STOP:
            break
        _, pa = PLAN(rec).gains(hist); a = int(rng.choice(pa.shape[1], p=pa[q] / pa[q].sum())); hist = hist + ((q, a),)
        stats["questions"] += 1
        if backward is not None and len(hist) < CAP:          # another state follows: this one's graph can go now
            backward(losses[-1]); losses[-1] = losses[-1].detach()
    loss = torch.stack(losses).sum(); stats["loss"] = float(loss.detach()); stats["states"] = len(losses)
    return loss, stats


# ---------------------------------------------------------------- exact evaluation
@torch.no_grad()
def scores7(policy, rec, hist, noctx=False, memo=None):
    """The model's scores over encode7's menu (CPU), kept in `memo` per (history, noctx) when one is given."""
    k = (hist, noctx)
    if memo is not None and k in memo:
        return memo[k]
    s = policy.logits(encode7(policy, rec, hist, noctx))[0].float().cpu()
    if memo is not None:
        memo[k] = s
    return s


def chooser(policy, rec, ref=False, noctx=False, memo=None):
    """The model's argmax policy (ref: pi_ref's; noctx: the opening hidden); None = stop."""
    @torch.no_grad()
    def choose(hist):
        enc = encode7(policy, rec, hist, noctx); s = policy.ref_logits(enc) if ref else scores7(policy, rec, hist, noctx, memo)
        q = enc.menu[int(torch.argmax(s))]; return None if q == STOP else q
    return choose


def ablind_chooser(policy, rec, memo=None):
    """The model's answer-blind policy. After an answer, the scores at every possible answer a' to the last question
    (earlier history kept) are log-softmaxed and averaged with weights P(a' | earlier history, last question), and the
    argmax of the average is taken, so the follow-up cannot depend on the last answer. At the root it is the model."""
    sp = PLAN(rec); model = chooser(policy, rec, memo=memo)

    @torch.no_grad()
    def choose(hist):
        if not hist:
            return model(hist)
        e, q = hist[:-1], hist[-1][0]; pa = sp.gains(e)[1][q]; avg = 0.0
        for a in range(len(pa)):
            if pa[a] > 1e-12:
                avg = avg + float(pa[a]) * F.log_softmax(scores7(policy, rec, e + ((q, a),), memo=memo), 0)
        q2 = encode7(policy, rec, hist).menu[int(torch.argmax(avg))]     # the same menu after every a'
        return None if q2 == STOP else q2
    return choose


def follow_chooser(policy, rec, memo=None):
    """The planner's optimal first question (or stop), then the model decides everything after the first answer."""
    qv, v = root_q(rec); first = int(np.argmax(qv)) if v > 0 else None; model = chooser(policy, rec, memo=memo)
    return lambda hist: first if not hist else model(hist)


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


NEW = ("J_noctx", "J_ablind", "J_follow", "root_top1", "root_regret")


@torch.no_grad()
def evaluate7(policy, recs, n_boot=2000, use_model=True, full=True):
    """Exact values per record (rows) and their summary (summarize7). Per record, beyond J, J_ref and the references:
    - J_noctx: the model's argmax policy with the opening message hidden (messages7 noctx);
    - J_ablind: the model's answer-blind policy (ablind_chooser);
    - J_follow: the planner's optimal first question, then the model;
    - root_top1: the model's first choice equals the planner's (stop = None on both sides);
    - root_regret: V*(root) - Q*(root, model's first choice), bits, stop worth 0.
    full=False (checkpoint scoring) skips these five."""
    rows = []
    for r in recs:
        sp = PLAN(r); w = r.get("stop_values") or r.get("_values") or world_values(r); r["_values"] = w
        w = {k: w[k] for k in ("J_star", "info_star", "n_star", "J_greedy", "J_fixed", "n_fixed", "J_rule")}
        memo = {}
        m = sp.run(chooser(policy, r, memo=memo)) if use_model else (np.nan,) * 4
        ref = sp.run(chooser(policy, r, ref=True)) if use_model else (np.nan,) * 4
        row = {"post": r["post"], "domain": r["domain"], "sub": r.get("sub"), "J": m[0], "info": m[1], "n": m[2], "cap": m[3],
               "J_ref": ref[0], "n_ref": ref[2], **w}
        if full and use_model:
            qv, v = root_q(r); q0 = chooser(policy, r, memo=memo)(()); opt0 = int(np.argmax(qv)) if v > 0 else None
            row.update({"J_noctx": sp.run(chooser(policy, r, noctx=True, memo=memo))[0], "J_ablind": sp.run(ablind_chooser(policy, r, memo))[0],
                        "J_follow": sp.run(follow_chooser(policy, r, memo))[0], "root_top1": float(q0 == opt0),
                        "root_regret": v - (0.0 if q0 is None else float(qv[q0]))})
        elif full:
            row.update(dict.fromkeys(NEW, np.nan))
        rows.append(row)
    out = summarize7(rows, n_boot, full); out["rows"] = rows
    return out


def summarize7(rows, n_boot=2000, full=True):
    """Ratios of sums over records (eta_X = sum X / sum J*) with 95% intervals that resample sentences (posts); the
    criterion differences J_minus_X = (sum J - sum X) / sum J*. Also gives a subset's summary from evaluate7's rows."""
    cl = [x["post"] for x in rows]

    def ratio(a, b):
        return lambda xs: float(np.sum([x[a] for x in xs]) / np.sum([x[b] for x in xs]))

    def diff(a, b):
        return lambda xs: float(np.sum([x[a] - x[b] for x in xs]) / np.sum([x["J_star"] for x in xs]))
    out = {"n": len(rows)}
    for name in ("J", "J_ref", "J_greedy", "J_fixed", "J_rule") + (("J_noctx", "J_ablind", "J_follow") if full else ()):
        f = ratio(name, "J_star"); out[f"eta_{name}"] = f(rows); out[f"eta_{name}_ci"] = B.cluster_ci(rows, cl, f, n_boot)
    adapt = [x for x in rows if x["J_star"] - x["J_fixed"] >= 0.005]
    for name in ("J", "J_ref", "J_greedy", "J_rule"):
        f = lambda xs, k=name: float(np.sum([x[k] - x["J_fixed"] for x in xs]) / np.sum([x["J_star"] - x["J_fixed"] for x in xs]))  # noqa: E731
        out[f"eta_adapt_{name}"] = f(adapt); out[f"eta_adapt_{name}_ci"] = B.cluster_ci(adapt, [x["post"] for x in adapt], f, n_boot)
    for k in ("n", "n_ref", "n_star", "n_fixed", "cap", "info", "info_star"):
        out[f"mean_{k}"] = float(np.mean([x[k] for x in rows]))
    a_diff = diff("J", "J_rule"); out["a_eta_minus_rule"] = a_diff(rows); out["a_ci"] = B.cluster_ci(rows, cl, a_diff, n_boot)
    if full:
        for k in ("root_top1", "root_regret"):
            f = lambda xs, kk=k: float(np.mean([x[kk] for x in xs]))  # noqa: E731
            out[k] = f(rows); out[f"{k}_ci"] = B.cluster_ci(rows, cl, f, n_boot)
        for name, other in (("J_minus_ref", "J_ref"), ("J_minus_noctx", "J_noctx"), ("J_minus_ablind", "J_ablind")):
            f = diff("J", other); out[name] = f(rows); out[f"{name}_ci"] = B.cluster_ci(rows, cl, f, n_boot)
    return out


def criteria7(ev, held_ev=None):
    """Tests on evaluate7/summarize7 output; each is a difference of sums over sum J* and passes when the lower bound of
    its 95% cluster-bootstrap interval is above 0:
    (a) learned: J - J_ref (the model beats its own starting policy);
    (a2) uses the belief: J - J_noctx (it does better when it sees the opening);
    (c) adapts to answers: J - J_ablind (it does better than its own answer-blind version);
    (d) (a) and (c) pass on all records and also on the held-out subset.
    Descriptive only, no pass flag: rule = (J - J_rule) / sum J* and eta_adapt against the best fixed set."""
    def c(e):
        out = {}
        for k, key in (("a", "J_minus_ref"), ("a2", "J_minus_noctx"), ("c", "J_minus_ablind")):
            lo = e[f"{key}_ci"][0]; out[f"{k}_{key}"] = e[key]; out[f"{k}_ci"] = e[f"{key}_ci"]; out[f"{k}_pass"] = bool(lo == lo and lo > 0)
        out["descriptive"] = {"rule": e["a_eta_minus_rule"], "rule_ci": e["a_ci"], "eta_adapt": e["eta_adapt_J"], "eta_adapt_ci": e["eta_adapt_J_ci"]}
        return out
    out = {"all": c(ev)}
    if held_ev:
        out["held_out"] = c(held_ev)
        out["d_pass"] = all(out[s][f"{k}_pass"] for s in ("all", "held_out") for k in ("a", "c"))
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


@torch.no_grad()
def free_generation7(policy, recs, n, rng, max_new_tokens=48):
    """Greedy free generations of the base and the trained model for up to n records, at the root and, when the model's
    first choice is a question, after one answer to it drawn from the world. Returns (rows, summary); the summary gives
    per model the share containing "?", mean words, the share exactly equal (case-insensitive, stripped) to a question
    on that state's menu, and the share equal to the stop sentence. Exact equality only: no parser, no judge."""
    rows, menus = [], []
    for r in recs[:n]:
        hs = [()]; q = chooser(policy, r)(())
        if q is not None:
            pa = PLAN(r).gains(())[1][q]; hs.append(((q, int(rng.choice(len(pa), p=pa / pa.sum()))),))
        for h in hs:
            rows.append({"post": r["post"], "state": "after1" if h else "root", "hist": [list(x) for x in h],
                         "base": policy.generate(r, h, max_new_tokens, base=True), "trained": policy.generate(r, h, max_new_tokens)})
            menus.append({r["questions"][i]["text"].strip().lower() for i in B.menu(r, h)})
    norm = lambda t: t.strip().lower()  # noqa: E731
    summ = {}
    for kind in ("base", "trained"):
        ts = [x[kind] for x in rows]
        summ[kind] = {"n": len(ts), "share_question_mark": float(np.mean(["?" in t for t in ts])) if ts else float("nan"),
                      "mean_words": float(np.mean([len(t.split()) for t in ts])) if ts else float("nan"),
                      "share_menu_exact": float(np.mean([norm(t) in m for t, m in zip(ts, menus)])) if ts else float("nan"),
                      "share_stop_exact": float(np.mean([norm(t) == norm(STOP_TEXT) for t in ts])) if ts else float("nan")}
    return rows, summ
