"""Frozen language-model features fitted to convergence: does a plain regression on a small frozen LM's representation of
(opening sentence, question) predict the writer's question values on new worlds, and does it grow with more worlds?
Qwen2.5-0.5B on the laptop; the question is read in the same chat layout the policy uses (opening as user, question as
assistant). Static policy: 2 best predicted questions. Training and development worlds only."""
import sys, warnings
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

ROOT = Path("/Users/elliottleow/Projects/social_acc_test")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/prelim"))
import policy_wm_exp as X  # noqa: E402
from pals import belief_world7 as V7, belief_rl7 as R7  # noqa: E402
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = Path(__file__).with_name("diag3_feats.npz"); train, dev = X.load_split("v71"); recs = train + dev
if not OUT.exists():
    name = "Qwen/Qwen2.5-0.5B-Instruct"; tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("mps"); m.train(False)
    F = {}
    with torch.no_grad():
        for i, r in enumerate(recs):
            pre = tok.apply_chat_template(R7.messages7(r, ()), add_generation_prompt=True, tokenize=False); rows = []
            for q in r["questions"]:
                ids = tok(pre + q["text"], return_tensors="pt", add_special_tokens=False).to("mps"); nq = len(tok(q["text"], add_special_tokens=False).input_ids)
                hs = m(**ids, output_hidden_states=True).hidden_states
                rows.append(np.concatenate([hs[l][0, -nq:].mean(0).float().cpu().numpy() for l in (12, 18, 24)]))
            F[r["post"]] = np.array(rows); torch.mps.empty_cache()
            if i % 40 == 0:
                print("features", i, len(recs), flush=True)
    np.savez(OUT, **F)
F = dict(np.load(OUT)); SP = {r["post"]: V7.StopPlanner(*X.W_of(r), R7.LAM, R7.CAP) for r in recs}
A0 = np.vstack([F[r["post"]] for r in train]); mu, sd = A0.mean(0), A0.std(0) + 1e-6
Z = {k: (v - mu) / sd for k, v in F.items()}; T = {r["post"]: np.array([[float(q["tags"][0] == t) for t in V7.TYPES] for q in r["questions"]]) for r in recs}


def J_static(r, seq):
    seq = list(seq); return SP[r["post"]].run(lambda h: seq[len(h)] if len(h) < len(seq) else None)[0]


star = np.mean([r["stop_values"]["J_star"] for r in dev]); rng = np.random.default_rng(0)
print(f"{'features':16s} {'n_train':>7s} {'alpha':>7s} {'trainJ':>7s} {'devJ':>7s} {'share':>6s} {'rho':>5s} {'top1':>5s}")
for kind in ("lm", "lm+type"):
    feat = (lambda r: Z[r["post"]]) if kind == "lm" else (lambda r: np.column_stack([Z[r["post"]], 30 * T[r["post"]]]))
    for n in (23, 45, 91, 182):
        res = []
        for _ in range(1 if n == 182 else 5):
            tr = train if n == 182 else [train[i] for i in rng.choice(len(train), n, replace=False)]
            folds = [set(f.tolist()) for f in np.array_split(rng.permutation(len(tr)), 5)]; best = None      # alpha by leave-worlds-out on the training subset
            for alpha in (300.0, 1000.0, 3000.0, 10000.0, 30000.0):
                sc = []
                for f in folds:
                    a = [tr[i] for i in range(len(tr)) if i not in f]; b = [tr[i] for i in f]
                    mdl = Ridge(alpha=alpha).fit(np.vstack([feat(r) for r in a]), np.concatenate([r["r1"] for r in a]))
                    sc.append(np.mean([J_static(r, np.argsort(-mdl.predict(feat(r)))[:2]) for r in b]))
                if best is None or np.mean(sc) > best[0]:
                    best = (np.mean(sc), alpha)
            mdl = Ridge(alpha=best[1]).fit(np.vstack([feat(r) for r in tr]), np.concatenate([r["r1"] for r in tr]))
            P = {r["post"]: mdl.predict(feat(r)) for r in tr + dev}
            res.append((best[1], np.mean([J_static(r, np.argsort(-P[r["post"]])[:2]) for r in tr]), np.mean([J_static(r, np.argsort(-P[r["post"]])[:2]) for r in dev]),
                        np.mean([spearmanr(P[r["post"]], r["r1"]).statistic for r in dev]), np.mean([int(np.argmax(P[r["post"]])) == int(np.argmax(r["r1"])) for r in dev])))
        m_ = np.mean(res, 0); print(f"{kind:16s} {n:7d} {np.median([x[0] for x in res]):7.0f} {m_[1]:7.3f} {m_[2]:7.3f} {m_[2] / star:6.3f} {m_[3]:5.2f} {m_[4]:5.2f}", flush=True)
