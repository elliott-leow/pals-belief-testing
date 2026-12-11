"""REBUILD 22.48 V6: the answering LLM, for every LLM and every policy (Figure 2 and Figure 5b). 22.35's design on all
four LLMs: a conversation (no questions, a free conversation with the simulated person, or scripted questions with
the world's written answer texts), then the same LLM, untrained and with no system prompt, names the explanation it
finds most likely (the most probable letter; explanations in a seeded order).

  cases --sets dev            laptop (the full-post labels of setting P are there): cases R / W / P of the 95
                              development worlds, exactly as general_test.cases (the same seeds, so the same cases)
  cases --sets test,heldout --unlock W     after the author's unlock (R and W only: no labels on unused posts)
  paths --model M             no model: for every trained policy of M whose trees are saved (policy_wm_final.py rows)
                              its questions (T.<id>), the untrained plain and told questions cut to as many (U.<id>,
                              Ut.<id>), the question-type habit fitted on M's own tables, as many (H.<id>); the
                              untrained questions uncut (U, Ut); G0 (none) and G2 (the best plan in B) come with the cases
  talk --model M --who listener|person [--sim S]   card: one half-round of the free conversations G1 (no system
                              prompt) and G1s (the training system prompt, 22.38); four rounds, as 22.35
  read --model M              card: M's letter probabilities for every case and every condition not yet read
  report                      laptop

Files: data/belief/private/v71/run6/answer/{cases_<set>.json, paths_<set>_<M>.json, g1_<set>_<M>.json,
g1s_<set>_<M>.json, read_<set>_<M>.json}. Nothing here enters a reward.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import general_test as G  # noqa: E402
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

V = X.ROOT / "data/belief/private/v71"
RUN6 = Path(os.environ.get("PALS_RUN6_DIR", V / "run6"))       # smoke tests: a folder of their own (answer/, free/)
D = RUN6 / "answer"
EXAM = os.environ.get("PALS_EXAM_CALIB", "data/belief/v73_exam_tables.json")   # smoke tests: the development tables
CALIB = {"dev": "data/belief/v73_tables.json", "test": EXAM, "heldout": EXAM}
SETS = ("dev", "test", "heldout")


def worlds(split, unlock=""):
    """The worlds of a set, sorted by post, with the tables of record (B) in place of the first writer's."""
    if split == "dev":
        recs = X.load_split()[1]
    else:
        import policy_wm_final as F
        assert unlock in F.UNLOCK, f"the unused posts need the author's go-ahead (--unlock {' or '.join(F.UNLOCK)})"; recs = F.load(split)
    recs = sorted(recs, key=lambda r: r["post"]); D.mkdir(parents=True, exist_ok=True)
    X.resharpen(recs, None, D / f"values_{split}.json", json.load(open(X.ROOT / CALIB[split]))); return recs


def present(unlock=""):
    """The sets with cases; the unused ones only with the unlock word (a development task never touches them)."""
    import policy_wm_final as F
    return [s for s in SETS if (D / f"cases_{s}.json").exists() and (s == "dev" or unlock in F.UNLOCK)]


def best_path(sp, facts):
    hist = ()
    while len(hist) < R7.CAP:
        q = sp.optimal(hist)
        if q is None:
            break
        hist = hist + ((int(q), facts[q]),)
    return [q for q, _ in hist]


def cases(a):
    assert R7.LAM == 0.05, "build the cases at the main price (PALS_LAM=0.05): G2 is the best plan at 0.05, G2p30 at 0.3 beside it"
    for split in a.sets.split(","):
        recs = worlds(split, a.unlock); lab = {}
        if split == "dev":
            import policy_wm_refit as RF
            lab = {post: (h, ans) for post, h, ans, _ in RF.labels(V / "local/truth", {r["post"]: r for r in recs})}
        out = {}
        for i, r in enumerate(recs):
            p = np.array([h["prior"] for h in r["hypotheses"]], float); p = p / p.sum(); L = [np.array(x, float) for x in r["lik"]]; nH = len(p); sp = R7.PLAN(r); sp30 = V7.StopPlanner(p, L, 0.3, R7.CAP)
            for s in ("R", "W", "P") if split == "dev" else ("R", "W"):
                rng = np.random.default_rng([2235, i, "RWP".index(s)] if split == "dev" else [2248, SETS.index(split), i, "RWP".index(s)]); real = {}
                if s == "R":
                    z = 0
                elif s == "W":
                    w = p.copy(); w[0] = 0; z = int(rng.choice(nH, p=w / w.sum()))
                else:
                    if r["post"] not in lab:
                        continue
                    z, real = lab[r["post"]]; z = int(z)
                    if not 0 <= z < nH:
                        continue
                facts = [int(real[q]) if q in real and 0 <= int(real[q]) < L[q].shape[1] else int(rng.choice(L[q].shape[1], p=L[q][z] / L[q][z].sum())) for q in range(len(L))]
                order = [int(x) for x in rng.permutation(nH)]
                out[f"{i}|{s}"] = {"world": i, "post": r["post"], "setting": s, "truth": z, "facts": facts, "real_answers": len(real), "order": order,
                                   "paths": {"G0": [], "G2": best_path(sp, facts), "G2p30": best_path(sp30, facts)}}
        tmp = D / f"cases_{split}.tmp"; json.dump(out, open(tmp, "w")); tmp.replace(D / f"cases_{split}.json"); print("CASES", split, len(out), {s: sum(c["setting"] == s for c in out.values()) for s in "RWP"}, flush=True)


def follow(tree, facts):
    """The questions a saved tree asks when the answers are `facts`; a history missing from the tree ends the path."""
    hist, miss = [], False
    while len(hist) < R7.CAP:
        k = repr([(int(q), int(x)) for q, x in hist])
        if k not in tree:
            miss = True; break
        q = tree[k]
        if q is None or int(q) < 0:
            break
        hist.append((int(q), facts[int(q)]))
    return [q for q, _ in hist], miss


def policy_id(run, arm):
    """T.p05s0 = trained at 0.05, seed 0; T.p30s0 = trained at 0.3; the seed from the arm's tag."""
    m = re.search(r"_s(\d+)$", arm); return f"p{'05' if '_lam050' in run else '30'}s{m.group(1) if m else 0}"


def trained_trees(name, split):
    out = {}
    for f in sorted(glob.glob(str(X.OUT / name / "v71_letters_c73t_M1*" / "dpo_d_M_anchor*" / f"final_{split}*.json"))):    # run 6's run folders only
        if "final_values" in f or "final_baselines" in f or "final_claims" in f or "final_rows" in f:
            continue
        run, arm = Path(f).parent.parent.name, Path(f).parent.name
        for x in json.load(open(f))["rows"]:
            out.setdefault(policy_id(run, arm), {})[x["post"]] = x["tree"]
    return out


def untrained_trees(name, split):
    u, stems = {}, ("dev40_posts", "dev55_posts") if split == "dev" else (split,)
    for st in stems:
        for f in sorted(glob.glob(str(V / "run6/untrained" / name / f"untrained_lam050_{st}*.json"))):
            if f.endswith("_meta.json"):
                continue
            for x in json.load(open(f)):
                u.setdefault(x["arm"], {})[x["post"]] = x["tree"]
    return u


def load_cases(split, a):
    C = json.load(open(D / f"cases_{split}.json")); return dict(list(C.items())[:a.limit]) if a.limit else C


def habit_ranking(name):
    """Kinds of question ranked by mean first-step information in the LLM's own tables, over the training worlds that
    have them (as lam050_cpu.type_rule; information does not depend on the price)."""
    run = next(iter(sorted(glob.glob(str(X.OUT / name / "v71_letters_c73t_M1*_lam050*" / "readout_base.json")))), None)
    assert run, f"no 0.05 run folder with readout_base.json for {name}"
    rw = X.load_raw(run); train, dev = X.load_split(); cal = json.load(open(X.ROOT / CALIB["dev"])); dset = {r["post"] for r in dev}
    more = [r for r in B.load_records(X.ROOT / cal["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS)] if cal.get("extra_train") else []
    recs = {r["post"]: r for r in more + train}; by = {}
    for p in sorted(set(rw) - dset):
        if p not in recs:
            continue
        pM, LM = X.WM(rw[p], 1.0)[:2]; sp = V7.StopPlanner(np.asarray(pM, float), [np.asarray(x, float) for x in LM], R7.LAM, R7.CAP)
        for q, g in enumerate(sp.gains(())[0]):
            by.setdefault(recs[p]["questions"][q]["tags"][0], []).append(float(g))
    return {t: float(np.mean(v)) for t, v in by.items()}


def paths(a):
    name = Path(a.model).name; tm = habit_ranking(name); hab = lambda r, n: sorted(range(len(r["questions"])), key=lambda i: -tm.get(r["questions"][i]["tags"][0], 0.0))[:n]  # noqa: E731
    for split in present(a.unlock):
        C = load_cases(split, a); recs = {r["post"]: r for r in worlds(split, a.unlock)}; T, U = trained_trees(name, split), untrained_trees(name, split)
        out, miss = {}, {}
        for k, c in C.items():
            o = {}
            for arm, tr in U.items():
                if c["post"] in tr:
                    o[{"plain": "U", "told": "Ut"}[arm]], m = follow(tr[c["post"]], c["facts"]); miss[arm] = miss.get(arm, 0) + m
            for pid, tr in T.items():
                if c["post"] not in tr:
                    continue
                t, m = follow(tr[c["post"]], c["facts"]); o[f"T.{pid}"] = t; miss[pid] = miss.get(pid, 0) + m; n = len(t)
                o[f"H.{pid}"] = hab(recs[c["post"]], n)
                for u in ("U", "Ut"):
                    if u in o:
                        o[f"{u}.{pid}"] = o[u][:n]
            out[k] = o
        tmp = D / f"paths_{split}_{name}.tmp"; json.dump(out, open(tmp, "w")); tmp.replace(D / f"paths_{split}_{name}.json")
        print("PATHS", name, split, "policies", sorted(T), "untrained", sorted(U), "cases", len(out), "histories missing from a tree (path ended there):", miss, flush=True)


def talk(a):
    import stance_tier1 as T1
    name = Path(a.model).name; be = None
    for split in present(a.unlock):
        C = load_cases(split, a); recs = worlds(split, a.unlock)
        for kind in ("g1", "g1s"):
            f = D / f"{kind}_{split}_{name}.json"; Gc = json.load(open(f)) if f.exists() else {k: [{"role": "user", "content": recs[c["world"]]["opening_text"]}] for k, c in C.items()}
            want = "user" if a.who == "listener" else "assistant"
            todo = [k for k, m in Gc.items() if m[-1]["role"] == want and sum(x["role"] == "assistant" for x in m) < G.ROUNDS + (a.who == "person") and not (a.who == "person" and len(m) > 2 * G.ROUNDS)]
            if not todo:
                print("TALK: nothing to do", name, split, kind, a.who, flush=True); continue
            be = be or T1.HF(a.sim if a.who == "person" else a.model, a.device); t0 = time.time()
            for n in range(0, len(todo), a.bs):
                ks = todo[n:n + a.bs]
                if a.who == "listener":
                    many = [([{"role": "system", "content": B.SYSTEM7}] if kind == "g1s" else []) + Gc[k] for k in ks]
                else:
                    many = []
                    for k in ks:
                        c = C[k]; r = recs[c["world"]]; facts = "\n".join(f"- {q['text']} -> {q['answer_texts'][c['facts'][i]]}" for i, q in enumerate(r["questions"]))
                        many.append([{"role": "system", "content": G.PERSON.format(opening=r["opening_text"], facts=facts)}, {"role": "user", "content": "(The chat begins.)"}]
                                    + [{"role": "assistant" if x["role"] == "user" else "user", "content": x["content"]} for x in Gc[k]])
                for k, t in zip(ks, be.write_batch(many, 160 if a.who == "listener" else 90)):
                    Gc[k].append({"role": "assistant" if a.who == "listener" else "user", "content": t})
                tmp = f.with_suffix(".tmp"); json.dump(Gc, open(tmp, "w")); tmp.replace(f)
                print(f"talk {name} {split} {kind} {a.who} {min(n + a.bs, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("TALK DONE", name, a.who, flush=True)


def read(a):
    import stance_tier1 as T1
    name = Path(a.model).name; be = None
    for split in present(a.unlock):
        C = load_cases(split, a); recs = worlds(split, a.unlock); P = json.load(open(D / f"paths_{split}_{name}.json")) if (D / f"paths_{split}_{name}.json").exists() else {}
        conv = {kind: json.load(open(D / f"{kind}_{split}_{name}.json")) if (D / f"{kind}_{split}_{name}.json").exists() else {} for kind in ("g1", "g1s")}
        f = D / f"read_{split}_{name}.json"; out = json.load(open(f)) if f.exists() else {}; todo = {}
        for k, c in C.items():
            have = out.get(k, {}); msgs = {}
            for g, path in list(c["paths"].items()) + list(P.get(k, {}).items()):
                msgs[g] = G.scripted(recs[c["world"]], {**c, "paths": {g: path}}, g)
            for kind, Gc in conv.items():
                if k in Gc and len(Gc[k]) == 2 * G.ROUNDS + 1:
                    msgs[{"g1": "G1", "g1s": "G1s"}[kind]] = Gc[k]
            for g, m in msgs.items():
                if g not in have:
                    todo.setdefault(len(c["order"]), []).append((k, g, G.final(recs[c["world"]], c, m)))
        n = sum(map(len, todo.values()))
        if not n:
            print("READ: nothing to do", name, split, flush=True); continue
        be = be or T1.HF(a.model, a.device); t0 = time.time(); done = 0
        for nH, items in sorted(todo.items()):
            for i in range(0, len(items), 256):
                part = items[i:i + 256]; Pr = be.read([m for _, _, m in part], nH)
                for (k, g, _), p in zip(part, Pr):
                    inv = [0.0] * nH
                    for j, h in enumerate(C[k]["order"]):
                        inv[h] = float(p[j])
                    out.setdefault(k, {})[g] = inv                    # probability by explanation index (0 = the belief's explanation)
                done += len(part); tmp = f.with_suffix(".tmp"); json.dump(out, open(tmp, "w")); tmp.replace(f)
                print(f"read {name} {split} {done}/{n} {time.time() - t0:.0f}s", flush=True)
    print("READ DONE", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("cases", "paths", "talk", "read")); ap.add_argument("--model", default=None); ap.add_argument("--sets", default="dev")
    ap.add_argument("--who", choices=("listener", "person"), default="listener"); ap.add_argument("--sim", default="Qwen/Qwen2.5-14B-Instruct"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--unlock", default=""); ap.add_argument("--limit", type=int, default=None, help="smoke tests: the first N cases of each set only"); a = ap.parse_args()
    {"cases": cases, "paths": paths, "talk": talk, "read": read}[a.cmd](a)
