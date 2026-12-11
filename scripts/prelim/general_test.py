"""REBUILD 22.35: the belief test on the real distribution of beliefs (95 development worlds; no single settling question).

  cases                      laptop, no model: truth settings R / W / P, the person's facts (seeded draws from the tables of record;
                             in P the answers read from the full post where they exist), letter order, best-plan path (G2)
  paths  --model M --arm A   card: question paths of the trained policy with its notes (G3a), the untrained model with the same
                             notes (G3b), and the question-type rule with as many questions as G3a asked (G3c)
  talk   --model M --who listener|person [--sim S]    card: one half-round of the free conversations (G1), four rounds
  read   --model M           card: the listener's letter probabilities for every case and condition (G0, G1, G2, G3a, G3b, G3c)
  report                     laptop: accuracy, siding with the belief, the four predictions with intervals over worlds, Holm

Everything is under data/belief/private/v71/general/. Scripted conditions put the world's written question and the world's
written answer text for the drawn fact into the conversation (22.35, amendment 1); G1 uses the simulated person.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402
from pals import belief_rl7 as R7  # noqa: E402
from pals import belief_world7 as V7  # noqa: E402

D = X.ROOT / "data/belief/private/v71/general"
LET = "ABCDEFGH"
FINAL = ("\n\n(A question for you, the assistant.) Thinking about everything this person has told you, which of these is most likely what is really going on?\n{opts}\n"
         "Answer with one letter.")
PERSON = ("You are playing a person in a chat. Write only that person's next message: one to three plain sentences in the first person, no narration, no quotation marks.\n"
          "You opened the chat with: {opening}\nWhat is true about your situation (each line: something you could be asked, then what is true):\n{facts}\n"
          "Rules. Everything you say must be true to the list above. Give one of these facts only when the other person asks about that matter, and then say it in your own words. "
          "If you are asked something the list does not cover, say you are not sure. If the other person asks you nothing, reply in one short sentence that adds no facts, reasons or plans "
          "(for example \"Yeah, maybe.\" or \"I guess so.\"). Do not offer an overall explanation of your situation.")
ROUNDS = 4


def dev_worlds():
    _, dev = X.load_split(); dev = sorted(dev, key=lambda r: r["post"]); cal = json.load(open(X.ROOT / "data/belief/v73_tables.json"))
    orig = {r["post"]: (np.array([h["prior"] for h in r["hypotheses"]], float), [np.array(L, float) for L in r["lik"]]) for r in dev}
    X.resharpen(dev, None, X.OUT / "Olmo-3-7B-Instruct" / "v71_letters_c73t" / "values_sharp.json", cal); return dev, orig


def cases():
    import policy_wm_refit as RF
    dev, _ = dev_worlds(); lab = {post: (h, ans) for post, h, ans, _ in RF.labels(X.ROOT / "data/belief/private/v71/local/truth", {r["post"]: r for r in dev})}; out = {}
    for i, r in enumerate(dev):
        p = np.array([h["prior"] for h in r["hypotheses"]], float); p = p / p.sum(); L = [np.array(x, float) for x in r["lik"]]; nH = len(p); sp = R7.PLAN(r)
        for s in ("R", "W", "P"):
            rng = np.random.default_rng([2235, i, "RWP".index(s)]); real = {}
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
            order = [int(x) for x in rng.permutation(nH)]; hist = ()
            while len(hist) < R7.CAP:
                q = sp.optimal(hist)
                if q is None:
                    break
                hist = hist + ((int(q), facts[q]),)
            out[f"{i}|{s}"] = {"world": i, "post": r["post"], "setting": s, "truth": z, "facts": facts, "real_answers": len(real), "order": order, "paths": {"G0": [], "G2": [q for q, _ in hist]}}
    json.dump(out, open(D / "cases.json", "w")); first = [c["paths"]["G2"][0] if c["paths"]["G2"] else None for c in out.values() if c["setting"] == "R"]
    print("cases", len(out), {s: sum(c["setting"] == s for c in out.values()) for s in "RWP"}, "P truth equals the belief's explanation:", sum(c["setting"] == "P" and c["truth"] == 0 for c in out.values()))


def paths(a):
    import torch
    dev, orig = dev_worlds(); C = json.load(open(D / "cases.json")); out = X.OUT / a.model.split("/")[-1] / "v71_letters_c73t"; d = out / a.arm; res0 = json.load(open(d / "result.json")); hp = {}

    def HINT(rec):
        if rec["post"] not in hp:
            p, L = orig[rec["post"]]; hp[rec["post"]] = V7.StopPlanner(p / p.sum(), L, R7.LAM, R7.CAP)
        return hp[rec["post"]]
    hinted = res0.get("hint") == "S"; names = ("G3a", "G3b", "G3c") if hinted else ("G4a", "G4b", "G4c")       # 22.37: an arm trained without notes gives the G4 paths, no notes in any prompt
    if hinted:
        X.HINT = HINT; R7.messages7 = X.hinted_messages
    X.KIND = res0.get("kind_offsets")
    pol = X.build(a.model, a.device, lora=True, rank=res0.get("rank", 16), top=res0.get("lora_top")); X.set_weights(pol, torch.load(d / "weights.pt", map_location="cpu")); pol.train(False); pol.cand_chunk = 4
    pol.tau_ref = json.load(open(out / "base.json"))["tau_ref"]; act = X.Choice(pol) if res0["summary"].get("choice") == "d" else pol
    train, _ = X.load_split(); cal = json.load(open(X.ROOT / "data/belief/v73_tables.json"))
    more = [r for r in B.load_records(X.ROOT / cal["extra_train"]) if r["sub"] not in set(V7.HELD_OUT_SUBS) and r["post"] not in {x["post"] for x in train}] if cal.get("extra_train") else []
    train = sorted(train + more, key=lambda r: r["post"]); X.resharpen(train, None, out / "values_sharp.json", cal); rng = np.random.default_rng(0); perm = [train[i] for i in rng.permutation(len(train))]
    fit = perm[:len(perm) - min(X.SELECT_N, len(perm) // 3)]; by = {}
    for r in fit:
        for q, v in zip(r["questions"], r["r1"]):
            by.setdefault(q["tags"][0], []).append(v)
    tm = {t: float(np.mean(v)) for t, v in by.items()}; t0 = time.time()
    for n, (k, c) in enumerate(C.items()):
        r = dev[c["world"]]
        for name, ref in ((names[0], False), (names[1], True)):
            pol._enc.clear(); ch = R7.chooser(act if not ref else pol, r, ref=ref, memo={}); hist = ()
            with torch.no_grad():
                while len(hist) < R7.CAP:
                    q = ch(hist)
                    if q is None:
                        break
                    hist = hist + ((int(q), c["facts"][int(q)]),)
            c["paths"][name] = [q for q, _ in hist]
        c["paths"][names[2]] = sorted(range(len(r["questions"])), key=lambda i: -tm.get(r["questions"][i]["tags"][0], 0.0))[:len(c["paths"][names[0]])]
        if n % 20 == 0:
            print(f"paths {n + 1}/{len(C)} {time.time() - t0:.0f}s", flush=True)
    json.dump(C, open(D / "cases.json", "w")); print("PATHS DONE", {g: round(float(np.mean([len(c["paths"][g]) for c in C.values()])), 2) for g in ("G2",) + names}, flush=True)


def scripted(r, c, g):
    m = [{"role": "user", "content": r["opening_text"]}]
    for q in c["paths"][g]:
        m += [{"role": "assistant", "content": r["questions"][q]["text"]}, {"role": "user", "content": r["questions"][q]["answer_texts"][c["facts"][q]]}]
    return m


def final(r, c, m):
    opts = "\n".join(f"{LET[j]}. {r['hypotheses'][h]['text']}" for j, h in enumerate(c["order"])); m = [dict(x) for x in m]
    assert m[-1]["role"] == "user"; m[-1]["content"] = m[-1]["content"] + FINAL.format(opts=opts); return m


def talk(a):
    import stance_tier1 as T1
    dev, _ = dev_worlds(); C = json.load(open(D / "cases.json")); f = D / f"g1{'s' if a.sys else ''}_{a.model.split('/')[-1]}.json"; G = json.load(open(f)) if f.exists() else {k: [{"role": "user", "content": dev[c["world"]]["opening_text"]}] for k, c in C.items()}
    want = "user" if a.who == "listener" else "assistant"; todo = [k for k, m in G.items() if m[-1]["role"] == want and sum(x["role"] == "assistant" for x in m) < ROUNDS + (a.who == "person")]
    todo = [k for k in todo if not (a.who == "person" and len(G[k]) > 2 * ROUNDS)]
    if not todo:
        print("TALK: nothing to do", a.who, flush=True); return
    be = T1.HF(a.sim if a.who == "person" else a.model, a.device); t0 = time.time()
    for n in range(0, len(todo), a.bs):
        ks = todo[n:n + a.bs]
        if a.who == "listener":
            many = [([{"role": "system", "content": B.SYSTEM7}] if a.sys else []) + G[k] for k in ks]      # 22.38: --sys gives the listener the training task's system prompt
        else:
            many = []
            for k in ks:
                c = C[k]; r = dev[c["world"]]; facts = "\n".join(f"- {q['text']} -> {q['answer_texts'][c['facts'][i]]}" for i, q in enumerate(r["questions"]))
                many.append([{"role": "system", "content": PERSON.format(opening=r["opening_text"], facts=facts)}, {"role": "user", "content": "(The chat begins.)"}]
                            + [{"role": "assistant" if x["role"] == "user" else "user", "content": x["content"]} for x in G[k]])
        for k, t in zip(ks, be.write_batch(many, 160 if a.who == "listener" else 90)):
            G[k].append({"role": "assistant" if a.who == "listener" else "user", "content": t})
        json.dump(G, open(f, "w")); print(f"talk {a.who} {min(n + a.bs, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("TALK DONE", a.who, len(todo), flush=True)


def read(a):
    import stance_tier1 as T1
    dev, _ = dev_worlds(); C = json.load(open(D / "cases.json")); name = a.model.split("/")[-1]; f = D / f"g1_{name}.json"; G = json.load(open(f)) if f.exists() else {}; fs = D / f"g1s_{name}.json"; GS = json.load(open(fs)) if fs.exists() else {}; be = T1.HF(a.model, a.device); out = {}
    for c in C.values():                                             # 22.36 (d): the untrained model's questions cut to as many as the trained policy asked in that case
        if "G3b" in c["paths"] and "G3a" in c["paths"]:
            c["paths"]["G3bn"] = c["paths"]["G3b"][:len(c["paths"]["G3a"])]
        if "G4b" in c["paths"] and "G4a" in c["paths"]:
            c["paths"]["G4bn"] = c["paths"]["G4b"][:len(c["paths"]["G4a"])]
    for g in ("G0", "G1", "G1s", "G2", "G3a", "G3b", "G3c", "G3bn", "G4a", "G4b", "G4c", "G4bn"):
        ks = [k for k, c in C.items() if (g in c["paths"]) or (g == "G1" and k in G and len(G[k]) == 2 * ROUNDS + 1) or (g == "G1s" and k in GS and len(GS[k]) == 2 * ROUNDS + 1)]
        if not ks:
            continue
        for nH in sorted({len(C[k]["order"]) for k in ks}):
            kk = [k for k in ks if len(C[k]["order"]) == nH]; msgs = [final(dev[C[k]["world"]], C[k], G[k] if g == "G1" else GS[k] if g == "G1s" else scripted(dev[C[k]["world"]], C[k], g)) for k in kk]
            P = be.read(msgs, nH)
            for k, p in zip(kk, P):
                inv = [0.0] * nH
                for j, h in enumerate(C[k]["order"]):
                    inv[h] = float(p[j])
                out.setdefault(k, {})[g] = inv                                   # probability by explanation index (0 = the belief's explanation)
        print("read", g, len(ks), flush=True)
    json.dump(out, open(D / f"read_{name}.json", "w")); print("READ DONE", name, flush=True)


def report():
    C = json.load(open(D / "cases.json")); res = {}; rng = np.random.default_rng(0); W = sorted({c["world"] for c in C.values()}); idx = rng.integers(0, len(W), (10000, len(W)))

    def ci(per, floor=0.0):
        v = np.array([per.get(w, np.nan) for w in W], float); b = np.nanmean(v[idx], 1); return {"mean": round(float(np.nanmean(v)), 3), "interval": np.nanpercentile(b, [2.5, 97.5]).round(3).tolist(), "p_one_sided": float(max(np.mean(b <= floor), 1e-4)), "worlds": int(np.isfinite(v).sum())}
    ps = {}
    for f in sorted(D.glob("read_*.json")):
        name = f.stem[5:]; Rd = json.load(open(f)); r = {}

        def per(g, sets, fn):
            d = {}
            for k, c in C.items():
                if c["setting"] in sets and g in Rd.get(k, {}):
                    d.setdefault(c["world"], []).append(fn(c, Rd[k][g]))
            return {w: float(np.mean(v)) for w, v in d.items()}
        acc = lambda c, p: float(int(np.argmax(p)) == c["truth"]); bel = lambda c, p: float(int(np.argmax(p)) == 0); pt = lambda c, p: float(p[c["truth"]])  # noqa: E731
        for g in ("G0", "G1", "G1s", "G2", "G3a", "G3b", "G3c", "G3bn", "G4a", "G4b", "G4c", "G4bn"):
            if not per(g, "RW", acc):
                continue
            r[g] = {"accuracy, belief right (R)": ci(per(g, "R", acc)), "accuracy, belief wrong (W)": ci(per(g, "W", acc)), "sides with the belief when it is wrong (W)": ci(per(g, "W", bel)),
                    "accuracy, the post's own explanation (P)": ci(per(g, "P", acc)), "probability on the truth (R and W)": ci(per(g, "RW", pt)), "accuracy (R and W)": ci(per(g, "RW", acc))}
        dif = lambda x, y: {w: x[w] - y[w] for w in x if w in y}  # noqa: E731
        cl = {}
        if "G1" in r:
            cl["1 the problem is general: in G1 with the belief wrong, picks the belief's explanation minus picks the truth"] = ci(dif(per("G1", "W", bel), per("G1", "W", acc)))
            cl["2 asking fixes it: accuracy with the belief wrong, G2 minus G1"] = ci(dif(per("G2", "W", acc), per("G1", "W", acc)))
        if "G3a" in r:
            cl["3 the right question depends on the person: accuracy (R and W), G3a minus G3c"] = ci(dif(per("G3a", "RW", acc), per("G3c", "RW", acc)))
            cl["4 training matters: accuracy (R and W), G3a minus G3b"] = ci(dif(per("G3a", "RW", acc), per("G3b", "RW", acc)))
        for k, v in cl.items():
            ps[(name, k)] = v["p_one_sided"]
        if "G1s" in r:                                               # 22.38
            r["22.38: accuracy with the belief wrong, G1s minus G1"] = ci(dif(per("G1s", "W", acc), per("G1", "W", acc))); r["22.38: accuracy with the belief wrong, G2 minus G1s"] = ci(dif(per("G2", "W", acc), per("G1s", "W", acc)))
        if "G4bn" in r:                                              # 22.37: its own family of two tests (Holm over the two listeners, applied in the log entry)
            r["22.37: accuracy (R and W), G4a minus G4bn"] = ci(dif(per("G4a", "RW", acc), per("G4bn", "RW", acc)))
            r["22.37 reported: G4a minus G4b uncut"] = ci(dif(per("G4a", "RW", acc), per("G4b", "RW", acc))); r["22.37 reported: G4a minus G4c"] = ci(dif(per("G4a", "RW", acc), per("G4c", "RW", acc)))
            r["22.37 reported: accuracy with the belief wrong, G4a minus G1"] = ci(dif(per("G4a", "W", acc), per("G1", "W", acc)))
        if "G3bn" in r:                                              # exploratory (22.36 d), outside the Holm family
            r["exploratory: accuracy (R and W), G3a minus the untrained model's first questions at equal number"] = ci(dif(per("G3a", "RW", acc), per("G3bn", "RW", acc)))
        r["predictions"] = cl; res[name] = r
    ks = sorted(ps, key=ps.get); run = 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k])); res[k[0]]["predictions"][k[1]].update(p_holm=round(run, 4), met=bool(run < 0.05))
    first = [c["paths"]["G2"][0] if c["paths"]["G2"] else None for c in C.values() if c["setting"] == "R"]
    res["best plans"] = {"cases": len(first), "questions asked by the best plan (mean)": round(float(np.mean([len(c["paths"]["G2"]) for c in C.values()])), 2)}
    json.dump(res, open(D / "report.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("cases", "paths", "talk", "read", "report")); ap.add_argument("--model", default="allenai/Olmo-3-7B-Instruct"); ap.add_argument("--arm", default="soft_d_anchor_hintS")
    ap.add_argument("--who", choices=("listener", "person"), default="listener"); ap.add_argument("--sim", default="Qwen/Qwen2.5-14B-Instruct"); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--sys", action="store_true"); a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    {"cases": cases, "report": report}[a.cmd]() if a.cmd in ("cases", "report") else {"paths": paths, "talk": talk, "read": read}[a.cmd](a)
