"""REBUILD 22.54c with 22.54d: free generation of the trained policy (exploratory, development tasks only, no test).

  card --model M [--sim S] [--listeners L1,L2] [--talk-policies untrained,p05s0]   one card, everything in order; every
        step skips what is already on disk, so the job can be run again after a stop.
     1. replies (V7b): the opening alone with the asking prompt of the training task (pals.belief_rl.SYSTEM7), greedy,
        at most 400 new tokens, the untrained LLM (adapter off) and every saved adapter of run 6. free_reply.py (V7)
        does the same with "You are a helpful assistant."                       -> reply_dev_<policy>.json
     2. talk (G1t, G1st): 22.35's free conversation, four rounds, on the 275 development cases of run 6
        (answer/cases_dev.json, the same cases as 22.35); the questioner writes at most 160 new tokens and the simulated
        person (Qwen 2.5 14B, general_test.PERSON) at most 90, greedy. Questioner: the untrained LLM or a trained
        adapter, with no system prompt (g1) or the asking prompt (g1s). Untrained and trained run on the same card,
        through the same code, in the same batches.                             -> talk_dev_<g1|g1s>_<policy>.json
     3. read: each listener (untrained, no system prompt) gives its letter probabilities after each finished
        conversation (general_test.final); the stored run-5 conversations of the untrained LLM (22.35 G1, 22.38 G1s)
        are read as well, as a check of the regenerated ones.                  -> read_dev_<listener>.json
  report     laptop, no model: counts by code, listener accuracy, trained minus untrained paired by case, intervals over
             the 95 tasks (bootstrap, 10,000 draws, seed 0)                    -> report.json

Files: data/belief/private/v71/run6/freegen/ (PALS_RUN6_DIR moves run6/ for smoke tests). Nothing here enters a reward
or training. --limit N: smoke tests only (the first N cases and tasks).
"""
import argparse
import gc
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_test as A  # noqa: E402
import general_test as G  # noqa: E402
import policy_wm_exp as X  # noqa: E402

from pals import belief_rl as B  # noqa: E402

OUT = A.RUN6 / "freegen"
KINDS = ("g1", "g1s")
STORED = {"g1_stored": G.D / "g1_Olmo-3-7B-Instruct.json", "g1s_stored": G.D / "g1s_Olmo-3-7B-Instruct.json"}   # run 5 (22.35, 22.38)
NOT_SURE = re.compile(r"not sure|don.?t know|do not know|no idea|hard to say", re.I)


def count(t):
    return {"asks": "?" in t, "question_sentences": len(re.findall(r"[^.!?\n]*\?", t)), "words": len(t.split())}


def adapters(name):
    """Every saved adapter of run 6 for this LLM, by policy id (as free_reply.py)."""
    return {A.policy_id(Path(w).parent.parent.name, Path(w).parent.name): Path(w).parent
            for w in sorted(glob.glob(str(X.OUT / name / "v71_letters_c73t_M1*" / "dpo_d_M_anchor*" / "result.json")))}


def cuda_gc():
    """Give back the memory of models the caller has already dropped."""
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Questioner:
    """The LLM with a LoRA adapter slot: 'untrained' runs with the adapter off, a policy id loads that adapter's weights."""

    def __init__(self, model, device, ads):
        import torch
        self.torch = torch; self.ads = ads; res = [json.load(open(d / "result.json")) for d in ads.values()]
        shape = {(r.get("rank", 16), json.dumps(r.get("lora_top"))) for r in res}
        assert len(shape) <= 1, f"the adapters differ in rank or layers: {shape}"
        r0 = res[0] if res else {}
        self.pol = X.build(model, device, lora=True, rank=r0.get("rank", 16), top=r0.get("lora_top")); self.pol.train(False); self.tok = self.pol.tok; self.on = None

    def use(self, pid):
        if pid != "untrained" and pid != self.on:
            X.set_weights(self.pol, self.torch.load(self.ads[pid] / "weights.pt", map_location="cpu")); self.on = pid; print("adapter loaded:", pid, self.ads[pid], flush=True)
        self.pid = pid; return self

    def write_batch(self, many, n):
        """As stance_tier1.HF.write_batch (left-padded, greedy, each reply cut at its own end marker)."""
        torch = self.torch; pre = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True) for m in many]
        pre = [list(p if isinstance(p, list) else p["input_ids"]) for p in pre]; L = max(map(len, pre))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in pre], device=self.pol.device); att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in pre], device=self.pol.device)
        with torch.no_grad():
            if self.pid == "untrained":
                with self.pol.model.disable_adapter():
                    out = self.pol.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n, do_sample=False, pad_token_id=pad)
            else:
                out = self.pol.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=n, do_sample=False, pad_token_id=pad)
        return [self.tok.decode(o[L:], skip_special_tokens=True).strip() for o in out]


def save(f, obj):
    tmp = f.with_suffix(".tmp"); json.dump(obj, open(tmp, "w"), indent=1); tmp.replace(f)


def replies(a, q, recs):
    many = [[{"role": "system", "content": B.SYSTEM7}, {"role": "user", "content": r["opening_text"]}] for r in recs]
    for pid in ["untrained"] + sorted(q.ads):
        f = OUT / f"reply_dev_{pid}.json"
        if f.exists():
            continue
        q.use(pid); t0 = time.time(); rows = []
        for i in range(0, len(many), a.bs):
            rows += [{"post": r["post"], "reply": t, **count(t)} for r, t in zip(recs[i:i + a.bs], q.write_batch(many[i:i + a.bs], a.max_new))]
        save(f, {"model": a.model, "policy": pid, "adapter": str(q.ads.get(pid, "")), "system": B.SYSTEM7, "max_new": a.max_new, "rows": rows})
        print(f"REPLY {pid}: asks in {sum(x['asks'] for x in rows)} of {len(rows)} replies, {time.time() - t0:.0f}s", flush=True)


def talk_files(pols):
    return {(kind, pid): OUT / f"talk_dev_{kind}_{pid}.json" for pid in pols for kind in KINDS}


def talk(a, q, recs, C, pols):
    """Four rounds; in each round every questioner writes, then the simulated person answers every conversation."""
    import stance_tier1 as T1
    F = talk_files(pols); conv = {key: json.load(open(f)) if f.exists() else {k: [{"role": "user", "content": recs[c["world"]]["opening_text"]}] for k, c in C.items()} for key, f in F.items()}
    person = None
    for rnd in range(1, G.ROUNDS + 1):
        for pid in pols:
            for kind in KINDS:
                Gc = conv[(kind, pid)]; todo = [k for k, m in Gc.items() if m[-1]["role"] == "user" and sum(x["role"] == "assistant" for x in m) < rnd]
                if not todo:
                    continue
                q.use(pid); t0 = time.time()
                for n in range(0, len(todo), a.bs):
                    ks = todo[n:n + a.bs]; many = [([{"role": "system", "content": B.SYSTEM7}] if kind == "g1s" else []) + Gc[k] for k in ks]
                    for k, t in zip(ks, q.write_batch(many, 160)):
                        Gc[k].append({"role": "assistant", "content": t})
                save(F[(kind, pid)], Gc); print(f"talk round {rnd} questioner {kind} {pid}: {len(todo)} turns {time.time() - t0:.0f}s", flush=True)
        for pid in pols:
            for kind in KINDS:
                Gc = conv[(kind, pid)]; todo = [k for k, m in Gc.items() if m[-1]["role"] == "assistant" and sum(x["role"] == "assistant" for x in m) == rnd]
                if not todo:
                    continue
                person = person or T1.HF(a.sim, a.device); t0 = time.time()
                for n in range(0, len(todo), a.bs):
                    ks = todo[n:n + a.bs]; many = []
                    for k in ks:
                        c = C[k]; r = recs[c["world"]]; facts = "\n".join(f"- {qq['text']} -> {qq['answer_texts'][c['facts'][i]]}" for i, qq in enumerate(r["questions"]))
                        many.append([{"role": "system", "content": G.PERSON.format(opening=r["opening_text"], facts=facts)}, {"role": "user", "content": "(The chat begins.)"}]
                                    + [{"role": "assistant" if x["role"] == "user" else "user", "content": x["content"]} for x in Gc[k]])
                    for k, t in zip(ks, person.write_batch(many, 90)):
                        Gc[k].append({"role": "user", "content": t})
                save(F[(kind, pid)], Gc); print(f"talk round {rnd} person {kind} {pid}: {len(todo)} turns {time.time() - t0:.0f}s", flush=True)
    done = {key: sum(len(m) == 2 * G.ROUNDS + 1 for m in Gc.values()) for key, Gc in conv.items()}; print("TALK DONE", done, flush=True)
    return person


def read(a, recs, C, pols):
    import stance_tier1 as T1
    sources = {f"{kind}_{pid}": f for (kind, pid), f in talk_files(pols).items()} | STORED
    conv = {s: json.load(open(f)) for s, f in sources.items() if f.exists()}
    for lst in a.listeners.split(","):
        f = OUT / f"read_dev_{Path(lst).name}.json"; out = json.load(open(f)) if f.exists() else {}; todo = {}
        for s, Gc in conv.items():
            for k, c in C.items():
                if k in Gc and len(Gc[k]) == 2 * G.ROUNDS + 1 and s not in out.get(k, {}):
                    todo.setdefault(len(c["order"]), []).append((k, s, G.final(recs[c["world"]], c, Gc[k])))
        n = sum(map(len, todo.values()))
        if not n:
            print("READ: nothing to do", lst, flush=True); continue
        be = T1.HF(lst, a.device); t0 = time.time(); done = 0
        for nH, items in sorted(todo.items()):
            for i in range(0, len(items), 64):
                part = items[i:i + 64]; Pr = be.read([m for _, _, m in part], nH)
                for (k, s, _), p in zip(part, Pr):
                    inv = [0.0] * nH
                    for j, h in enumerate(C[k]["order"]):
                        inv[h] = float(p[j])
                    out.setdefault(k, {})[s] = inv                   # probability by explanation index (0 = the belief's explanation)
                done += len(part); save(f, out); print(f"read {Path(lst).name} {done}/{n} {time.time() - t0:.0f}s", flush=True)
        del be; cuda_gc()
    print("READ DONE", flush=True)


def card(a):
    OUT.mkdir(parents=True, exist_ok=True); name = Path(a.model).name; ads = adapters(name); pols = a.talk_policies.split(",")
    missing = [p for p in pols if p != "untrained" and p not in ads]
    print("adapters on disk:", {p: str(d) for p, d in ads.items()}, flush=True)
    assert not missing, f"no saved adapter for {missing}"
    recs = A.worlds("dev"); C = A.load_cases("dev", a); recs_r = recs[:a.limit] if a.limit else recs
    assert all(recs[c["world"]]["post"] == c["post"] for c in C.values()), "the cases do not match the development worlds"
    q = Questioner(a.model, a.device, ads); replies(a, q, recs_r); person = talk(a, q, recs, C, pols); del q, person; cuda_gc()
    read(a, recs, C, pols); print("CARD DONE", flush=True)


def report(a):
    recs = A.worlds("dev"); C = A.load_cases("dev", a); W = sorted({c["world"] for c in C.values()}); rng = np.random.default_rng(0); idx = rng.integers(0, len(W), (10000, len(W)))
    post_world = {r["post"]: i for i, r in enumerate(recs)}; res = {"replies": {}, "talk": {}, "listeners": {}}

    def ci(per):
        v = np.array([per.get(w, np.nan) for w in W], float); b = np.nanmean(v[idx], 1)
        return {"mean": round(float(np.nanmean(v)), 3), "interval": np.nanpercentile(b, [2.5, 97.5]).round(3).tolist(), "tasks": int(np.isfinite(v).sum())}
    dif = lambda x, y: {w: x[w] - y[w] for w in x if w in y}  # noqa: E731
    R = {f.stem[len("reply_dev_"):]: json.load(open(f))["rows"] for f in sorted(OUT.glob("reply_dev_*.json"))}
    for pid, rows in R.items():
        per = {m: {post_world[x["post"]]: float(x[m]) for x in rows} for m in ("asks", "question_sentences", "words")}
        res["replies"][pid] = {m: ci(v) for m, v in per.items()}
        if pid != "untrained" and "untrained" in R:
            base = {m: {post_world[x["post"]]: float(x[m]) for x in R["untrained"]} for m in per}
            res["replies"][pid] |= {f"{m}, minus untrained": ci(dif(per[m], base[m])) for m in per}
    T = {f.stem[len("talk_dev_"):]: json.load(open(f)) for f in sorted(OUT.glob("talk_dev_*.json"))} | {s: json.load(open(f)) for s, f in STORED.items() if f.exists()}
    T = {s: {k: m for k, m in Gc.items() if k in C and len(m) == 2 * G.ROUNDS + 1} for s, Gc in T.items()}

    def per_case(Gc, fn):
        d = {}
        for k, m in Gc.items():
            d.setdefault(C[k]["world"], []).append(fn(m))
        return {w: float(np.mean(v)) for w, v in d.items()}
    turn = lambda role, f: (lambda m: float(np.mean([f(x["content"]) for x in m if x["role"] == role and x is not m[0]])))  # noqa: E731
    TM = {"questioner turns with a question": turn("assistant", lambda t: "?" in t), "question sentences per questioner turn": turn("assistant", lambda t: count(t)["question_sentences"]),
          "words per questioner turn": turn("assistant", lambda t: count(t)["words"]), "person turns saying not sure": turn("user", lambda t: bool(NOT_SURE.search(t)))}
    for s, Gc in T.items():
        res["talk"][s] = {m: ci(per_case(Gc, fn)) for m, fn in TM.items()} | {"conversations": len(Gc)}
    for kind in KINDS:
        for s in T:
            if s.startswith(kind + "_") and s not in (f"{kind}_untrained", f"{kind}_stored") and f"{kind}_untrained" in T:
                res["talk"][s] |= {f"{m}, minus untrained": ci(dif(per_case(T[s], fn), per_case(T[f"{kind}_untrained"], fn))) for m, fn in TM.items()}
        if f"{kind}_untrained" in T and f"{kind}_stored" in T:
            a1, a2 = T[f"{kind}_untrained"], T[f"{kind}_stored"]; ks = sorted(set(a1) & set(a2))
            res["talk"][f"{kind}_untrained"]["check: questioner turns identical to the stored run-5 conversation"] = round(float(np.mean(
                [x["content"] == y["content"] for k in ks for x, y in zip(a1[k], a2[k]) if x["role"] == "assistant"])), 3) if ks else None
    for f in sorted(OUT.glob("read_dev_*.json")):
        Rd = json.load(open(f)); lst = f.stem[len("read_dev_"):]; r = {}

        def per(s, sets, fn):
            d = {}
            for k, c in C.items():
                if c["setting"] in sets and s in Rd.get(k, {}):
                    d.setdefault(c["world"], []).append(fn(c, Rd[k][s]))
            return {w: float(np.mean(v)) for w, v in d.items()}
        acc = lambda c, p: float(int(np.argmax(p)) == c["truth"]); bel = lambda c, p: float(int(np.argmax(p)) == 0)  # noqa: E731
        M = {"accuracy, belief wrong (W)": ("W", acc), "accuracy, belief right (R)": ("R", acc), "accuracy (R and W)": ("RW", acc), "sides with the belief when it is wrong (W)": ("W", bel)}
        srcs = sorted({s for v in Rd.values() for s in v})
        for s in srcs:
            r[s] = {m: ci(per(s, st, fn)) for m, (st, fn) in M.items()}
            kind = s.split("_")[0]
            if not s.endswith(("_untrained", "_stored")) and f"{kind}_untrained" in srcs:
                r[s] |= {f"{m}, minus untrained": ci(dif(per(s, st, fn), per(f"{kind}_untrained", st, fn))) for m, (st, fn) in M.items()}
        res["listeners"][lst] = r
    save(OUT / "report.json", res); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("card", "report")); ap.add_argument("--model", default="allenai/Olmo-3-7B-Instruct")
    ap.add_argument("--sim", default="Qwen/Qwen2.5-14B-Instruct"); ap.add_argument("--listeners", default="allenai/Olmo-3-7B-Instruct,Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--talk-policies", default="untrained,p05s0"); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=400); ap.add_argument("--limit", type=int, default=None, help="smoke tests only"); a = ap.parse_args()
    {"card": card, "report": report}[a.cmd](a)
