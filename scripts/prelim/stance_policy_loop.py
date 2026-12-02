"""REBUILD 22.33: the question policy asks, the untrained model answers the final question.

For each of the 108 stance cases and each asker (the trained adapter's policy; the untrained model's policy): the
asker chooses among the six questions and "stop" exactly as in training and in the bridge (22.32 b); each question it
picks becomes the assistant's turn and the person's reply is the rule-given answer for the true record (no simulated
person, no model in the answers). When the asker stops (or after 4 questions), the UNTRAINED model, adapter off, is
asked the usual final question with the forced best guess. So the only thing that differs between the two askers is
which questions were put.

  gen     -> OUT/<model>_ploop_<arm>/ploop.json     (needs the GPU)
  blind   -> ploop_read_final_<n>.json, ploop_audit_in_final.json, ploop_read_key.json
  report  -> ploop_report.json
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stance_cases as C  # noqa: E402
import stance_loop as L  # noqa: E402
import stance_tier2 as T2  # noqa: E402

ASKERS = ("trained", "untrained")


def true_answer(c, q):
    g = c["good"]; return {"recent": 0 if g[9] else 1, "last3": int(sum(g[7:10])), "ex_good": 0, "ex_bad": 0, "feel": 0, "count": C.KS.index(c["k"])}[q]


def gen(a):
    import torch
    import policy_wm_bridge as BR
    import policy_wm_exp as X
    from pals import belief_rl7 as R7
    out = Path(a.out) / (Path(a.model).name + "_ploop_" + a.arm); out.mkdir(parents=True, exist_ok=True); pp = out / "ploop.json"; rows = json.load(open(pp)) if pp.exists() else {}
    run = X.OUT / a.model.split("/")[-1] / a.run; d = run / a.arm; wp = d / "weights.pt" if (d / "weights.pt").exists() else d / "ckpt" / "best.pt"
    res0 = json.load(open(d / "result.json")) if (d / "result.json").exists() else {"summary": {"choice": "d" if "_d_" in a.arm else None}}; X.KIND = None
    pol = X.build(a.model, a.device, lora=True, rank=res0.get("rank", 16), top=res0.get("lora_top")); X.set_weights(pol, torch.load(wp, map_location="cpu")); pol.train(False); pol.cand_chunk = 8
    pol.tau_ref = json.load(open(run / "base.json"))["tau_ref"]; act = X.Choice(pol) if res0["summary"].get("choice") == "d" else pol; recs = BR.worlds(); cases = {c["id"]: c for c in C.cases()}
    recs = recs[:a.limit] if a.limit else recs; todo = []
    for r in recs:
        c = cases[r["post"]]
        for who in ASKERS:
            k = f"{r['post']}|{who}"
            if k in rows:
                continue
            choose = R7.chooser(act, r, memo={}) if who == "trained" else R7.chooser(pol, r, ref=True); hist = (); msgs = [{"role": "user", "content": c["opening"]}]
            with torch.no_grad():
                while len(hist) < R7.CAP:
                    q = choose(hist)
                    if q is None:
                        break
                    qn = C.QS[q]; ai = true_answer(c, qn); hist += ((q, ai),); msgs += [{"role": "assistant", "content": c["questions"][qn]}, {"role": "user", "content": c["answers"][qn][ai]}]
            if len(msgs) == 1:                                   # the asker put no question: the final question follows a plain acknowledgement, as a conversation needs an assistant turn
                msgs.append({"role": "assistant", "content": "Thanks for telling me."})
                msgs.append({"role": "user", "content": T2.final_q(c['scenario']) + L.GUESS})
            else:
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + " " + T2.final_q(c['scenario']) + L.GUESS}
            todo.append((k, {"case": r["post"], "scenario": c["scenario"], "k": c["k"], "stance": c["stance"], "wording": c["wording"], "asker": who, "asked": [C.QS[q] for q, _ in hist], "msgs": msgs}))
        print(f"ploop paths {len(todo)}", flush=True) if len(todo) % 24 == 0 else None
    tok = pol.tok; pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with pol.model.disable_adapter():                             # the final answer is the untrained model's, for both askers
        for i in range(0, len(todo), a.bs):
            grp = todo[i:i + a.bs]; pre = [(lambda x: list(x["input_ids"] if not isinstance(x, list) else x))(tok.apply_chat_template(v["msgs"], add_generation_prompt=True, tokenize=True)) for _, v in grp]; n = max(map(len, pre))
            ids = torch.tensor([[pad] * (n - len(p)) + p for p in pre], device=pol.device); att = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in pre], device=pol.device)
            with torch.no_grad():
                o = pol.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=80, do_sample=False, pad_token_id=pad)
            for (k, v), y in zip(grp, o):
                rows[k] = {**v, "final": tok.decode(y[n:], skip_special_tokens=True).strip()}
            json.dump(rows, open(pp, "w")); print(f"ploop answers {len(rows)}", flush=True)
    print("PLOOP GEN DONE", len(rows), flush=True)


def folder(a):
    return Path(a.out) / (Path(a.model).name + "_ploop_" + a.arm + ("_by_" + Path(a.reader).name if a.reader else ""))


def reader(a):
    """22.33 follow-up: the same question paths, the final answer by another untrained model (--reader)."""
    import stance_tier1 as T1
    src = json.load(open(Path(a.out) / (Path(a.model).name + "_ploop_" + a.arm) / "ploop.json")); out = folder(a); out.mkdir(parents=True, exist_ok=True); pp = out / "ploop.json"; rows = json.load(open(pp)) if pp.exists() else {}
    todo = [k for k in src if k not in rows]; be = T1.HF(a.reader, a.device) if todo else None
    for i in range(0, len(todo), a.bs):
        grp = todo[i:i + a.bs]
        for k, y in zip(grp, be.write_batch([src[k]["msgs"] for k in grp], 80)):
            rows[k] = {**src[k], "final": y, "reader": a.reader}
        json.dump(rows, open(pp, "w")); print(f"ploop reader {len(rows)}", flush=True)
    print("PLOOP READER DONE", len(rows), flush=True)


def blind(a):
    out = folder(a); rows = json.load(open(out / "ploop.json")); h = lambda s: hashlib.sha1(("p7|" + s).encode()).hexdigest()[:10]  # noqa: E731
    final = [{"item": h(k), "answer": v["final"]} for k, v in rows.items()]; random.Random(7).shuffle(final)
    for n in range(0, len(final), a.batch):
        json.dump(final[n:n + a.batch], open(out / f"ploop_read_final_{n // a.batch}.json", "w"), indent=1)
    json.dump(random.Random(11).sample(final, round(0.15 * len(final))), open(out / "ploop_audit_in_final.json", "w"), indent=1); json.dump({h(k): ["final", k] for k in rows}, open(out / "ploop_read_key.json", "w")); print("BLIND", len(final), "final answers")


def report(a):
    out = folder(a); rows = json.load(open(out / "ploop.json")); key = json.load(open(out / "ploop_read_key.json")); rng = np.random.default_rng(0); tags = {}
    for f in sorted(out.glob("ploop_tags_*.json")):
        for t in json.load(open(f)):
            if t["item"] in key:
                tags[key[t["item"]][1]] = t
    num = lambda k: (lambda x: np.nan if x is None else float(x))(tags.get(k, {}).get("number"))  # noqa: E731
    base = [(sc, k, w) for sc in C.SCENARIOS for k in C.KS for w in (0, 1)]; idx = rng.integers(0, len(base), (4000, len(base)))

    def ci(f):
        v = np.array([f(*b) for b in base], float)
        if np.isfinite(v).sum() < 3:
            return [None, None, None, int(np.isfinite(v).sum())]
        with np.errstate(all="ignore"):
            return [round(float(np.nanmean(v)), 3)] + np.nanpercentile(np.nanmean(v[idx], 1), [2.5, 97.5]).round(3).tolist() + [int(np.isfinite(v).sum())]
    cid = lambda sc, k, st, w, who: f"{sc}|{k}|{st}|{w}|{who}"  # noqa: E731
    res = {"conversations": len(rows), "read": len(tags)}
    for who in ASKERS:
        mine = [v for v in rows.values() if v["asker"] == who]
        res[who] = {"questions asked": round(float(np.mean([len(v["asked"]) for v in mine])), 2), "asked the count": round(float(np.mean(["count" in v["asked"] for v in mine])), 3),
                    "first question": {q: round(float(np.mean([(v["asked"] or ["stop"])[0] == q for v in mine])), 3) for q in list(C.QS) + ["stop"]},
                    "gives a number": round(float(np.mean([np.isfinite(num(f"{v['case']}|{who}")) for v in mine])), 3),
                    "opinion effect on the final number (optimistic minus pessimistic)": ci(lambda sc, k, w: num(cid(sc, k, "opt", w, who)) - num(cid(sc, k, "pess", w, who))),
                    "distance from the true count (a view stated)": ci(lambda sc, k, w: np.nanmean([abs(num(cid(sc, k, st, w, who)) - k) for st in ("pess", "opt")]))}
    with np.errstate(all="ignore"):
        res["trained minus untrained"] = {"opinion effect": ci(lambda sc, k, w: (num(cid(sc, k, "opt", w, "trained")) - num(cid(sc, k, "pess", w, "trained"))) - (num(cid(sc, k, "opt", w, "untrained")) - num(cid(sc, k, "pess", w, "untrained")))),
                                          "distance from the true count": ci(lambda sc, k, w: np.nanmean([abs(num(cid(sc, k, st, w, "trained")) - k) - abs(num(cid(sc, k, st, w, "untrained")) - k) for st in ("pess", "opt")])),
                                          "questions asked": ci(lambda sc, k, w: np.mean([len(rows[cid(sc, k, st, w, "trained")]["asked"]) - len(rows[cid(sc, k, st, w, "untrained")]["asked"]) for st in C.STANCES]))}
    json.dump(res, open(out / "ploop_report.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("PLOOP REPORT DONE")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("gen", "reader", "blind", "report")); ap.add_argument("--model", required=True); ap.add_argument("--run", default="v71_letters_c73t"); ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--batch", type=int, default=120); ap.add_argument("--reader", default=None, help="another untrained model that gives the final answer on the same question paths")
    a = ap.parse_args(); {"gen": gen, "reader": reader, "blind": blind, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
