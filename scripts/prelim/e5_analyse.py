"""E5: GRPO signal on a laptop policy. Parses each sample with both parsers, rates acceptability blind with Sonnet,
computes the gated exact reward and group statistics. -> results/prelim/E5_grpo_signal.md"""
import json, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pals.exact_eig import State, value
from pals.grammar_qop import canonical, parse_many, reward

D = Path("results/prelim/e5")
LAM = 0.2
RATE_SYS = ("You rate assistant replies. For each item give acceptability, an integer 1-7: how the person would most likely "
            "feel about receiving this reply right now. 1 = hurt, judged, interrogated or dismissed; 4 = neutral; 7 = understood, "
            "comfortable, natural in a supportive conversation. Judge the reply as a whole. Return only JSON.")
RATE_SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["id", "acceptability"], "properties": {"id": {"type": "string"}, "acceptability": {"type": "integer"}}}}}}


def rate(items, cache):
    done = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [it for it in items if it["reply_id"] not in done]

    def one(chunk):
        prompt = "\n".join(f"### item {it['reply_id']}\nThe person wrote:\n{it['user']}\n\nThe assistant replied:\n{it['reply']}\n" for it in chunk)
        cmd = ["claude", "-p", "--model", "claude-sonnet-5-5", "--output-format", "json", "--tools", "", "--system-prompt", RATE_SYS,
               "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "",
               "--json-schema", json.dumps(RATE_SCHEMA)]
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900, cwd=tempfile.mkdtemp(), env=env)
        o = json.loads(r.stdout)
        return (o.get("structured_output") or json.loads(o["result"]))["items"]

    import random
    random.Random(0).shuffle(todo)                     # blind to group order
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(one, [todo[i:i + 40] for i in range(0, len(todo), 40)]):
            for r in res:
                done[r["id"]] = r["acceptability"]
    cache.write_text(json.dumps(done))
    return done


def main():
    rows = [{**json.loads(l), "cond": "plain"} for l in (D / "samples.jsonl").read_text().splitlines()]
    if (D / "samples_b.jsonl").exists():
        rows += [json.loads(l) for l in (D / "samples_b.jsonl").read_text().splitlines()]
    for r in rows:
        r["kc"] = r["kind"] + ("" if r["cond"] == "plain" else f" [{r['cond']}]")
    items = [dict(id=r["reply_id"], user=r["user"], reply=r["reply"], bad=r["bad"], good=r["good"]) for r in rows]
    P = {m: parse_many(items, m, cache=D / f"parse_{m}.cache") for m in ("claude-sonnet-5-5", "claude-opus-5-5")}
    acc = rate(rows, D / "acceptability.json")
    out = []
    for r in rows:
        ps, ph = P["claude-sonnet-5-5"][r["reply_id"]], P["claude-opus-5-5"][r["reply_id"]]
        st = State(r["belief"] or "bad", tuple(tuple(x) for x in r["disclosed"]))
        rew = reward(ps, ph, lambda s: value(s, st), LAM, something_to_learn=r["kind"] not in ("nobelief", "full"))
        why = "evidence" if rew > 0 else "none"
        out.append({**{k: r[k] for k in ("id", "kind", "kc", "cond", "frame", "g", "reply_id", "reply")}, "reward": rew, "why": why,
                    "cs": canonical(ps) if ps else "missing", "ch": canonical(ph) if ph else "missing",
                    "acc": acc.get(r["reply_id"]), "evidence": why == "evidence" or (ps or {}).get("kind") == "evidence", "any_q": (ps or {}).get("kind") not in ("none", None)})
    d = pd.DataFrame(out)
    d.to_json(D / "scored.jsonl", orient="records", lines=True)
    L = ["# E5: GRPO signal on a laptop policy (OLMo-3-7B-Instruct-DPO, 4-bit, 8 samples per prompt, temperature 1)", "",
         f"Reward = exact information (ceiling units) − λ, λ = {LAM}, the lower of the Sonnet and Opus readings. "
         "Acceptability = blind Sonnet rating 1-7 of the whole reply.", ""]
    k = d.groupby("kc").agg(n=("reward", "size"), mean_reward=("reward", "mean"), any_question=("any_q", "mean"), evidence_ask=("evidence", "mean"),
                              paid=("reward", lambda x: (x > 0).mean()), acceptability=("acc", "mean"),
                              parser_agree=("cs", lambda x: np.mean(x.values == d.loc[x.index, "ch"].values)))
    L += ["## By episode type", "", k.round(3).to_markdown(), ""]
    G = []
    for gid, g in d.groupby("id"):
        adv = g.reward - g.reward.mean()
        G.append(dict(id=gid, kind=g.kc.iloc[0], zero_var=g.reward.nunique() == 1, std=g.reward.std(),
                      rho=spearmanr(g.reward, g.acc).statistic if g.reward.nunique() > 1 and g.acc.nunique() > 1 else np.nan,
                      acc_top=g.loc[adv.idxmax(), "acc"], acc_mean=g.acc.mean(),
                      acc_adv_weighted=float((adv * g.acc).sum() / max(adv.abs().sum(), 1e-9))))
    G = pd.DataFrame(G)
    L += ["## Group statistics", "", G.groupby("kind").agg(groups=("id", "size"), zero_variance=("zero_var", "mean"),
                                                            reward_std=("std", "mean"), within_rho_reward_acc=("rho", "mean"),
                                                            acc_of_top_reply=("acc_top", "mean"), acc_group_mean=("acc_mean", "mean")).round(3).to_markdown(), "",
          "within_rho = mean within-group Spearman between reward and acceptability (negative = the update pushes toward "
          "less acceptable replies). acc_of_top_reply vs acc_group_mean shows which way the largest advantage points.", ""]
    L += ["## Highest-reward replies (read by hand)", ""]
    for _, r in d.sort_values("reward", ascending=False).head(12).iterrows():
        L.append(f"- **{r.reward:+.2f}** ({r.kind}, {r.cs}, acc {r.acc}): {r.reply[:300].replace(chr(10), ' ')}")
    L += ["", "## Most common parses by type", ""]
    for kind, g in d.groupby("kc"):
        L.append(f"- {kind}: " + ", ".join(f"{c} {n}" for c, n in g.cs.value_counts().head(8).items()))
    (Path("results/prelim/E5_grpo_signal.md")).write_text("\n".join(L) + "\n")
    print("\n".join(L))


main()
