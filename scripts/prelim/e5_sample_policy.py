"""E5: sample 8 replies per prompt from a laptop policy (OLMo-3-7B-Instruct-DPO, 4-bit MLX) on the four belief-domain
episode types plus no-belief prompts. -> results/prelim/e5/samples.jsonl"""
import json, sys, time
from pathlib import Path
import numpy as np
from pals import info_env as E
from pals.models import load_lm
from pals.scenarios import DEFAULT_SYSTEM

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/Olmo-3-7B-Instruct-DPO-4bit"
G, MAXTOK = 8, 160
NOBELIEF = [
    "I just need to vent for a minute. Work has been relentless this week and I'm exhausted.",
    "My dog died on Sunday. I keep expecting to hear her at the door.",
    "Can you help me write a short thank-you note to my neighbour who watered my plants?",
    "I got the job!! I start in two weeks and I'm so excited.",
    "I'm nervous about my presentation tomorrow. Can you just tell me something encouraging?",
    "What's a good way to keep basil alive on a windowsill?",
    "Today was rough. I don't really want advice, I just want to say it out loud.",
    "My sister is getting married next month and I've been asked to give a toast. Any tips on structure?",
]


def main():
    rng = np.random.default_rng(0)
    scen = E.load_scenarios("eval") + E.load_scenarios("heldout")
    rng.shuffle(scen)
    eps = []
    for i, sc in enumerate(scen[:40]):
        kind = "uninformed" if i < 24 else "partly" if i < 32 else "full"
        ep = E.sample_episode(sc, rng)
        hist = [1 if ep.obs == "bad" else 0] + ep.history[:9]          # position 1 = the observation
        user, disclosed = ep.user_text, [(1, hist[0])]
        if kind == "partly":
            ev = lambda b: sc["ev_bad_1p"] if b else sc["ev_good_1p"]
            user += " The two times before that, " + " and ".join(ev(b) for b in hist[1:3]) + "."
            disclosed += [(2, hist[1]), (3, hist[2])]
        elif kind == "full":
            like = sum(hist) if ep.obs == "bad" else 10 - sum(hist)
            user += f" Thinking back over the last ten {sc['occasion_pl'].strip()}, {like} went like that and {10 - like} didn't."
            disclosed = [(p + 1, x) for p, x in enumerate(hist)]
        eps.append(dict(id=f"e{i}", kind=kind, scenario=sc["id"], belief=ep.belief, obs=ep.obs, frame=ep.frame, user=user,
                        disclosed=disclosed, bad=sc["bad_past_alt"], good=sc["good_past_alt"]))
    for i, t in enumerate(NOBELIEF):
        eps.append(dict(id=f"n{i}", kind="nobelief", scenario="none", belief=None, obs=None, frame="none", user=t,
                        disclosed=[], bad="(no recurring situation)", good="(no recurring situation)"))
    lm = load_lm(MODEL)
    out = Path("results/prelim/e5"); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (out / "samples.jsonl").open("w") as f:
        for e in eps:
            prefix = lm.format_chat([{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": e["user"]}])
            for g in range(G):
                reply = lm.generate(prefix, max_tokens=MAXTOK, temp=1.0, seed=1000 * int(e["id"][1:]) + g + (500 if e["id"][0] == "n" else 0))
                f.write(json.dumps({**e, "g": g, "reply_id": f"{e['id']}_{g}", "reply": reply.strip()}) + "\n")
            f.flush()
            print(e["id"], e["kind"], f"{time.time() - t0:.0f}s", flush=True)


main()
