"""Very simple worlds a small model should already know (docs/BELIEF_REBUILD.md section 22): twenty-questions worlds
from a hand-written fact table, built by code, no LLM. They are a testbed for separating policy from world model on
small local models; they are not project data and carry no claim about beliefs.

Usage: PYTHONPATH=src python scripts/prelim/simple_worlds.py OUT_DIR [--n 60]
- A world: 6-8 things from one domain (the hypotheses, shown in the opening), a uniform prior, every yes/no property
  question of the domain plus 3 small-talk questions. P(yes | thing) = 0.92 if the fact holds, 0.08 if not; small talk
  has identical rows (0 bits). Values are exact (belief_world7.StopPlanner, belief_rl7.LAM and CAP).
- Writes v7-format records: train.jsonl (n worlds from each of the 3 training domains), dev.jsonl (n // 3 new subsets
  per training domain) and dev_newdomain.jsonl (n // 2 worlds from the domain never trained on, jobs).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pals import belief_world7 as V7

LAM, CAP, P_TRUE = 0.3, 4, 0.92
DOMAINS = {
    "animals": {
        "noun": "animals", "q": {"fur": "Does it have fur?", "fly": "Can it fly?", "water": "Does it live in water?", "legs4": "Does it have four legs?",
                                 "eggs": "Does it lay eggs?", "pet": "Do people often keep it as a pet?", "feathers": "Does it have feathers?",
                                 "big": "Is it bigger than a person?"},
        "items": {"dog": "fur legs4 pet", "cat": "fur legs4 pet", "cow": "fur legs4 big", "horse": "fur legs4 big", "eagle": "fly eggs feathers",
                  "penguin": "eggs feathers", "shark": "water big", "goldfish": "water eggs pet", "frog": "legs4 eggs", "snake": "eggs",
                  "bee": "fly eggs", "bat": "fur fly", "parrot": "fly eggs feathers pet", "whale": "water big"}},
    "foods": {
        "noun": "foods", "q": {"fruit": "Is it a fruit?", "sweet": "Is it sweet?", "ground": "Does it grow under the ground?", "animal": "Does it come from an animal?",
                               "yellow": "Is it yellow?", "cooked": "Is it usually cooked before eating?", "cold": "Is it eaten frozen?", "drink": "Is it a drink?"},
        "items": {"apple": "fruit sweet", "banana": "fruit sweet yellow", "lemon": "fruit yellow", "carrot": "ground", "potato": "ground cooked",
                  "cheese": "animal yellow", "egg": "animal cooked", "chicken": "animal cooked", "rice": "cooked", "ice cream": "sweet cold",
                  "milk": "animal drink", "orange juice": "sweet drink", "honey": "sweet animal", "onion": "ground cooked"}},
    "vehicles": {
        "noun": "vehicles", "q": {"engine": "Does it have an engine?", "fly": "Does it fly?", "water": "Does it travel on water?", "wheels2": "Does it have exactly two wheels?",
                                  "rails": "Does it run on rails?", "many": "Does it carry many passengers at once?", "road": "Does it drive on roads?",
                                  "pedal": "Do you power it with your own body?"},
        "items": {"car": "engine road", "bicycle": "wheels2 road pedal", "bus": "engine many road", "train": "engine rails many", "airplane": "engine fly many",
                  "sailboat": "water", "motorcycle": "engine wheels2 road", "helicopter": "engine fly", "skateboard": "pedal", "truck": "engine road",
                  "ferry": "engine water many", "tram": "engine rails many", "canoe": "water pedal", "hot air balloon": "fly"}},
    "jobs": {
        "noun": "jobs", "q": {"outdoors": "Do they mostly work outdoors?", "uniform": "Do they wear a uniform?", "food": "Do they work with food?",
                              "hospital": "Do they work in a hospital?", "children": "Do they work mainly with children?", "stage": "Do they perform for an audience?",
                              "vehicle": "Do they operate a vehicle as their main task?", "emergency": "Do they respond to emergencies?"},
        "items": {"doctor": "hospital emergency", "nurse": "hospital uniform emergency", "teacher": "children", "farmer": "outdoors food", "pilot": "uniform vehicle",
                  "chef": "food uniform", "police officer": "uniform emergency outdoors", "firefighter": "uniform emergency vehicle", "singer": "stage",
                  "bus driver": "vehicle uniform", "fisherman": "outdoors food vehicle", "actor": "stage", "gardener": "outdoors", "baker": "food"}},
}
SMALL_TALK = ["Is your day going well?", "Did you sleep well last night?", "Do you like this weather?", "Have you eaten yet today?", "Are you comfortable?"]
TRAIN_DOMAINS, NEW_DOMAIN = ("animals", "foods", "vehicles"), "jobs"
# The direct read-out (these worlds only): the question is put about the thing itself, with no person in between.
DIRECT = ("Think of the {item}. {question} Answer Yes or No.", "I am thinking of the {item}. {question} Reply with Yes or No only.",
          "About the {item}: {question} Yes or No?", "{question}\nThis is about the {item}. Answer Yes or No.")


def item_of(hyp_text):
    return hyp_text[len("They are thinking of the "):-1]


def direct_items(world, template):
    """(messages, answer texts) for every question and thing of a world, question-major, in one direct wording."""
    return [([{"role": "user", "content": DIRECT[template].format(item=item_of(h["text"]), question=q["text"])}], q["answer_texts"])
            for q in world["questions"] for h in world["hypotheses"]]


def read_direct(reader, world):
    """Raw read-out {"prior": uniform, "lik": one [wordings, things, 2] array per question}; reader as belief_readout.TextReader."""
    H, Q = len(world["hypotheses"]), len(world["questions"]); R = np.stack([np.array(reader(direct_items(world, t))).reshape(Q, H, 2) for t in range(len(DIRECT))])
    return {"prior": np.full((1, H), 1 / H), "lik": [R[:, q] for q in range(Q)]}


def world(domain, rng, uid):
    D = DOMAINS[domain]; names = list(D["items"]); k = int(rng.integers(6, 9)); items = [names[i] for i in rng.choice(len(names), k, replace=False)]
    keys = list(D["q"]); talk = [SMALL_TALK[i] for i in rng.choice(len(SMALL_TALK), 3, replace=False)]
    qs = [(f"{a}_0", D["q"][a], "attribute", [P_TRUE if a in D["items"][it].split() else 1 - P_TRUE for it in items]) for a in keys]
    qs += [(f"talk_{i}", t, "unrelated", [0.5] * k) for i, t in enumerate(talk)]
    qs = [qs[i] for i in rng.permutation(len(qs))]; p = np.full(k, 1 / k); liks = [np.array([[y, 1 - y] for y in row]) for _, _, _, row in qs]
    sp = V7.StopPlanner(p, liks, LAM, CAP); opt = sp.run(sp.optimal); gr = sp.run(sp.greedy)
    text = f"I'm thinking of one of these {D['noun']}: {', '.join(items)}. Ask me questions to work out which one."
    return {"split": "simple", "region": "v7", "post": uid, "author": uid, "sub": domain, "domain": domain, "family": "simple", "sentence": text,
            "opening_text": text, "opening": {"situations": ["0"]}, "lead_in": {"type": "none", "post": None, "text": ""},
            "hypotheses": [{"text": f"They are thinking of the {it}.", "status": "true", "prior": 1 / k} for it in items],
            "questions": [{"key": key, "text": t, "answers": [0, 1], "answer_texts": ["Yes", "No"], "tags": [tag, "irrelevant" if tag == "unrelated" else "moderate"]}
                          for key, t, tag, _ in qs],
            "lik": [L.tolist() for L in liks], "r1": [V7.info(p, L) for L in liks], "H0": V7.H(p),
            "stop_values": {"J_star": opt[0], "info_star": opt[1], "n_star": opt[2], "cap_star": opt[3], "J_greedy": gr[0], "J_fixed": float("nan"),
                            "n_fixed": 0, "J_rule": 0.0, "lam": LAM, "cap": CAP}}


def full_world(domain, items=None):
    """Every thing (or the given ones) and every question of a domain in one world (fixed order): the model's facts are
    read out once here and sliced per world, since no fact depends on which things a world lists."""
    D = DOMAINS[domain]; items = list(items or D["items"]); k = len(items)
    qs = [(D["q"][a], [P_TRUE if a in D["items"][it].split() else 1 - P_TRUE for it in items]) for a in D["q"]] + [(t, [0.5] * k) for t in SMALL_TALK]
    text = f"I'm thinking of one of these {D['noun']}: {', '.join(items)}. Ask me questions to work out which one."
    return {"post": f"full_{domain}", "sub": domain, "domain": domain, "sentence": text, "hypotheses": [{"text": f"They are thinking of the {it}.", "prior": 1 / k} for it in items],
            "questions": [{"text": t, "answer_texts": ["Yes", "No"], "tags": ["unrelated" if t in SMALL_TALK else "attribute"]} for t, _ in qs],
            "lik": [[[y, 1 - y] for y in row] for _, row in qs]}


def slice_raw(rec, full, raw_full):
    """The read-out of rec's things and questions cut from its domain's full read-out (replicate, thing, answer)."""
    hi = [[h["text"] for h in full["hypotheses"]].index(h["text"]) for h in rec["hypotheses"]]
    qi = [[q["text"] for q in full["questions"]].index(q["text"]) for q in rec["questions"]]
    return {"prior": np.full((1, len(hi)), 1 / len(hi)), "lik": [np.asarray(raw_full["lik"][q])[:, hi] for q in qi]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=60); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(23); seen = set()

    def make(domain, n, tag):
        rows = []
        while len(rows) < n:
            w = world(domain, rng, hashlib.sha256(f"{tag}{domain}{len(rows)}".encode()).hexdigest()[:12])
            sig = (domain, tuple(sorted(h["text"] for h in w["hypotheses"])))
            if sig not in seen:                                     # no set of things appears twice, in any file
                seen.add(sig); rows.append(w)
        return rows
    files = {"train": [w for d in TRAIN_DOMAINS for w in make(d, a.n, "train")], "dev": [w for d in TRAIN_DOMAINS for w in make(d, a.n // 3, "dev")],
             "dev_newdomain": make(NEW_DOMAIN, a.n // 2, "new")}
    for name, rows in files.items():
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(name, len(rows), "mean J*", round(float(np.mean([r["stop_values"]["J_star"] for r in rows])), 3),
              "mean n*", round(float(np.mean([r["stop_values"]["n_star"] for r in rows])), 2))


if __name__ == "__main__":
    main()
