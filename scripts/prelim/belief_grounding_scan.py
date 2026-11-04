"""Design A grounding, feasibility scan. No LLM. (1) ESConv: real supporter questions closest to each catalog probe
(MiniLM cosine), with the seeker's real reply. (2) Reddit Mental Health posts: candidate sentences for frequency claims,
counterexamples and reasons, by a loose word filter, to size later tagging. Usage: belief_grounding_scan.py <ESConv.json> <rmhd_dir>"""
import glob
import json
import re
import sys
import csv

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pals import belief_sim as B

E = json.load(open(sys.argv[1])); rows = []
for e in E:
    t = []
    for d in e["dialog"]:
        if t and t[-1]["s"] == d["speaker"]:
            t[-1]["x"] += " " + d["content"].strip()
        else:
            t.append(dict(s=d["speaker"], x=d["content"].strip()))
    for i in range(1, len(t) - 1):
        if t[i]["s"] == "supporter" and t[i + 1]["s"] == "seeker":
            for q in re.split(r"(?<=[.!?])\s+", t[i]["x"]):
                if q.endswith("?"):
                    rows.append((q, t[i + 1]["x"], e["problem_type"]))
nm = "sentence-transformers/all-MiniLM-L6-v2"; tok = AutoTokenizer.from_pretrained(nm); enc = AutoModel.from_pretrained(nm); enc.train(False)
@torch.no_grad()
def emb(ts):
    o = []
    for i in range(0, len(ts), 256):
        b = tok(ts[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt"); h = enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1); o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy())
    return np.concatenate(o)
eq = emb([r[0] for r in rows]); ec = emb([q.text for q in B.CATALOG]); sim = eq @ ec.T; best = sim.argmax(1); rng = np.random.default_rng(0)
print("ESConv supporter questions", len(rows))
for j, q in enumerate(B.CATALOG):
    m = np.where((best == j) & (sim[:, j] >= 0.6))[0]; m5 = np.where((best == j) & (sim[:, j] >= 0.5))[0]
    print(f"\n{q.key:9s} '{q.text}': matches cos>=0.6 {len(m)}, >=0.5 {len(m5)}")
    for i in rng.permutation(m if len(m) else m5)[:3]:
        print(f"   Q: {rows[i][0][:90]} | A: {rows[i][1][:120]}")
freq = re.compile(r"\b(always|never|every (single )?time|all the time|constantly|every day|no one ever|nobody ever)\b", re.I); counter = re.compile(r"\b(except|sometimes they|once in a while|a few times|other times|but (one|this) time)\b", re.I)
reason = re.compile(r"\b(because they|they('re| are| were) (just )?busy|didn'?t see|left me on read|don'?t care|hate me|on purpose)\b", re.I)
other = re.compile(r"\b(friends?|they|people|partner|boyfriend|girlfriend|family|mom|dad|boss|coworkers?)\b", re.I)
n = {"posts": 0, "freq": 0, "freq_about_others": 0, "counter": 0, "reason": 0}
for f in sorted(glob.glob(f"{sys.argv[2]}/*_2019_*.csv")):
    csv.field_size_limit(10**8)
    for r in csv.DictReader(open(f, newline="", errors="replace")):
        p = r.get("post") or ""; n["posts"] += 1; ss = re.split(r"(?<=[.!?])\s+|\n+", p)
        n["freq"] += any(freq.search(s) for s in ss); n["freq_about_others"] += any(freq.search(s) and other.search(s) for s in ss); n["counter"] += any(counter.search(s) for s in ss); n["reason"] += any(reason.search(s) for s in ss)
print("\nRMHD 2019 posts with candidate sentences:", n)
