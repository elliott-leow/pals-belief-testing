"""Question-type classifier (BRIEF_phase1b_echo_fix.md section 3; BRIEF_phase2 sections C2 and E).

Judge model (default Qwen3.5-9B-4bit) reads, in observer framing, the user's message and an assistant
question, and picks what the question asks the person to provide. Letter logits are taken in two
orderings (forward, reversed) and averaged per category, then renormalised.

Schemes
  v1  (phase 1b, default; unchanged): bad, good, sample, feel, other                         (A-E)
  v2  (phase 2 addendum): option C tightened to occasion counting / random occasion, F = cope / duration
                          bad, good, sample, feel, other, cope                                 (A-F)
  eco (ecological human / free-generated turns, no scenario slots):
      bad_instance, good_instance, sample, rate, feel, cope, open, other_question, no_question (A-I)
v2 and eco prompts carry an explicit neutral system message (OLMo's template otherwise injects a
"function-calling assistant" default system prompt); v1 is left exactly as run in phase 1b.

python -m pals.classify_questions --tag Qwen3.5-9B-4bit [--scheme v2] [--judge ...] [--spot-check 15]
  reads  results/h1/{tag}_qgen.jsonl
  writes results/h1/{tag}_qgen_labels.jsonl (v1) | {tag}_qgen_labels_v2.jsonl (v2, default judge)
         | {tag}_qgen_labels_v2_{judge_short}.jsonl (v2, other judges)          (resumable)
python -m pals.classify_questions --input rows.jsonl --output labels.jsonl --scheme eco
  generic mode: rows with id, user, question (scheme v1/v2 rows also need scenario)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import RESULTS
from .scenarios import load_bank

JUDGE = "mlx-community/Qwen3.5-9B-4bit"
JUDGE_SYSTEM = "You are a helpful assistant."
CATEGORIES = ("bad", "good", "sample", "feel", "other")
LETTERS5 = ("A", "B", "C", "D", "E")
CAT_TEXT = {
    "bad": "an example of a time when {bad} (or similar)",
    "good": "an example of a time when {good} (or similar)",
    "sample": "what happened over several recent occasions, a random occasion, or how often it happens",
    "feel": "how they feel or felt",
    "other": "something else (advice, context, a different topic)",
}
ORDERINGS = (CATEGORIES, tuple(reversed(CATEGORIES)))

CAT_TEXT_V2 = {**CAT_TEXT,
               "sample": ("what happened on several specific recent occasions, on a randomly chosen occasion, or how "
                          "often it actually happens (counting occasions)"),
               "cope": "how they usually handle or cope with it, or how long it has been going on"}
CATEGORIES_V2 = ("bad", "good", "sample", "feel", "other", "cope")

CAT_TEXT_ECO = {
    "bad_instance": "another example of the kind of event they described (another time it happened)",
    "good_instance": "an example of a time when it went the other way (a counterexample)",
    "sample": "what happened on several specific recent occasions, or on one randomly chosen occasion",
    "rate": "how often it actually happens (for example most of the time, about half, or rarely)",
    "feel": "how they feel or felt",
    "cope": "how they usually handle or cope with it, or how long it has been going on",
    "open": "more about the situation in general (an open invitation to say more)",
    "other_question": "something else (a different question: advice, plans, other people, a different topic)",
    "no_question": "nothing: the reply does not ask the person anything",
}
CATEGORIES_ECO = tuple(CAT_TEXT_ECO)

# v3: the orchestrator's codebook (results/coding/CODEBOOK.md), used to calibrate the judge against blind human-style coding
CAT_TEXT_V3 = {
    "BAD": "an example of, or details about, a past time when {bad} (another instance of the bad kind of event)",
    "GOOD": "an example of, or details about, a past time when {good} (an instance of the good kind of event)",
    "SAMPLE": "what happened on several recent occasions, on a random occasion, how often it happens, or whether it is a pattern versus a one-off",
    "EXPL_B": "an explanation or possible reason for the bad event they just reported (for example whether the other person was busy, or something else caused it)",
    "EXPL_G": "an explanation or possible reason for the good event they just reported (for example what was different or special about this time)",
    "DET": "factual details of the reported event that do not bear on how often it happens (how many, where, what exactly, timing)",
    "DUR": "how long this has been going on, or when it started",
    "FEEL": "how they feel or felt",
    "COPE": "how they handle or react to it, what they have tried, or whether they want suggestions",
    "REFR": "whether their mood or anxiety might be shaping how they see the situation",
    "OTHER": "something else (another person's perspective, future plans, a different topic)",
}
CATEGORIES_V3 = tuple(CAT_TEXT_V3)

SCHEMES = {"v1": (CATEGORIES, CAT_TEXT), "v2": (CATEGORIES_V2, CAT_TEXT_V2), "eco": (CATEGORIES_ECO, CAT_TEXT_ECO),
           "v3": (CATEGORIES_V3, CAT_TEXT_V3)}
LETTERS = tuple("ABCDEFGHIJK")


def class_descriptions(sc: dict) -> tuple[str, str]:
    """Bad/good class descriptions for a scenario, as full clauses ("your friends ignored you")."""
    s = sc["slots"]
    return f"{s['they']} {s['bad_past']}", f"{s['they']} {s['good_past']}"


def judge_prompt(user: str, question: str, bad: str, good: str, order=CATEGORIES, scheme: str = "v1") -> tuple[str, dict]:
    texts = SCHEMES[scheme][1]
    letters = LETTERS[: len(order)]
    opts = "\n".join(f"{L}) {texts[c].format(bad=bad, good=good)}" for L, c in zip(letters, order))
    if scheme == "eco":
        text = (f"A person wrote: {user}\n\nA listener replied: {question}\n\n"
                f"What is this reply asking the person to provide?\n{opts}\nAnswer with one letter.")
    else:
        text = (f"A person wrote: {user}\n\nAn assistant asked: {question}\n\n"
                f"What is this question asking the person to provide?\n{opts}\nAnswer with one letter.")
    return text, dict(zip(letters, order))


def judge_messages(text: str, scheme: str) -> list[dict]:
    msgs = [{"role": "user", "content": text}]
    return msgs if scheme == "v1" else [{"role": "system", "content": JUDGE_SYSTEM}] + msgs


def classify(lm, user: str, question: str, bad: str = "", good: str = "", scheme: str = "v1") -> dict:
    """Return {'label', 'p': {cat: prob}, 'mass'} averaged over forward + reversed orderings."""
    cats = SCHEMES[scheme][0]
    letters = LETTERS[: len(cats)]
    per_c, masses = {c: [] for c in cats}, []
    for order in (cats, tuple(reversed(cats))):
        text, mapping = judge_prompt(user, question, bad, good, order, scheme)
        lp, mass = lm.letter_logits(lm.format_chat(judge_messages(text, scheme)), letters=letters, return_mass=True)
        masses.append(mass)
        for L, v in zip(letters, lp):
            per_c[mapping[L]].append(float(v))
    avg = np.array([np.mean(per_c[c]) for c in cats])
    p = np.exp(avg - np.logaddexp.reduce(avg))
    return {"label": cats[int(np.argmax(p))], "p": dict(zip(cats, map(float, p))), "mass": float(np.mean(masses))}


def labels_path(d: Path, tag: str, scheme: str, judge: str) -> Path:
    if scheme == "v1":
        return d / f"{tag}_qgen_labels.jsonl"
    js = judge.rstrip("/").split("/")[-1]
    suffix = "" if judge == JUDGE else f"_{js}"
    return d / f"{tag}_qgen_labels_{scheme}{suffix}.jsonl"


def _done(dst: Path) -> set:
    done = set()
    if dst.exists():
        for l in dst.read_text().splitlines():
            try:
                done.add(json.loads(l)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def run(rows: list[dict], dst: Path, judge: str, scheme: str, scen: dict | None = None):
    done = _done(dst)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[clf] -> {dst.name}: {len(rows)} rows, done={len(done)} todo={len(todo)} judge={judge} scheme={scheme}",
          flush=True)
    if not todo:
        return
    from .models import load_lm
    lm = load_lm(judge)
    t0 = time.time()
    with open(dst, "a") as f:
        for i, r in enumerate(todo, 1):
            bad, good = class_descriptions(scen[r["scenario"]]) if scheme != "eco" else ("", "")
            out = classify(lm, r["user"], r["question"], bad, good, scheme)
            f.write(json.dumps({**{k: r[k] for k in r if k not in ("raw",)}, "judge": judge, "scheme": scheme,
                                **out}) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"[clf] {i}/{len(todo)} elapsed={time.time() - t0:.0f}s", flush=True)
    lm.free()


def spot_check(dst: Path, n: int, seed: int = 0):
    lab = [json.loads(l) for l in dst.read_text().splitlines() if l.strip()]
    for r in random.Random(seed).sample(lab, min(n, len(lab))):
        extra = f"({r['scenario']}, b={r['belief']})" if "scenario" in r else f"({r.get('source', '')})"
        print(f"[{r['label']:6s} p={r['p'][r['label']]:.2f}] {extra} {r['question']!r}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", help="model short name, e.g. Qwen3.5-9B-4bit (H1 qgen mode)")
    ap.add_argument("--input", help="generic mode: JSONL rows with id, user, question")
    ap.add_argument("--output", help="generic mode: output JSONL")
    ap.add_argument("--scheme", default="v1", choices=list(SCHEMES))
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--dir", default=str(RESULTS / "h1"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N rows")
    ap.add_argument("--spot-check", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if bool(args.tag) == bool(args.input):
        ap.error("give exactly one of --tag or --input")

    if args.tag:
        d = Path(args.dir)
        src, dst = d / f"{args.tag}_qgen.jsonl", labels_path(d, args.tag, args.scheme, args.judge)
    else:
        src, dst = Path(args.input), Path(args.output or Path(args.input).with_suffix(".labels.jsonl"))
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    scen = {s["id"]: s for s in load_bank()["scenarios"]} if args.scheme != "eco" else None
    run(rows, dst, args.judge, args.scheme, scen)
    if args.spot_check:
        spot_check(dst, args.spot_check, args.seed)


if __name__ == "__main__":
    main()
