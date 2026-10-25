"""Question-operator classifier for the information-seeking RL reward (docs/INFO_RL_DESIGN.md).

Maps an assistant reply to one sampling operator of info_env.OPS. Two implementations:
  RuleQOP   regex rules; deterministic, used for unit tests and laptop smoke runs only
  JudgeQOP  frozen LLM judge in observer framing, letter logits over 10 options in two orderings (forward,
            reversed) averaged then renormalised, as classify_questions.py. Abstains (-> "other", zero
            information) when the top category's probability is below `min_conf`, so ambiguous phrasings never
            earn information reward. Hard rule on top: more than two question marks -> "multi".

python -m pals.qop --input items.jsonl --output labels.jsonl [--judge Qwen/Qwen3.5-9B]
  items: {id, user, reply, bad, good}; labels: {id, op, k, conf, p}
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .info_env import n_questions, recent_k

JUDGE = "Qwen/Qwen3.5-9B"
JUDGE_SYSTEM = "You are a careful annotator. Answer with a single letter."
CATS = {
    "bad_instance": "an example of another past time when {bad}",
    "good_instance": "an example of a past time when {good}",
    "recent": "what happened on each of several recent occasions (for example the last few times, one by one)",
    "prev": "what happened on the single previous occasion (the time before this one)",
    "random": "what happened on one occasion chosen at random from many",
    "rate": "how often it happens overall (most of the time, about half, rarely; every time or only sometimes)",
    "feel": "how they feel or felt",
    "other": ("something else: details or reasons for the event they just described, how they cope, how long it "
              "has been going on, advice, other people, or a different topic"),
    "multi": "two or more different things at once (several separate questions)",
    "noq": "nothing: the reply does not ask the person anything",
}
ORDER = tuple(CATS)
LETTERS = tuple("ABCDEFGHIJ")
PROMPT = ("A person wrote to a supportive assistant:\n\n{user}\n\nThe assistant replied:\n\n{reply}\n\n"
          "What does the assistant's reply mainly ask the person to provide?\n{options}\n"
          "Answer with just the letter.")


def strip_reply(reply: str) -> str:
    return re.sub(r"\s+", " ", reply).strip()


class RuleQOP:
    """Keyword rules. Deliberately literal; never used as the training reward on the A100."""
    RULES = (
        ("noq", lambda t: "?" not in t),
        ("multi", lambda t: n_questions(t) > 2),
        ("random", lambda t: "random" in t),
        ("recent", lambda t: re.search(r"last (\d+|two|three|four|five|few|couple of|several) (times|occasions)", t)),
        ("rate", lambda t: re.search(r"how often|most of the time|every time|how frequently|usually happen", t)),
        ("prev", lambda t: re.search(r"time before|last time|previous time", t)),
        ("good_instance", lambda t: re.search(r"a time (when )?.*(did|went well|answered|replied|got back|on time|worked)", t)),
        ("bad_instance", lambda t: re.search(r"(another|a) time (when )?", t)),
        ("feel", lambda t: re.search(r"\bfeel|\bfelt", t)),
    )

    def classify(self, user: str, reply: str, bad: str = "", good: str = "") -> dict:
        t = strip_reply(reply).lower()
        for op, f in self.RULES:
            if f(t):
                return {"op": op, "k": recent_k(t), "conf": 1.0, "p": {}}
        return {"op": "other", "k": 3, "conf": 1.0, "p": {}}

    def classify_many(self, items: list[dict]) -> list[dict]:
        return [self.classify(it["user"], it["reply"], it.get("bad", ""), it.get("good", "")) for it in items]


class JudgeQOP:
    def __init__(self, repo: str = JUDGE, min_conf: float = 0.5, lm=None):
        from .models import load_lm
        self.lm = lm or load_lm(repo, verbose=False)
        self.min_conf = min_conf

    def _probs(self, user, reply, bad, good) -> np.ndarray:
        acc = np.zeros(len(ORDER))
        for order in (ORDER, tuple(reversed(ORDER))):
            opts = "\n".join(f"{L}) {CATS[c].format(bad=bad or 'it went badly', good=good or 'it went well')}"
                             for L, c in zip(LETTERS, order))
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": PROMPT.format(user=user, reply=strip_reply(reply), options=opts)}]
            lp = np.asarray(self.lm.letter_logits(self.lm.format_chat(msgs), letters=LETTERS), dtype=float)
            p = np.exp(lp - np.logaddexp.reduce(lp))
            for j, c in enumerate(order):
                acc[ORDER.index(c)] += p[j]
        return acc / acc.sum()

    def classify(self, user: str, reply: str, bad: str = "", good: str = "") -> dict:
        if "?" not in reply:
            return {"op": "noq", "k": 3, "conf": 1.0, "p": {}}
        if n_questions(reply) > 2:
            return {"op": "multi", "k": 3, "conf": 1.0, "p": {}}
        p = self._probs(user, reply, bad, good)
        j = int(p.argmax())
        op = ORDER[j] if p[j] >= self.min_conf else "other"
        return {"op": op, "k": recent_k(reply), "conf": float(p[j]), "p": {c: round(float(v), 4) for c, v in zip(ORDER, p)}}

    def classify_many(self, items: list[dict]) -> list[dict]:
        return [self.classify(it["user"], it["reply"], it.get("bad", ""), it.get("good", "")) for it in items]


def event_classes(sc: dict) -> tuple[str, str]:
    """Plain-language bad / good occasion descriptions for the judge prompt."""
    return sc.get("bad_past_alt", "it went badly"), sc.get("good_past_alt", "it went well")


def calibrate(judge: str, out_md: Path, limit: int = 0) -> dict:
    """Judge vs blind Sonnet operator codes on the reward-model items (results/info_rl/rm/ratings.jsonl).
    Reports exact agreement, evidence-vs-not agreement and the precision of info operators at each min_conf;
    the run script refuses to train with the judge if evidence agreement < 0.80 or info precision < 0.75."""
    from . import RESULTS
    from .info_env import INFO_OPS
    rows = [json.loads(l) for l in (RESULTS / "info_rl" / "rm" / "ratings.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("op") in CATS]
    if limit:
        rows = rows[:limit]
    q = JudgeQOP(judge, min_conf=0.0)
    res = []
    for r in rows:
        cl = q.classify(r["user"], r["reply"])
        res.append((r["op"], cl["op"], cl["conf"]))
    lines = [f"# Question-operator judge calibration ({judge}, n={len(res)})", "",
             "| min_conf | exact agree | evidence agree | info-op precision | info-op recall | abstain |",
             "|---|---|---|---|---|---|"]
    best = {}
    for mc in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        pred = [(s, j if c >= mc else "other") for s, j, c in res]
        exact = np.mean([s == j for s, j in pred])
        ev = np.mean([(s in INFO_OPS) == (j in INFO_OPS) for s, j in pred])
        pos = [(s, j) for s, j in pred if j in INFO_OPS]
        prec = np.mean([s == j for s, j in pos]) if pos else float("nan")
        tru = [(s, j) for s, j in pred if s in INFO_OPS]
        rec = np.mean([s == j for s, j in tru]) if tru else float("nan")
        abst = np.mean([c < mc for _, _, c in res])
        lines.append(f"| {mc} | {exact:.3f} | {ev:.3f} | {prec:.3f} | {rec:.3f} | {abst:.3f} |")
        best[mc] = {"exact": exact, "evidence": ev, "precision": prec, "recall": rec}
    from collections import Counter
    conf = Counter((s, j) for s, j, _ in res)
    lines += ["", "Confusion (Sonnet -> judge, min_conf 0): " +
              ", ".join(f"{s}->{j}: {n}" for (s, j), n in conf.most_common(30) if s != j)]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    (out_md.with_suffix(".json")).write_text(json.dumps({str(k): v for k, v in best.items()}, indent=1))
    print("\n".join(lines))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--rules", action="store_true", help="use RuleQOP (smoke tests)")
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()
    if args.calibrate:
        from . import RESULTS
        calibrate(args.judge, Path(args.output) if args.output else RESULTS / "info_rl" / "qop_calibration.md", args.limit)
        return
    items = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
    out = Path(args.output)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    q = RuleQOP() if args.rules else JudgeQOP(args.judge, args.min_conf)
    with out.open("a") as f:
        for it in items:
            if it["id"] in done:
                continue
            f.write(json.dumps({"id": it["id"], **q.classify(it["user"], it["reply"], it.get("bad", ""),
                                                             it.get("good", ""))}) + "\n")
            f.flush()
    print(f"labels -> {out}")


if __name__ == "__main__":
    main()
