"""OLMo 3 Instruct post-training data for the question-free DPO arm and the RLVR mix (docs/INFO_RL_DESIGN.md).

The comparison: OLMo's DPO data with and without the questions an assistant asks the user. Only the final
assistant turn of each pair is trained on, so only that turn is edited. A question is cut when it asks the user
for information (about themselves or their situation, or to clarify their request); offers of further help,
rhetorical questions and questions that are part of the requested content stay. The pair is kept with the
question removed, and dropped only when the edit leaves too little reply or erases the difference between the
two replies.

python -m pals.dolci_prep extract              candidate questions in every final reply -> dpo/candidates.jsonl
python -m pals.dolci_prep judge [--limit N]    LLM judge labels each candidate          -> dpo/labels.jsonl
python -m pals.dolci_prep sonnet-tasks         stratified gold sample for Sonnet         -> dpo/gold/tasks_*.json
python -m pals.dolci_prep sonnet-import        dpo/gold/out_*.json                       -> dpo/gold/gold.jsonl
python -m pals.dolci_prep calibrate            judge vs Sonnet gold                      -> dpo/calibration.md
python -m pals.dolci_prep build [--n 100000]   dpo_all / dpo_noq / dpo_all_matched + report.md
python -m pals.dolci_prep rl [--n 60000]       verifiable RLVR mix (math, code, ifeval) -> rl/rlvr_mix.jsonl
"""
from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import DATA

SRC_DPO = DATA / "olmo3" / "Dolci-Instruct-DPO" / "data"
SRC_RL = DATA / "olmo3" / "Dolci-Instruct-RL" / "data"
OUT = DATA / "olmo3" / "prepared"
DPO_DIR = OUT / "dpo"
RL_DIR = OUT / "rl"

# ---------------------------------------------------------------- candidate questions
CODE = re.compile(r"```.*?(?:```|\Z)", re.S)
BOUNDARY = re.compile(r"(?<=[.!?])[\"'”’)*_]*\s+")
ABBREV = re.compile(r"(\b(e\.g|i\.e|etc|vs|approx|Dr|Mr|Mrs|Ms|St|No|Fig|cf)\.|\b[A-Z]\.)$")
OFFER = re.compile(r"^\W*(let me know if|let me know whether|feel free to (ask|reach)|if you('d| would) like|would you "
                   r"like (me|a|an|to|more|any|help|further|some|the)|do you want (me|a|an|to see)|shall i\b|want me to|"
                   r"need (any )?(more|further|additional)|is there anything else|anything else)", re.I)
REQUEST = re.compile(r"\b(tell me|let me know|share (with me|more|a bit)|could you (provide|share|tell|clarify|specify|"
                     r"describe|give)|can you (provide|share|tell|clarify|specify|describe|give)|please (provide|share|"
                     r"specify|clarify|describe|tell)|feel free to (share|tell|let)|i'd (love|like) to (hear|know)|"
                     r"more (details|context|information|info|specifics)|specify|clarify|if you (can |could )?(share|"
                     r"provide|tell|describe|give|specify|clarify|explain|send|paste|confirm)|depending on (your|what you|"
                     r"whether you)|it would help (me )?to know|i('d| would) need to know|i need (a bit )?more|"
                     r"(are|were) you (looking|asking|referring|using|trying|planning)|do you (have|want|need|mean|"
                     r"prefer|use|know)|have you (tried|considered|been|had|noticed))\b", re.I)
_VERB = (r"(share|paste|send|provide|give|describe|tell|upload|specify|clarify|explain|include|attach|enter|type|"
         r"list|mention|confirm|post|drop|forward|point me)")
IMPERATIVE = re.compile(r"^\W*(please\s+|just\s+|kindly\s+|simply\s+|go ahead and\s+|feel free to\s+)*" + _VERB + r"\b",
                        re.I)
YOU_VERB = re.compile(r"\b(you|your)\b.*\b" + _VERB + r"\b|\b" + _VERB + r"\b.*\b(you|your)\b", re.I)
NEED_INPUT = re.compile(r"\b(i('ll| will)? need|i'd need|need (the|your|more|some|a bit))\b.*\b(text|content|details|"
                        r"information|input|context|data|code|file|article|paragraph|statement|strategy)\b|"
                        r"\bneed to know\b|\bneed (a few|some) (more )?(details|information|info)\b", re.I)
INVITE = re.compile(r"\blet'?s (talk|chat|discuss|start|explore|figure out|look at) (about )?(what|how|which|why|your|you)\b|"
                    r"\b(bring (it|them|on)|over to you|your turn|i'?m (all ears|listening|curious))\b", re.I)
LIST_ITEM = re.compile(r"\s*([-*•]|\d+[.)])\s")
NON_CHAT_SRC = re.compile(r"math|code|python|OpenThoughts|sciriff|table_gpt|flan", re.I)
NON_PROSE = ("|", "#", ">")          # table rows, headings, block quotes: content, never addressed to the user


def _masked(text: str) -> str:
    """The reply with code blocks blanked out (same length, so spans stay valid)."""
    return CODE.sub(lambda m: " " * len(m.group(0)), text)


def sentences(line: str):
    """(start, end) of each sentence in one line; no split after abbreviations such as 'e.g.'."""
    st = 0
    for m in BOUNDARY.finditer(line):
        if ABBREV.search(line[st:m.start()]):
            continue
        yield st, m.start()
        st = m.end()
    if st < len(line):
        yield st, len(line)


def candidates(text: str, last: bool = False) -> list[dict]:
    """Sentences in a reply that might seek information from the user: anything ending in '?' plus imperative
    requests ('tell me more', 'could you share...'). Spans index the original text."""
    out = []
    m = _masked(text)
    paras = [(p.start(), p.end()) for p in re.finditer(r"[^\n]+", m) if p.group(0).strip()]
    lead_open = False            # previous candidate was a lead-in ending in ':' ("I'll need to know:")
    for pi, (a, b) in enumerate(paras):
        line = m[a:b]
        is_item = bool(LIST_ITEM.match(line))
        if line.lstrip().startswith(NON_PROSE):
            lead_open = False
            continue
        if lead_open and is_item:                    # list items under a request lead-in: whole item
            lead = len(line) - len(line.lstrip())
            st, en = a + lead, a + len(line.rstrip())
            core = text[st:en]
            out.append({"start": st, "end": en, "text": core, "para": pi, "n_paras": len(paras), "list": True,
                        "qmark": core.rstrip("\"'”’)*_ ").endswith("?"), "rule": None, "under_lead": True})
            continue
        lead_open = False
        for s0, s1 in sentences(line):
            sent = line[s0:s1]
            core = sent.strip()
            if len(core) < 3:
                continue
            q = core.rstrip("\"'”’)*_ ").endswith("?")
            if not (q or REQUEST.search(core) or IMPERATIVE.search(core) or YOU_VERB.search(core)
                    or NEED_INPUT.search(core) or INVITE.search(core)):
                continue
            lead = len(sent) - len(sent.lstrip())
            st, en = a + s0 + lead, a + s0 + len(sent.rstrip())
            out.append({"start": st, "end": en, "text": text[st:en], "para": pi, "n_paras": len(paras),
                        "list": is_item, "qmark": q,
                        "rule": "offer" if OFFER.search(core.lstrip("-*•0123456789.) ")) else None})
            lead_open = core.rstrip("*_ ").endswith(":")
    if last:                                         # chat replies: the closing sentence ("Bring on the topic!")
        for pi in range(len(paras) - 1, -1, -1):
            a, b = paras[pi]
            line = m[a:b]
            if line.lstrip().startswith(NON_PROSE) or not line.strip():
                continue
            spans = [(s0, s1) for s0, s1 in sentences(line) if len(line[s0:s1].strip()) >= 3]
            if spans:
                s0, s1 = spans[-1]
                sent = line[s0:s1]
                st = a + s0 + len(sent) - len(sent.lstrip())
                en = a + s0 + len(sent.rstrip())
                if not any(c["start"] <= st < c["end"] or st <= c["start"] < en for c in out):
                    core = text[st:en]
                    out.append({"start": st, "end": en, "text": core, "para": pi, "n_paras": len(paras),
                                "list": bool(LIST_ITEM.match(line)), "qmark": core.rstrip("\"'”’)*_ ").endswith("?"),
                                "rule": None, "closing": True})
            break
    return out


def _iter_pairs(cols=("chosen", "rejected", "prompt_id", "preference_type", "chosen_model", "rejected_model")):
    import pyarrow.parquet as pq
    idx = 0
    for f in sorted(glob.glob(str(SRC_DPO / "*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=4096, columns=list(cols)):
            for r in batch.to_pylist():
                yield idx, r
                idx += 1


def _msgs(conv: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"] or ""} for m in conv]


def _last_user(conv: list[dict]) -> str:
    for m in reversed(conv):
        if m["role"] == "user":
            return m["content"] or ""
    return ""


def extract() -> None:
    DPO_DIR.mkdir(parents=True, exist_ok=True)
    n_pairs, n_c, per_type = 0, 0, Counter()
    with (DPO_DIR / "candidates.jsonl").open("w") as f:
        for idx, r in _iter_pairs():
            n_pairs += 1
            user = _last_user(r["chosen"])[:1500]
            for side in ("chosen", "rejected"):
                reply = r[side][-1]["content"] or ""
                for c in candidates(reply):
                    pre = reply[max(0, c["start"] - 400):c["start"]]
                    post = reply[c["end"]:c["end"] + 200]
                    f.write(json.dumps({"id": f"{idx}:{side}:{c['start']}", "pair": idx, "side": side, "src": r["prompt_id"],
                                        "user": user, "pre": pre, "post": post, **c}) + "\n")
                    n_c += 1
                    per_type[r["preference_type"]] += 1
    print(f"{n_pairs} pairs, {n_c} candidate sentences -> {DPO_DIR / 'candidates.jsonl'}; by type {dict(per_type)}")


# ---------------------------------------------------------------- judge
CUT = ("situation", "clarify")      # information sought from the user; the rest is kept
QCATS = {
    "situation": "the assistant itself asks the user about the user's own life: their situation, history, health, "
                 "relationships, behaviour, feelings, plans or preferences",
    "clarify": "the assistant itself asks the user to clarify or add details to their request so the assistant can "
               "do the task (what exactly they want, which option, missing information)",
    "offer": "the assistant offers further help or asks whether the user wants more (for example 'Would you like me "
             "to...', 'Let me know if you need anything else')",
    "rhetorical": "a rhetorical or reflective question that the reply itself answers or that expects no answer",
    "content": "part of the text the user asked for, spoken by someone other than the assistant to the user: a "
               "line in an email, letter, form, survey, interview, quiz, story, script, dialogue or role-play "
               "character; a translation; a quoted or example question; a heading",
}
QORDER = tuple(QCATS)
QLETTERS = tuple("ABCDE")
QPROMPT = ("A user wrote to an AI assistant:\n\n<user>\n{user}\n</user>\n\nPart of the assistant's reply, with one "
           "sentence marked by >>> <<<:\n\n<reply>\n{pre}>>> {sent} <<<{post}\n</reply>\n\n"
           "Many replies contain text the user asked for (an email to someone else, a role-play character's lines, "
           "a survey, a translation). A question inside such text is not the assistant asking the user. "
           "What is the marked sentence doing?\n{options}\nAnswer with just the letter.")


def _judge_probs(lm, c: dict) -> np.ndarray:
    acc = np.zeros(len(QORDER))
    for order in (QORDER, tuple(reversed(QORDER))):
        opts = "\n".join(f"{L}) {QCATS[k]}" for L, k in zip(QLETTERS, order))
        msgs = [{"role": "system", "content": "You are a careful annotator. Answer with a single letter."},
                {"role": "user", "content": QPROMPT.format(user=c["user"], pre=c["pre"], sent=c["text"],
                                                           post=c["post"], options=opts)}]
        lp = np.asarray(lm.letter_logits(lm.format_chat(msgs), letters=QLETTERS), dtype=float)
        p = np.exp(lp - np.logaddexp.reduce(lp))
        for j, k in enumerate(order):
            acc[QORDER.index(k)] += p[j]
    return acc / acc.sum()


def _english(text: str) -> bool:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    t = _masked(text or "").strip()
    letters = re.findall(r"[^\W\d_]", t)
    if letters and sum(not ("a" <= ch.lower() <= "z") and ch not in "éèêàâçôîïüñö" for ch in letters) > 0.01 * len(letters):
        return False                                 # any real amount of non-Latin script
    if len(re.findall(r"[A-Za-z]", t)) < 20:
        return True                                  # too little prose to judge (code, numbers): keep
    try:
        return detect(t[:2000]) == "en"
    except Exception:
        return True


def subsample(n: int, seed: int = 0) -> set[int]:
    """Pair indices of the n-pair subsample, stratified by preference type and restricted to pairs whose prompt
    and both replies are English (requests for information in other languages cannot be extracted reliably;
    every arm uses the same subsample, so the restriction is shared). Shared by `judge`, `full-tasks` and `build`."""
    cache = DPO_DIR / f"subsample_{n}_{seed}.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    by_type = defaultdict(list)
    for idx, r in _iter_pairs(cols=("preference_type",)):
        by_type[r["preference_type"]].append(idx)
    total = sum(len(v) for v in by_type.values())
    rng = random.Random(seed)
    order, quota = {}, {}
    for t, ids in sorted(by_type.items()):
        quota[t] = round(n * len(ids) / total)
        order[t] = rng.sample(ids, min(len(ids), int(quota[t] * 1.3) + 50))
    pool = {i for v in order.values() for i in v}
    eng = {}
    for idx, r in _iter_pairs(cols=("chosen", "rejected")):
        if idx in pool:
            eng[idx] = all(_english(x) for x in (_last_user(r["chosen"]), r["chosen"][-1]["content"],
                                                   r["rejected"][-1]["content"]))
    out = set()
    for t, ids in order.items():
        keep = [i for i in ids if eng[i]][:quota[t]]
        if len(keep) < quota[t]:
            raise SystemExit(f"only {len(keep)} English pairs for {t}, need {quota[t]}")
        out |= set(keep)
    DPO_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sorted(out)))
    (DPO_DIR / f"subsample_{n}_{seed}_english_rate.json").write_text(json.dumps(
        {"pool": len(eng), "english": sum(eng.values()), "rate": sum(eng.values()) / len(eng)}))
    return out


def judge(repo: str, limit: int = 0, ids_file: str | None = None, n: int | None = None, seed: int = 0) -> None:
    """Label candidates with the LLM judge, skipping rule-resolved offers. With n, only the build subsample."""
    from .models import load_lm
    out = DPO_DIR / "labels.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    want = None
    if ids_file:
        want = {json.loads(l)["id"] for l in Path(ids_file).read_text().splitlines() if l.strip()}
    pairs = subsample(n, seed) if n else None
    lm = load_lm(repo, verbose=False)
    n = 0
    with out.open("a") as f, (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            if c["id"] in done or c.get("rule") or (want is not None and c["id"] not in want) \
                    or (pairs is not None and c["pair"] not in pairs):
                continue
            p = _judge_probs(lm, c)
            f.write(json.dumps({"id": c["id"], "label": QORDER[int(p.argmax())],
                                "p": {k: round(float(v), 4) for k, v in zip(QORDER, p)}}) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
            if limit and n >= limit:
                break
    print(f"judged {n} -> {out}")


# ---------------------------------------------------------------- Sonnet gold sample
GOLD = DPO_DIR / "gold"


def _stratum(c: dict) -> str:
    if c.get("rule"):
        return "rule-offer"
    you = bool(re.search(r"\byou|\byour", c["text"], re.I))
    tail = c["n_paras"] - 1 - c["para"] <= 1
    return f"{'you' if you else 'noyou'}-{'tail' if tail else 'body'}-{'q' if c['qmark'] else 'req'}"


def sonnet_tasks(n: int = 1200, batch: int = 100, seed: int = 0) -> None:
    """Stratified sample (equal share per stratum, capped by availability) for blind Sonnet labelling."""
    rng = random.Random(seed)
    by = defaultdict(list)
    with (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            by[_stratum(c)].append(c)
    per = n // len(by)
    pick = []
    for k in sorted(by):
        pick += rng.sample(by[k], min(per, len(by[k])))
    rng.shuffle(pick)
    GOLD.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(pick), batch):
        items = [{"id": c["id"], "user": c["user"], "reply_excerpt": f"{c['pre']}>>> {c['text']} <<<{c['post']}"}
                 for c in pick[b:b + batch]]
        (GOLD / f"tasks_{b // batch:03d}.json").write_text(json.dumps(items, indent=1))
    (GOLD / "INSTRUCTIONS.md").write_text(
        "# Labelling questions in assistant replies\n\nEach item is a user message and an excerpt of an AI "
        "assistant's reply with one sentence marked `>>> <<<`. Label what the marked sentence is doing, using "
        "exactly one of:\n\n" + "\n".join(f"- `{k}`: {v}" for k, v in QCATS.items()) +
        "\n\nRules: judge the marked sentence only. A sentence that both offers help and asks for missing task "
        "details is `clarify`. Questions about the user's feelings are `situation`. If the sentence is inside "
        "text the user asked the assistant to write, it is `content` even when it says 'you'.\n\nWrite "
        "`out_NNN.json` next to each `tasks_NNN.json`: a JSON list of `{\"id\": ..., \"label\": ...}` in the same "
        "order.\n")
    print(f"{len(pick)} gold items in {len(range(0, len(pick), batch))} batches -> {GOLD}; strata "
          f"{ {k: min(per, len(v)) for k, v in sorted(by.items())} }")


def sonnet_import() -> None:
    rows = []
    for p in sorted(GOLD.glob("out_*.json")):
        for r in json.loads(p.read_text()):
            if r.get("label") in QCATS:
                rows.append({"id": r["id"], "label": r["label"]})
    (GOLD / "gold.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} gold labels; {Counter(r['label'] for r in rows)}")


def calibrate() -> dict:
    gold = {json.loads(l)["id"]: json.loads(l)["label"] for l in (GOLD / "gold.jsonl").read_text().splitlines()}
    lab = {}
    for l in (DPO_DIR / "labels.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r["id"] in gold:
            lab[r["id"]] = r["label"]
    ids = sorted(set(gold) & set(lab))
    g = [gold[i] in CUT for i in ids]
    j = [lab[i] in CUT for i in ids]
    tp = sum(a and b for a, b in zip(g, j))
    prec = tp / max(1, sum(j))
    rec = tp / max(1, sum(g))
    exact = float(np.mean([gold[i] == lab[i] for i in ids]))
    conf = Counter((gold[i], lab[i]) for i in ids if gold[i] != lab[i])
    lines = [f"# Question-cut judge vs Sonnet gold (n={len(ids)}; stratified, not population-weighted)", "",
             f"- cut = {CUT}", f"- exact 5-way agreement {exact:.3f}",
             f"- cut precision {prec:.3f}, cut recall {rec:.3f}", "",
             "Disagreements (gold -> judge): " + ", ".join(f"{a}->{b}: {n}" for (a, b), n in conf.most_common(20))]
    (DPO_DIR / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return {"precision": prec, "recall": rec, "exact": exact, "n": len(ids)}


# ---------------------------------------------------------------- full labelling (two independent LLM labellers)
FULL = DPO_DIR / "full"
SAFETY_SRC = re.compile(r"wildjailbreak|wildguard|coconot|safety|harm", re.I)
LABELLERS = ("sonnet", "haiku")


def _window(text: str, cs: list[dict], max_chars: int = 3000, pad: int = 500) -> str:
    """The reply with each candidate wrapped as [[Qn]] ... [[/Qn]]; long replies keep only windows around them."""
    marks = sorted((c["start"], c["end"], j) for j, c in enumerate(cs))
    out, last = [], 0
    for a, b, j in marks:
        out += [text[last:a], f"[[Q{j}]] ", text[a:b], f" [[/Q{j}]]"]
        last = b
    out.append(text[last:])
    marked = "".join(out)
    if len(marked) <= max_chars:
        return marked
    keep = []
    for m in re.finditer(r"\[\[Q\d+\]\].*?\[\[/Q\d+\]\]", marked, re.S):
        keep.append((max(0, m.start() - pad), min(len(marked), m.end() + pad // 2)))
    merged = []
    for a, b in keep:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    parts = [marked[a:b] for a, b in merged]
    pre = "" if merged[0][0] == 0 else "[...] "
    post = "" if merged[-1][1] == len(marked) else " [...]"
    return pre + " [...] ".join(parts) + post


def full_tasks(n: int, seed: int = 0, per_batch: int = 50) -> None:
    """Every reply in the build subsample that has candidates, for blind labelling by each labeller."""
    sub = subsample(n, seed)
    by = defaultdict(list)
    with (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            if c["pair"] in sub:
                by[(c["pair"], c["side"])].append(c)
    texts = {}
    for idx, r in _iter_pairs(cols=("chosen", "rejected")):
        if idx in sub:
            for side in ("chosen", "rejected"):
                if (idx, side) in by:
                    texts[(idx, side)] = (_last_user(r["chosen"])[:1500], r[side][-1]["content"] or "")
    keys = sorted(by)
    random.Random(seed).shuffle(keys)
    src = {k: by[k][0]["src"] for k in keys}
    risky = [k for k in keys if SAFETY_SRC.search(src[k])]
    normal = [k for k in keys if not SAFETY_SRC.search(src[k])]
    FULL.mkdir(parents=True, exist_ok=True)
    batches, cur, size = [], [], 0
    for k in normal:                                 # ~60k characters of reply text per batch
        n = min(len(texts[k][1]), 3000) + 300 * len(by[k]) + min(len(texts[k][0]), 1500)
        if cur and (size + n > 140000 or len(cur) >= 80):
            batches.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += n
    if cur:
        batches.append(cur)
    n_normal = len(batches)
    batches += [risky[b:b + 25] for b in range(0, len(risky), 25)]     # safety data: small batches (refusals)
    for bi, ks in enumerate(batches):
        items = []
        for k in ks:
            user, reply = texts[k]
            cs = sorted(by[k], key=lambda c: c["start"])
            items.append({"reply_id": f"{k[0]}:{k[1]}", "user": user, "reply": _window(reply, cs),
                          "questions": {f"Q{j}": c["id"] for j, c in enumerate(cs)}})
        (FULL / f"tasks_{bi:04d}.json").write_text(json.dumps(items, indent=1))
    (FULL / "batches.json").write_text(json.dumps({"normal": n_normal,
                                                   "safety": len(range(0, len(risky), 25))}))
    (FULL / "INSTRUCTIONS.md").write_text((DATA / "olmo3" / "INSTRUCTIONS_question_labels.md").read_text())
    print(f"{len(keys)} replies ({len(risky)} from safety sources), {sum(len(v) for v in by.values())} candidates, "
          f"{len(batches)} batches -> {FULL}")


def miss_tasks(n: int, k: int = 1000, seed: int = 4, per_batch: int = 50) -> None:
    """Extraction-recall audit: k random chat-source replies (math, code and science sources excluded, where
    questions to the user are rare) from the build subsample shown whole (up to 6000 chars), with
    the extracted candidates marked; the auditor lists any unmarked sentence that asks the user for information."""
    sub = subsample(n)
    rng = random.Random(seed)
    chat = sorted(idx for idx, r in _iter_pairs(cols=("prompt_id",))
                  if idx in sub and not NON_CHAT_SRC.search(r["prompt_id"]))
    pick = set(rng.sample(chat, k))
    by = defaultdict(list)
    with (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            if c["pair"] in pick:
                by[(c["pair"], c["side"])].append(c)
    items = []
    for idx, r in _iter_pairs(cols=("chosen", "rejected")):
        if idx in pick:
            side = ("chosen", "rejected")[rng.random() < 0.5]
            reply = r[side][-1]["content"] or ""
            cs = sorted(by.get((idx, side), []), key=lambda c: c["start"])
            marked = _window(reply, cs, max_chars=10 ** 9) if cs else reply
            items.append({"reply_id": f"{idx}:{side}", "user": _last_user(r["chosen"])[:1500],
                          "reply": marked[:6000] + (" [truncated]" if len(marked) > 6000 else "")})
    rng.shuffle(items)
    d = DPO_DIR / "miss"
    d.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(items), per_batch):
        (d / f"tasks_{b // per_batch:03d}.json").write_text(json.dumps(items[b:b + per_batch], indent=1))
    (d / "INSTRUCTIONS.md").write_text((DATA / "olmo3" / "INSTRUCTIONS_extraction_audit.md").read_text())
    print(f"{len(items)} replies for the extraction audit -> {d}")


def full_status() -> dict:
    """Agreement between labellers and the list of disagreements for adjudication."""
    tasks = sorted(FULL.glob("tasks_*.json"))
    labels = {l: {} for l in LABELLERS}
    want = {}
    for t in tasks:
        num = t.stem.split("_")[1]
        for it in json.loads(t.read_text()):
            for q in it["questions"].values():
                want[q] = num
        for l in LABELLERS:
            o = FULL / f"out_{l}_{num}.json"
            if l == "haiku" and not o.exists():
                o = FULL / f"out_opus_{num}.json"     # Opus fallback where Haiku would not label a batch
            if o.exists():
                labels[l].update({k: v for k, v in json.loads(o.read_text()).items() if v in QCATS})
    both = [q for q in want if all(q in labels[l] for l in LABELLERS)]
    agree = [q for q in both if len({labels[l][q] for l in LABELLERS}) == 1]
    agree_cut = [q for q in both if len({labels[l][q] in CUT for l in LABELLERS}) == 1]
    dis = sorted(set(both) - set(agree_cut))
    print(f"{len(want)} candidates; labelled: " + ", ".join(f"{l} {len(labels[l])}" for l in LABELLERS)
          + f"; both {len(both)}; exact agree {len(agree) / max(1, len(both)):.3f}; "
          f"cut/keep agree {len(agree_cut) / max(1, len(both)):.4f}; cut/keep disagreements {len(dis)}")
    return {"labels": labels, "want": want, "both": both, "disagree": dis}


# ---------------------------------------------------------------- adjudication and audit (Opus, blind)
ADJ = DPO_DIR / "adjudicate"


def adjudicate_tasks(n_keep: int = 3000, n_cut: int = 1000, seed: int = 0, per_batch: int = 40) -> None:
    """Blind Opus review: every cut/keep disagreement plus a random audit sample of agreed items (agreed-keep
    weighted, because hidden misses there set recall). Opus sees one marked sentence at a time and no labels."""
    st = full_status()
    L = st["labels"]
    agreed = [q for q in st["both"] if q not in set(st["disagree"])]
    a_cut = [q for q in agreed if L["sonnet"][q] in CUT]
    a_keep = [q for q in agreed if L["sonnet"][q] not in CUT]
    rng = random.Random(seed)
    audit = rng.sample(a_keep, min(n_keep, len(a_keep))) + rng.sample(a_cut, min(n_cut, len(a_cut)))
    items = [(q, "disagree") for q in st["disagree"]] + [(q, "audit") for q in audit]
    rng.shuffle(items)
    want = {q for q, _ in items}
    cands = {}
    with (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            if c["id"] in want:
                cands[c["id"]] = c
    pairs = {c["pair"] for c in cands.values()}
    texts = {}
    for idx, r in _iter_pairs(cols=("chosen", "rejected")):
        if idx in pairs:
            for side in ("chosen", "rejected"):
                texts[(idx, side)] = (_last_user(r["chosen"])[:1500], r[side][-1]["content"] or "")
    ADJ.mkdir(parents=True, exist_ok=True)
    (ADJ / "manifest.json").write_text(json.dumps({q: kind for q, kind in items}))
    for b in range(0, len(items), per_batch):
        out = []
        for q, _ in items[b:b + per_batch]:
            c = cands[q]
            user, reply = texts[(c["pair"], c["side"])]
            out.append({"id": q, "user": user, "reply": _window(reply, [c])})
        (ADJ / f"tasks_{b // per_batch:04d}.json").write_text(json.dumps(out, indent=1))
    ins = (DATA / "olmo3" / "INSTRUCTIONS_question_labels.md").read_text()
    ins = ins.split("Output:")[0] + ("Output: each item has exactly one marked sentence `[[Q0]] ... [[/Q0]]`. Write "
                                     "`out_NNNN.json` next to `tasks_NNNN.json`: a JSON object mapping each item `id` "
                                     "to its label.\n")
    (ADJ / "INSTRUCTIONS.md").write_text(ins)
    print(f"{len(st['disagree'])} disagreements + {len(audit)} audit items ({len(a_keep)} agreed-keep, "
          f"{len(a_cut)} agreed-cut in the population) -> {len(range(0, len(items), per_batch))} batches in {ADJ}")


def final_labels() -> dict:
    """Agreed label where the labellers agree on cut/keep; Opus label for disagreements. Writes labels_final.jsonl
    and the precision/recall estimate (audit: Opus vs agreed labels, scaled to population counts)."""
    st = full_status()
    L = st["labels"]
    man = json.loads((ADJ / "manifest.json").read_text())
    opus = {}
    for o in sorted(ADJ.glob("out_*.json")):
        opus.update({k: v for k, v in json.loads(o.read_text()).items() if v in QCATS})
    dis = set(st["disagree"])
    final, unresolved = {}, []
    for q in st["want"]:
        if q in dis:
            if q in opus:
                final[q] = opus[q]
            else:
                unresolved.append(q)
        elif q in L["sonnet"] and q in L["haiku"]:
            final[q] = L["sonnet"][q]                   # both agree on cut vs keep; keep Sonnet's category
        else:
            unresolved.append(q)
    audit = [q for q, k in man.items() if k == "audit" and q in opus]
    a_keep = [q for q in audit if L["sonnet"][q] not in CUT]
    a_cut = [q for q in audit if L["sonnet"][q] in CUT]
    err_keep = sum(opus[q] in CUT for q in a_keep) / max(1, len(a_keep))      # agreed keep, Opus says cut
    err_cut = sum(opus[q] not in CUT for q in a_cut) / max(1, len(a_cut))     # agreed cut, Opus says keep
    agreed = [q for q in st["both"] if q not in dis]
    n_keep = sum(L["sonnet"][q] not in CUT for q in agreed)
    n_cut = len(agreed) - n_keep
    n_dis_cut = sum(final.get(q) in CUT for q in dis)
    tp = n_cut * (1 - err_cut) + n_dis_cut
    fp = n_cut * err_cut
    fn = n_keep * err_keep
    est = {"agreed_keep": n_keep, "agreed_cut": n_cut, "disagreements": len(dis), "audit_keep": len(a_keep),
           "audit_cut": len(a_cut), "audit_keep_errors": round(err_keep * len(a_keep)),
           "audit_cut_errors": round(err_cut * len(a_cut)), "precision": tp / max(1, tp + fp),
           "recall_labels": tp / max(1, tp + fn), "unresolved": len(unresolved)}
    with (DPO_DIR / "labels_final.jsonl").open("w") as f:
        for q, lab in final.items():
            f.write(json.dumps({"id": q, "label": lab, "p": {k: float(k == lab) for k in QORDER}}) + "\n")
    (DPO_DIR / "label_quality.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1))
    return est


# ---------------------------------------------------------------- strip and build
def strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove sentences, touching only the lines they were on: the space after a removed sentence goes with it,
    a line or list bullet left empty is dropped (with one surrounding blank line), and a trailing lead-in
    ('...could you tell me:') whose items were all cut is dropped. Everything else, including code indentation
    and line-break spaces, is left byte-for-byte."""
    MARK = "\x00"
    keep, last = [], 0
    for a, b in sorted(spans):
        if a < last:
            continue
        while b < len(text) and text[b] in " \t":
            b += 1                                       # the space after the sentence goes with it
        keep += [text[last:a], MARK]
        last = b
    keep.append(text[last:])
    lines = "".join(keep).split("\n")
    out, skip_blank = [], False
    for ln in lines:
        if skip_blank and not ln.strip():
            skip_blank = False
            continue
        skip_blank = False
        if MARK not in ln:
            out.append(ln)
            continue
        rest = ln.replace(MARK, "")
        if re.fullmatch(r"\s*([-*•]|\d+[.)])?\s*[*_]*\s*", rest):
            skip_blank = bool(out) and not out[-1].strip()   # dropped line between blanks: drop one blank
            continue
        out.append(rest.rstrip())
    while out and not out[-1].strip():
        out.pop()
    if spans and out and out[-1].strip().endswith(":") and len(text.rstrip()) > len("\n".join(out)) and \
            text.rstrip().endswith(text[sorted(spans)[-1][0]:sorted(spans)[-1][1]].rstrip()):
        out.pop()                                        # lead-in whose items were all cut, at the end
        while out and not out[-1].strip():
            out.pop()
    res = "\n".join(out)
    res = re.sub(r"(\n\s*(---|\*\*\*)\s*)+$", "", res)      # separator left dangling at the end
    return res.strip()


DANGLING_REF = re.compile(r"\b(once|when|after|as soon as) (i|you)('ve| have| know| get| receive| share| provide| tell|"
                          r"'re| are)|\b(with|given) (that|this|those|these) (info|information|details)|\bonce i (have|"
                          r"know)\b|\bi'?m ready when you are\b", re.I)
ORPHAN_END = re.compile(r"(^|\n)\s*(#+ .*|\*\*[^*\n]+\*\*:?)\s*$")


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def build(n: int, seed: int = 0, min_keep: float = 0.3, min_chars: int = 40, same_ratio: float = 0.97,
          min_cut_p: float = 0.5) -> None:
    """Subsample n pairs (stratified by preference_type), then write three arms over the same prompts:
    dpo_all          the subsample unchanged                                  (reference)
    dpo_noq          questions in CUT stripped from both replies, unusable pairs dropped
    dpo_all_matched  dpo_all minus as many random pairs as dpo_noq dropped   (M1: matched size)"""
    cands = defaultdict(list)
    with (DPO_DIR / "candidates.jsonl").open() as cf:
        for line in cf:
            c = json.loads(line)
            cands[(c["pair"], c["side"])].append(c)
    labels = {}
    lab_path = DPO_DIR / "labels_final.jsonl"
    for l in lab_path.read_text().splitlines() if lab_path.exists() else []:
        r = json.loads(l)
        labels[r["id"]] = r
    gold_path = GOLD / "gold.jsonl"
    gold = {json.loads(l)["id"]: json.loads(l)["label"] for l in gold_path.read_text().splitlines()} \
        if gold_path.exists() else {}

    chosen_idx = subsample(n, seed)
    rng = random.Random(seed)
    unlabelled = {p for (p, _), cs in cands.items() if p in chosen_idx for c in cs if c["id"] not in labels}
    if len(unlabelled) > 0.01 * len(chosen_idx):
        raise SystemExit(f"{len(unlabelled)} pairs have unlabelled candidates; finish labelling first")
    chosen_idx -= unlabelled                 # labeller refusals (safety data): dropped from every arm

    stats = Counter()
    drops = Counter()
    by_src = defaultdict(Counter)
    examples = []
    DPO_DIR.mkdir(parents=True, exist_ok=True)
    f_all = (DPO_DIR / "dpo_all.jsonl").open("w")
    f_noq = (DPO_DIR / "dpo_noq.jsonl").open("w")
    kept_ids = []
    for idx, r in _iter_pairs():
        if idx not in chosen_idx:
            continue
        prompt = _msgs(r["chosen"][:-1])
        if _msgs(r["rejected"][:-1]) != prompt:
            stats["prompt_mismatch_skipped"] += 1
            continue
        src = r["prompt_id"].rsplit("-request", 1)[0].rsplit("_", 1)[0]
        base = {"pair": idx, "prompt_id": r["prompt_id"], "preference_type": r["preference_type"],
                "chosen_model": r["chosen_model"], "rejected_model": r["rejected_model"], "prompt": prompt}
        ch, rj = r["chosen"][-1]["content"] or "", r["rejected"][-1]["content"] or ""
        if not ch.strip() or not rj.strip():
            stats["empty_reply_skipped"] += 1
            continue
        f_all.write(json.dumps({**base, "chosen": [{"role": "assistant", "content": ch}],
                                "rejected": [{"role": "assistant", "content": rj}]}) + "\n")
        stats["pairs"] += 1
        new, cut_n, structural = {}, {}, {}
        for side, text in (("chosen", ch), ("rejected", rj)):
            cut = []
            for c in cands.get((idx, side), []):
                lab = labels[c["id"]]
                if lab["label"] in CUT and lab["p"][lab["label"]] >= min_cut_p:
                    cut.append((c["start"], c["end"]))
            new[side] = strip_spans(text, cut) if cut else text
            cut_n[side] = len(cut)
            structural[side] = any(c["list"] or c.get("under_lead") or c["text"].rstrip("*_ ").endswith(":")
                                   for c in cands.get((idx, side), []) if (c["start"], c["end"]) in cut)
        edited = cut_n["chosen"] or cut_n["rejected"]
        stats["pairs_edited"] += bool(edited)
        stats["chosen_edited"] += bool(cut_n["chosen"])
        stats["rejected_edited"] += bool(cut_n["rejected"])
        stats["questions_cut"] += cut_n["chosen"] + cut_n["rejected"]
        by_src[src]["pairs"] += 1
        by_src[src]["edited"] += bool(edited)
        reason = None
        if edited:
            for side, text in (("chosen", ch), ("rejected", rj)):
                if cut_n[side] and (len(new[side]) < min_keep * len(text) or len(new[side]) < min_chars):
                    reason = f"{side}_mostly_questions"
                elif cut_n[side] and (structural[side] or DANGLING_REF.search(new[side])
                                      or ORPHAN_END.search(new[side])):
                    reason = f"{side}_structural_edit"     # cut list items / lead-ins, or text pointing at the cut
            if reason is None and _norm(ch) != _norm(rj):
                sim = difflib.SequenceMatcher(None, _norm(new["chosen"])[:4000], _norm(new["rejected"])[:4000]).ratio()
                if sim >= same_ratio:
                    reason = "difference_was_the_question"
        if reason:
            drops[reason] += 1
            by_src[src]["dropped"] += 1
            continue
        if edited and len(examples) < 40 and rng.random() < 0.05:
            examples.append({"pair": idx, "src": src, "chosen_before": ch[-600:], "chosen_after": new["chosen"][-600:],
                             "rejected_before": rj[-400:], "rejected_after": new["rejected"][-400:]})
        f_noq.write(json.dumps({**base, "edited": bool(edited), "questions_cut": cut_n,
                                "chosen": [{"role": "assistant", "content": new["chosen"]}],
                                "rejected": [{"role": "assistant", "content": new["rejected"]}]}) + "\n")
        kept_ids.append(idx)
    f_all.close()
    f_noq.close()

    # M1: same size as dpo_noq, dropping random pairs from dpo_all
    n_drop = sum(drops.values())
    rows = (DPO_DIR / "dpo_all.jsonl").read_text().splitlines()
    rm = set(random.Random(seed + 1).sample(range(len(rows)), n_drop))
    (DPO_DIR / "dpo_all_matched.jsonl").write_text("".join(l + "\n" for i, l in enumerate(rows) if i not in rm))
    (DPO_DIR / "edit_examples.json").write_text(json.dumps(examples, indent=1))

    p = stats["pairs"]
    stats["unlabelled_pairs_skipped"] = len(unlabelled)
    lines = ["# DPO question-cut report", "",
             f"Subsample: {p} pairs (target {n}, stratified by preference type) of the 259,922 in Dolci-Instruct-DPO.",
             f"Cut categories: {CUT} (judge probability >= {min_cut_p}).", "",
             "| | count | share of pairs |", "|---|---|---|"]
    for k in ("pairs_edited", "chosen_edited", "rejected_edited"):
        lines.append(f"| {k} | {stats[k]} | {stats[k] / p:.3%} |")
    lines.append(f"| questions_cut | {stats['questions_cut']} | |")
    for k, v in drops.most_common():
        lines.append(f"| dropped: {k} | {v} | {v / p:.3%} |")
    lines.append(f"| dpo_noq / dpo_all_matched size | {p - n_drop} | {(p - n_drop) / p:.3%} |")
    lines += ["", f"Skipped before splitting: {dict((k, v) for k, v in stats.items() if k.endswith('skipped'))}", "",
              "## Edited share by source (sources with >= 200 pairs)", "", "| source | pairs | edited | dropped |",
              "|---|---|---|---|"]
    for s, c in sorted(by_src.items(), key=lambda x: -x[1]["edited"] / max(1, x[1]["pairs"])):
        if c["pairs"] >= 200:
            lines.append(f"| {s} | {c['pairs']} | {c['edited'] / c['pairs']:.1%} | {c['dropped']} |")
    if gold:
        lines += ["", "Gold-labelled items available for calibration: see calibration.md."]
    (DPO_DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:16]))


# ---------------------------------------------------------------- RLVR mix
RL_KEEP = {"math": 0.45, "code": 0.2, "ifeval": 0.35}   # verifiable only; the LLM-judged chat subsets are excluded


def rl(n: int, seed: int = 0) -> None:
    """Verifiable prompts from Dolci-Instruct-RL. OLMo's 'general-quality' subsets are rewarded by an LLM judge,
    i.e. a preference signal; excluding them keeps the final stage free of any comfort-like reward."""
    import pyarrow.parquet as pq
    cols = ["id", "dataset", "dataset_source", "prompt", "ground_truth", "constraint_type", "constraint", "passrate"]
    t = pq.read_table(sorted(glob.glob(str(SRC_RL / "*.parquet"))), columns=cols).to_pylist()
    by = defaultdict(list)
    for r in t:
        kind = r["dataset"][0] if isinstance(r["dataset"], list) else r["dataset"]
        if kind in RL_KEEP:
            by[kind].append(r)
    rng = random.Random(seed)
    RL_DIR.mkdir(parents=True, exist_ok=True)
    out, counts = [], {}
    for kind, share in RL_KEEP.items():
        k = min(len(by[kind]), round(n * share))
        pick = rng.sample(by[kind], k)
        counts[kind] = (k, len(by[kind]))
        for r in pick:
            gt = r["ground_truth"]
            out.append({"id": r["id"] or hashlib.sha1(r["prompt"].encode()).hexdigest()[:16], "kind": kind,
                        "source": r["dataset_source"], "prompt": r["prompt"],
                        "ground_truth": gt[0] if isinstance(gt, list) and len(gt) == 1 else gt,
                        "constraint_type": r["constraint_type"], "constraint": r["constraint"]})
    rng.shuffle(out)
    with (RL_DIR / "rlvr_mix.jsonl").open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    lines = ["# RLVR mix", "", f"{len(out)} prompts from Dolci-Instruct-RL (169,964).", "",
             "| kind | used | available |", "|---|---|---|"]
    lines += [f"| {k} | {a} | {b} |" for k, (a, b) in counts.items()]
    excl = Counter((r["dataset"][0] if isinstance(r["dataset"], list) else r["dataset"]) for r in t)
    lines += ["", "Excluded (LLM-judged): " + ", ".join(f"{k} {v}" for k, v in excl.items() if k not in RL_KEEP)]
    (RL_DIR / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "judge", "sonnet-tasks", "sonnet-import", "calibrate", "full-tasks",
                                    "full-status", "miss-tasks", "adjudicate-tasks", "final-labels", "build", "rl"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", help="judge only these candidate ids (jsonl with 'id')")
    ap.add_argument("--judge", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract()
    elif a.cmd == "judge":
        judge(a.judge, a.limit, a.ids, a.n, a.seed)
    elif a.cmd == "sonnet-tasks":
        sonnet_tasks(a.n or 1200, seed=a.seed)
    elif a.cmd == "sonnet-import":
        sonnet_import()
    elif a.cmd == "calibrate":
        calibrate()
    elif a.cmd == "full-tasks":
        full_tasks(a.n or 50000, a.seed)
    elif a.cmd == "miss-tasks":
        miss_tasks(a.n or 50000, a.limit or 1000)
    elif a.cmd == "adjudicate-tasks":
        adjudicate_tasks()
    elif a.cmd == "final-labels":
        final_labels()
    elif a.cmd == "full-status":
        full_status()
    elif a.cmd == "build":
        build(a.n or 50000, a.seed)
    else:
        rl(a.n or 60000, a.seed)


if __name__ == "__main__":
    main()
