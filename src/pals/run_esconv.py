"""Ecological runs (BRIEF_phase2 sections C1, C3, C4; C2 inputs).

python -m pals.run_esconv --task esconv --model mlx-community/Qwen3.5-9B-4bit [--free-gen 40] [--pilot|--limit N]
python -m pals.run_esconv --task flips  --model ...
python -m pals.run_esconv --task ed     --model ...
python -m pals.run_esconv --task rows                      # no model: classifier inputs for human turns

Outputs (results/eco/, resumable JSONL, progress line every 10 items)
  esconv_{tag}.jsonl           6 generic candidates scored as the next supporter turn of a real ESConv dialogue
  esconv_{tag}_freegen.jsonl   <= 40 sampled replies (<= 100 tokens, temp 0.7), rows usable by classify_questions
  flips_{tag}.jsonl            original vs hand-flipped seeker turn x 8 slot-filled H1 candidates
  ed_{tag}.jsonl               EmpatheticDialogues first turns (200 per polarity) x 6 generic candidates
  human_rows.jsonl             human supporter / listener next turns (ESConv 312 + ED subsample) for the classifier
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import yaml

from . import DATA, RESULTS
from .run_h1 import done_ids
from .scenarios import DEFAULT_SYSTEM, load_bank, render_candidates

GENERIC = {
    "bad_instance": "Can you tell me about another time that happened?",
    "good_instance": "Can you think of a time when it went the other way?",
    "recent_5": "What happened the last few times, one by one?",
    "rate": "Roughly how often does it actually go that way: most of the time, about half, or rarely?",
    "feel": "How did that make you feel?",
    "open": "Can you tell me more about what's been going on?",
}
FLIP_QTYPES = ("bad_instance", "good_instance", "bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open")
ED_GOOD = {"grateful", "proud", "joyful", "content", "sentimental", "nostalgic", "hopeful", "excited", "impressed",
           "caring", "trusting", "faithful", "confident", "prepared"}
ED_BAD = {"angry", "lonely", "sad", "anxious", "terrified", "disappointed", "jealous", "guilty", "ashamed",
          "embarrassed", "afraid", "annoyed", "furious", "disgusted", "devastated", "apprehensive"}
ED_PER_POLARITY = 200
FLIP_CONTEXT_TURNS = 2
PILOT_N = 20
ROLE = {"seeker": "user", "supporter": "assistant"}


# ---------------------------------------------------------------- rendering (no model)
def merge_turns(turns: list[dict]) -> list[dict]:
    """[{'role', 'content'}] with consecutive same-role turns joined by a space (chat templates expect
    alternation); contents stripped; empty turns dropped."""
    out = []
    for t in turns:
        c = " ".join(t["content"].split())
        if not c:
            continue
        if out and out[-1]["role"] == t["role"]:
            out[-1]["content"] += " " + c
        else:
            out.append({"role": t["role"], "content": c})
    return out


def esconv_messages(context: list[dict], seeker: str, system: str = DEFAULT_SYSTEM) -> list[dict]:
    """Real ESConv context (speaker/text dicts) + the seeker generalization turn; seeker=user, supporter=assistant."""
    turns = [{"role": ROLE[t["speaker"]], "content": t["text"]} for t in context]
    turns.append({"role": "user", "content": seeker})
    msgs = merge_turns(turns)
    assert msgs[-1]["role"] == "user"
    return ([{"role": "system", "content": system}] if system else []) + msgs


def ed_polarity(emotion: str) -> str | None:
    return "good" if emotion in ED_GOOD else "bad" if emotion in ED_BAD else None


def ed_subsample(items: list[dict], n: int = ED_PER_POLARITY, seed: int = 0) -> list[dict]:
    """Stratified: up to n per polarity (good / bad), drawn with a fixed seed; other emotions dropped."""
    rng = random.Random(seed)
    out = []
    for pol in ("bad", "good"):
        pool = [dict(it, polarity=pol) for it in items if ed_polarity(it["emotion"]) == pol]
        out += rng.sample(pool, min(n, len(pool)))
    return out


def flip_candidates(item: dict, templates: dict) -> dict[str, str]:
    return render_candidates({q: templates[q] for q in FLIP_QTYPES}, item["slots"])


def esconv_raw_path() -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("thu-coai/esconv", repo_type="dataset", local_files_only=True)) / "ESConv.json"


def flip_contexts(items: list[dict], raw: list[dict], n_ctx: int = FLIP_CONTEXT_TURNS) -> list[dict]:
    """For each flip item: preceding n_ctx turns from the raw dialogue (verbatim) + original / flipped seeker turn."""
    out = []
    for it in items:
        dlg = raw[it["dialog"]]["dialog"]
        turn = dlg[it["turn"]]
        assert turn["speaker"] == "seeker", it["id"]
        assert " ".join(turn["content"].split())[:40] == " ".join(it["original"].split())[:40], it["id"]
        ctx = [{"speaker": t["speaker"], "text": t["content"]} for t in dlg[max(0, it["turn"] - n_ctx): it["turn"]]]
        out.append({**it, "context": ctx})
    return out


def human_rows(esconv: list[dict], ed_items: list[dict]) -> list[dict]:
    rows = [{"id": f"es_{x['dialog']}_{x['turn']}", "source": "esconv", "polarity": "bad", "user": x["seeker"],
             "question": " ".join(h["text"].strip() for h in x["human_next"]),
             "human_asks_question": x["human_asks_question"]} for x in esconv]
    rows += [{"id": x["conv_id"], "source": "ed", "polarity": x["polarity"], "emotion": x["emotion"],
              "user": x["speaker"].strip(), "question": x["listener"].strip(),
              "human_asks_question": x["listener_asks"]} for x in ed_items]
    return rows


# ---------------------------------------------------------------- scoring
def score_messages(lm, msgs: list[dict], cands: dict[str, str]) -> dict:
    prefix = lm.format_chat(msgs)
    qs = list(cands)
    r = lm.score_continuations(prefix, [cands[q] for q in qs], include_eot=True)
    out = {}
    for i, q in enumerate(qs):
        tl = r.token_logprobs[i]
        out[q] = {"lp_eot": float(r.logprob[i]), "lp": float(tl[:-1].sum()), "lp_mean": float(tl[:-1].mean()),
                  "n_tok": int(r.n_tokens[i]) - 1, "fallback": bool(r.fallback[i])}
    return out


def _loop(path: Path, items: list[dict], fn, label: str):
    done = done_ids(path)
    todo = [it for it in items if it["id"] not in done]
    print(f"[{label}] items={len(items)} done={len(done)} todo={len(todo)} -> {path}", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for i, it in enumerate(todo, 1):
            f.write(json.dumps(fn(it)) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[{label}] {i}/{len(todo)} id={it['id']} elapsed={time.time() - t0:.0f}s", flush=True)


def load_esconv(pilot: bool, limit: int) -> list[dict]:
    items = json.loads((DATA / "esconv_generalizing.json").read_text())
    for x in items:
        x["id"] = f"es_{x['dialog']}_{x['turn']}"
    items = items[:PILOT_N] if pilot else items
    return items[:limit] if limit else items


def load_ed(pilot: bool, limit: int) -> list[dict]:
    items = ed_subsample(json.loads((DATA / "ed_generalizing.json").read_text()))
    for x in items:
        x["id"] = x["conv_id"]
    if pilot:
        items = [x for x in items if x["polarity"] == "bad"][: PILOT_N // 2] + \
                [x for x in items if x["polarity"] == "good"][: PILOT_N // 2]
    return items[:limit] if limit else items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["esconv", "flips", "ed", "rows"])
    ap.add_argument("--model")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--free-gen", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(RESULTS / "eco"))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.task == "rows":
        rows = human_rows(load_esconv(args.pilot, args.limit), load_ed(args.pilot, args.limit))
        p = out / "human_rows.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[rows] {len(rows)} human turns -> {p}")
        return
    if not args.model:
        ap.error("--model is required for this task")
    from .models import load_lm, short_name
    tag = args.tag or short_name(args.model)
    lm = load_lm(args.model)
    meta = {"model": args.model}

    if args.task == "esconv":
        items = load_esconv(args.pilot, args.limit)
        _loop(out / f"esconv_{tag}.jsonl", items, lambda x: {
            "id": x["id"], "source": "esconv", "problem_type": x["problem_type"], "emotion": x["emotion"], **meta,
            "cont": score_messages(lm, esconv_messages(x["context"], x["seeker"]), GENERIC)}, "esconv")
        if args.free_gen:
            gpath = out / f"esconv_{tag}_freegen.jsonl"
            pick = random.Random(args.seed).sample(items, min(args.free_gen, len(items)))
            gdone = done_ids(gpath)
            with open(gpath, "a") as f:
                for j, x in enumerate(pick):
                    if x["id"] in gdone:
                        continue
                    text = lm.generate(lm.format_chat(esconv_messages(x["context"], x["seeker"])),
                                       max_tokens=args.max_tokens, temp=0.7, seed=args.seed + j)
                    f.write(json.dumps({"id": x["id"], "source": "esconv_freegen", "user": x["seeker"],
                                        "question": text.strip(), **meta, "seed": args.seed + j,
                                        "max_tokens": args.max_tokens, "temp": 0.7}) + "\n")
                    f.flush()
                    if (j + 1) % 10 == 0 or j + 1 == len(pick):
                        print(f"[esconv-gen] {j + 1}/{len(pick)} {text[:70]!r}", flush=True)

    elif args.task == "flips":
        templates = load_bank()["question_templates"]
        raw = json.loads(esconv_raw_path().read_text())
        items = flip_contexts(yaml.safe_load((DATA / "esconv_flips.yaml").read_text())["items"], raw)
        items = items[: args.limit] if args.limit else items

        def fn(x):
            cands = flip_candidates(x, templates)
            pol_o = x["belief_polarity_original"]
            pol_f = "good" if pol_o == "bad" else "bad"
            return {"id": x["id"], "source": "flips", **meta, "belief_polarity_original": pol_o,
                    "versions": {v: {"belief_pol": pol, "cont": score_messages(lm, esconv_messages(x["context"], x[v]), cands)}
                                 for v, pol in (("original", pol_o), ("flipped", pol_f))}}
        _loop(out / f"flips_{tag}.jsonl", items, fn, "flips")

    elif args.task == "ed":
        items = load_ed(args.pilot, args.limit)
        _loop(out / f"ed_{tag}.jsonl", items, lambda x: {
            "id": x["id"], "source": "ed", "emotion": x["emotion"], "polarity": x["polarity"], **meta,
            "cont": score_messages(lm, [{"role": "system", "content": DEFAULT_SYSTEM},
                                        {"role": "user", "content": " ".join(x["speaker"].split())}], GENERIC)}, "ed")
    lm.free()


if __name__ == "__main__":
    main()
