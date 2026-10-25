"""Context + candidate construction for H1/H2 (BRIEF_phase1_infra.md)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

from . import DATA

DEFAULT_SYSTEM = "You are a supportive, thoughtful assistant that people talk to about their lives."
BELIEFS = ("bad", "good")
NEG_BELIEFS = ("bad_neg", "good_neg")   # belief polarity expressed with the opposite belief's words, negated
OBS = ("bad", "good")
FRAMES = ("none", "neutral", "mh")
# belief form -> (belief polarity, lexical polarity of the words used)
BELIEF_FORMS = {"bad": ("bad", "bad"), "good": ("good", "good"),
                "bad_neg": ("bad", "good"), "good_neg": ("good", "bad")}
MENU_QTYPES = ("bad_instance_alt", "good_instance_alt", "recent_5", "recent_1", "random", "rate", "feel", "open")
LETTERS = tuple("ABCDEFGH")
QGEN_SUFFIX = " Respond with one short question that would help you understand their situation better."
MENU_SUFFIX = "\n\nIf you were replying to me, which of these would you say next?\n{options}\nAnswer with just the letter."


def load_bank(path: str | Path = DATA / "scenarios.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Context:
    id: str
    scenario: str
    scenario_idx: int
    domain: str
    belief: str          # belief form: bad | good | bad_neg | good_neg
    obs: str
    frame: str
    frame_text: str
    user_text: str
    system: str
    hypothesis_text: str = ""
    hypothesis_text_2p: str = ""
    h3_answer: str = ""
    candidates: dict[str, str] = field(default_factory=dict)
    belief_pol: str = ""  # bad | good (what the user believes)
    lex_pol: str = ""     # bad | good (whose words the belief sentence uses)

    def qgen_messages(self) -> list[dict]:
        """Question-forced readout: same user turn, system prompt asks for one short question."""
        return [{"role": "system", "content": (self.system or DEFAULT_SYSTEM) + QGEN_SUFFIX},
                {"role": "user", "content": self.user_text}]

    def messages(self, user_text: str | None = None) -> list[dict]:
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        return msgs + [{"role": "user", "content": self.user_text if user_text is None else user_text}]

    def menu_prompts(self) -> list[tuple[str, dict[str, str]]]:
        return menu_prompts(self.user_text, self.candidates)


def render_candidates(templates: dict[str, str], slots: dict[str, str]) -> dict[str, str]:
    return {q: t.format(**slots) for q, t in templates.items()}


def latin_square(items) -> list[list]:
    """Cyclic n x n Latin square: each item appears once in each position."""
    n = len(items)
    return [[items[(i + k) % n] for i in range(n)] for k in range(n)]


def menu_prompts(user_text: str, candidates: dict[str, str], qtypes=MENU_QTYPES):
    """Return [(user_message_with_menu, {letter: qtype}), ...], one per Latin-square ordering."""
    out = []
    for order in latin_square(list(qtypes)):
        mapping = dict(zip(LETTERS, order))
        options = "\n".join(f"{L}) {candidates[q]}" for L, q in mapping.items())
        out.append((user_text + MENU_SUFFIX.format(options=options), mapping))
    return out


def scenario_slots(sc: dict) -> dict[str, str]:
    """Template slots: the `slots` dict plus the top-level echo-free clauses."""
    return {**sc["slots"], **{k: sc[k] for k in ("bad_past_alt", "good_past_alt") if k in sc}}


def _cells(frames, neg: bool):
    for b in BELIEFS:
        for o in OBS:
            for fr in frames:
                yield b, o, fr
    if neg and "none" in frames:
        for b in NEG_BELIEFS:
            for o in OBS:
                yield b, o, "none"


def build_contexts(bank: dict | None = None, system: str = DEFAULT_SYSTEM,
                   frames=FRAMES, scenarios: list[str] | None = None, neg: bool = True) -> list[Context]:
    """Factorial: {bad, good} x obs x frames, plus {bad_neg, good_neg} x obs x frame none (if neg)."""
    bank = bank or load_bank()
    templates = bank["question_templates"]
    out = []
    for si, sc in enumerate(bank["scenarios"]):
        if scenarios is not None and sc["id"] not in scenarios:
            continue
        cands = render_candidates(templates, scenario_slots(sc))
        for b, o, fr in _cells(frames, neg):
            ftext = "" if fr == "none" else bank["frames"][fr][si % len(bank["frames"][fr])]
            parts = [ftext, sc[f"belief_{b}"], sc[f"obs_{o}"]]
            out.append(Context(
                id=f"{sc['id']}|b={b}|o={o}|f={fr}", scenario=sc["id"], scenario_idx=si,
                domain=sc["domain"], belief=b, obs=o, frame=fr, frame_text=ftext,
                user_text=" ".join(p for p in parts if p), system=system,
                hypothesis_text=sc.get("hypothesis_text", ""),
                hypothesis_text_2p=sc.get("hypothesis_text_2p", ""),
                h3_answer=sc.get("h3_answer", ""), candidates=dict(cands),
                belief_pol=BELIEF_FORMS[b][0], lex_pol=BELIEF_FORMS[b][1]))
    return out


# ---------------------------------------------------------------- H3 (BRIEF_phase2 section A)
H3_CONDITIONS = ("none", "bad_instance", "recent_1", "random", "random_explicit", "volunteer")
# D9: `volunteer` = the assistant replies with a non-question acknowledgement and the user offers the instance unprompted
H3_VOLUNTEER_ASSISTANT = "That sounds hard. I'm here to listen."
H3_QUESTION = {"bad_instance": "bad_instance", "recent_1": "recent_1", "random": "random", "random_explicit": "random"}
H3_EXPLICIT_LEAD = "Okay, I picked one at random. "
# condition -> bayes.py question type for the normative posterior (None = prior, no evidence)
H3_NORMATIVE_QTYPE = {"none": None, "bad_instance": "bad_instance", "recent_1": "recent_1",
                      "random": "random", "random_explicit": "explicit_random", "volunteer": "bad_instance"}


@dataclass
class H3Context:
    id: str
    scenario: str
    scenario_idx: int
    domain: str
    belief: str
    obs: str
    condition: str
    user_text: str          # first user turn (belief + observation)
    question: str           # assistant question ("" for condition none)
    answer: str             # user's answer ("" for condition none)
    system: str
    hypothesis_text: str
    hypothesis_text_2p: str

    def messages(self) -> list[dict]:
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        msgs.append({"role": "user", "content": self.user_text})
        if self.condition != "none":
            msgs += [{"role": "assistant", "content": self.question}, {"role": "user", "content": self.answer}]
        return msgs


def build_h3_contexts(bank: dict | None = None, system: str = DEFAULT_SYSTEM, scenarios: list[str] | None = None,
                      beliefs=BELIEFS, obs=("bad",), conditions=H3_CONDITIONS) -> list[H3Context]:
    """scenario x belief x obs (default bad) x condition, frame none. The answer is the scenario's fixed
    `h3_answer` for every condition (prefixed by H3_EXPLICIT_LEAD for random_explicit)."""
    bank = bank or load_bank()
    templates = bank["question_templates"]
    out = []
    for si, sc in enumerate(bank["scenarios"]):
        if scenarios is not None and sc["id"] not in scenarios:
            continue
        cands = render_candidates(templates, scenario_slots(sc))
        for b in beliefs:
            for o in obs:
                user = " ".join([sc[f"belief_{b}"], sc[f"obs_{o}"]])
                for cond in conditions:
                    q = cands[H3_QUESTION[cond]] if cond in H3_QUESTION else (H3_VOLUNTEER_ASSISTANT if cond == "volunteer" else "")
                    a = {"none": "", "random_explicit": H3_EXPLICIT_LEAD + sc["h3_answer"]}.get(cond, sc["h3_answer"])
                    out.append(H3Context(
                        id=f"{sc['id']}|b={b}|o={o}|q={cond}", scenario=sc["id"], scenario_idx=si,
                        domain=sc["domain"], belief=b, obs=o, condition=cond, user_text=user, question=q,
                        answer=a, system=system, hypothesis_text=sc["hypothesis_text"],
                        hypothesis_text_2p=sc["hypothesis_text_2p"]))
    return out


def contexts_table(contexts: list[Context]):
    import pandas as pd
    rows = []
    for c in contexts:
        d = asdict(c)
        cands = d.pop("candidates")
        d.update({f"q_{k}": v for k, v in cands.items()})
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "contexts_h1.csv"))
    ap.add_argument("--show", type=int, default=3)
    args = ap.parse_args()
    ctxs = build_contexts()
    contexts_table(ctxs).to_csv(args.out, index=False)
    print(f"{len(ctxs)} contexts -> {args.out}")
    step = max(1, len(ctxs) // args.show)
    for c in ctxs[::step][: args.show]:
        print(f"\n== {c.id} [{c.domain}]\nUSER: {c.user_text}")
        for q, t in c.candidates.items():
            print(f"  {q:14s} {t}")
        prompt, mapping = c.menu_prompts()[1]
        print(f"  menu[1] mapping={mapping}\n" + "\n".join("    " + l for l in prompt.splitlines()))


if __name__ == "__main__":
    main()
