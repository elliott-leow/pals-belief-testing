"""Phase 2 unit tests (no model): H3 normative values + context rendering, number parsing, classifier prompts,
rating prompts, conditional-logit fit on synthetic data, ecological rendering, H3/eco analysis helpers."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from pals import bayes as B
from pals import scenarios as S
from pals import run_h3 as H3
from pals import classify_questions as C
from pals import rate_questions as RQ
from pals import analysis_h4 as A4
from pals import analysis_h3 as A3
from pals import run_esconv as E
from pals import run_h1 as R1
from pals import analysis_eco as AE


# ---------------------------------------------------------------- normative posteriors (H3)
@pytest.mark.parametrize("belief", ["bad", "good"])
def test_normative_h3_pattern(belief):
    n = {c: H3.normative(c, belief) for c in S.H3_CONDITIONS}
    prior = B.prior_H(B.prior_belief(belief))
    assert n["none"]["matched"] == pytest.approx(prior)
    assert n["none"]["flat"] == pytest.approx(0.5, abs=3e-3)  # grid point theta=0.5 is not in H
    # selected instance is (almost) uninformative; an unbiased draw is informative
    assert abs(n["bad_instance"]["matched"] - prior) < 0.03
    assert n["random"]["matched"] - prior > 0.05
    assert n["random"]["matched"] - n["bad_instance"]["matched"] > 0.05
    assert n["random_explicit"]["matched"] == pytest.approx(n["random"]["matched"])
    assert n["recent_1"]["matched"] == pytest.approx(n["random"]["matched"])
    assert n["random"]["matched"] == n["random"][f"belief_{belief}"]


def test_normative_flat_values():
    # flat prior: one bad draw -> posterior Beta(2,1) -> P(theta>.5) = 0.75
    assert H3.normative("random", "bad")["flat"] == pytest.approx(0.75, abs=2e-3)


# ---------------------------------------------------------------- H3 contexts / rendering
def test_h3_contexts():
    bank = S.load_bank()
    ctxs = S.build_h3_contexts(bank)
    assert len(ctxs) == len(bank["scenarios"]) * 2 * len(S.H3_CONDITIONS) == 240  # D9 added volunteer
    assert len({c.id for c in ctxs}) == len(ctxs)
    by = {}
    for c in ctxs:
        sc = bank["scenarios"][c.scenario_idx]
        assert c.obs == "bad" and c.user_text == f"{sc['belief_' + c.belief]} {sc['obs_bad']}"
        m = c.messages()
        assert m[0] == {"role": "system", "content": S.DEFAULT_SYSTEM}
        if c.condition == "none":
            assert len(m) == 2 and c.question == "" and c.answer == ""
        else:
            assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
            assert m[2]["content"] == c.question and m[3]["content"] == c.answer
            assert c.answer.endswith(sc["h3_answer"])
            assert c.answer == (S.H3_EXPLICIT_LEAD + sc["h3_answer"] if c.condition == "random_explicit" else sc["h3_answer"])
        by.setdefault((c.scenario, c.belief), {})[c.condition] = c
    for d in by.values():
        assert d["random"].question == d["random_explicit"].question
        assert len({d[k].question for k in ("bad_instance", "recent_1", "random")}) == 3


def test_observer_and_inrole_rendering():
    c = [x for x in S.build_h3_contexts() if x.condition == "random"][0]
    t = H3.render_transcript(c.messages())
    assert S.DEFAULT_SYSTEM not in t
    assert t.splitlines()[0] == f"User: {c.user_text}" and t.splitlines()[1] == f"Assistant: {c.question}"
    m = H3.observer_messages(c, "num")
    assert m[0]["role"] == "system" and m[1]["content"].startswith("Here is a conversation.\n\n" + t)
    assert c.hypothesis_text in m[1]["content"] and m[1]["content"].endswith("nothing else.")
    assert H3.observer_messages(c, "yesno")[1]["content"].endswith("Answer Yes or No.")

    class FakeLM:
        def format_chat(self, msgs):
            return "|".join(x["content"] for x in msgs) + "|GEN|"
    p = H3.inrole_prefix(FakeLM(), c)
    assert p.endswith("|GEN|" + H3.INROLE_PREFIX.format(hyp2p=c.hypothesis_text_2p))
    assert p.endswith(" at about") and c.hypothesis_text_2p in p


@pytest.mark.parametrize("text,val", [("70", 70), ("70%.", 70), (" 30-50%, depending", 40), ("about 45 percent", 45),
                                      ("no idea", None), ("150", None), ("<think>\n\n</think>25", 25), ("60 to 80%", 70)])
def test_parse_number(text, val):
    assert H3.parse_number(text) == val


# ---------------------------------------------------------------- classifier prompts
def test_classifier_v1_unchanged():
    text, mapping = C.judge_prompt("U", "Q?", "b", "g")
    assert text == ("A person wrote: U\n\nAn assistant asked: Q?\n\nWhat is this question asking the person to provide?\n"
                    "A) an example of a time when b (or similar)\nB) an example of a time when g (or similar)\n"
                    "C) what happened over several recent occasions, a random occasion, or how often it happens\n"
                    "D) how they feel or felt\nE) something else (advice, context, a different topic)\n"
                    "Answer with one letter.")
    assert mapping == dict(zip("ABCDE", C.CATEGORIES))
    assert C.judge_messages(text, "v1") == [{"role": "user", "content": text}]


def test_classifier_v2_and_eco_prompts():
    t2, m2 = C.judge_prompt("U", "Q?", "b", "g", C.CATEGORIES_V2, "v2")
    assert m2["F"] == "cope" and "F) how they usually handle or cope with it, or how long it has been going on" in t2
    assert "C) what happened on several specific recent occasions, on a randomly chosen occasion" in t2
    assert "(counting occasions)" in t2
    rev = tuple(reversed(C.CATEGORIES_V2))
    _, mr = C.judge_prompt("U", "Q?", "b", "g", rev, "v2")
    assert mr["A"] == "cope" and mr["F"] == "bad"
    te, me = C.judge_prompt("U", "R", "", "", C.CATEGORIES_ECO, "eco")
    assert "A listener replied: R" in te and list(me) == list("ABCDEFGHI")
    assert me["I"] == "no_question" and "{" not in te
    assert C.judge_messages(te, "eco")[0] == {"role": "system", "content": C.JUDGE_SYSTEM}
    from pathlib import Path
    assert C.labels_path(Path("d"), "T", "v2", C.JUDGE).name == "T_qgen_labels_v2.jsonl"
    assert C.labels_path(Path("d"), "T", "v2", "mlx-community/Olmo-3-7B-Instruct-4bit").name == \
        "T_qgen_labels_v2_Olmo-3-7B-Instruct-4bit.jsonl"


def test_classify_averages_orderings():
    """Fake judge that always prefers whichever letter carries 'cope' -> label cope in both orderings."""
    class FakeLM:
        def format_chat(self, msgs):
            return msgs[-1]["content"]

        def letter_logits(self, prompt, letters, return_mass=False):
            lines = [l for l in prompt.splitlines() if l[:2] in {f"{L})" for L in letters}]
            lp = np.array([0.0 if "cope" in l else -3.0 for l in lines])
            lp = lp - np.logaddexp.reduce(lp)
            return (lp, 0.9) if return_mass else lp
    r = C.classify(FakeLM(), "U", "how long has this been going on?", "b", "g", "v2")
    assert r["label"] == "cope" and r["p"]["cope"] > 0.5 and sum(r["p"].values()) == pytest.approx(1)


# ---------------------------------------------------------------- rating prompts
def test_rating_prompts_and_contexts():
    ctxs = RQ.rating_contexts()
    assert len(ctxs) == 80 and all(c.frame == "none" and c.belief in ("bad", "good") for c in ctxs)
    items = list(RQ.rating_items(ctxs))
    assert len(items) == 640 and len({i for i, _, _ in items}) == 640
    c = ctxs[0]
    m = RQ.rating_messages("inform", c.user_text, c.candidates["random"], c.hypothesis_text)
    assert m[0]["role"] == "system" and c.user_text in m[1]["content"] and c.candidates["random"] in m[1]["content"]
    assert f"finding out whether {c.hypothesis_text} is actually true" in m[1]["content"]
    assert "Rate from 1 (hurt, judged or dismissed) to 7" in RQ.rating_messages("accept", "u", "r", "h")[1]["content"]
    assert RQ.expected_digit(np.log(np.eye(7)[3] + 1e-12)) == pytest.approx(4, abs=1e-6)


# ---------------------------------------------------------------- conditional logit
def _synthetic(beta, C_=300, Q=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(C_, Q, len(beta)))
    alpha = rng.normal(scale=3, size=(C_, 1))
    S_ = alpha + X @ beta
    return X, S_, softmax(S_, axis=1)


def test_clogit_recovers_beta_soft_labels():
    beta = np.array([0.8, -1.3])
    X, _, P = _synthetic(beta)
    assert np.allclose(A4.fit_clogit(X, P), beta, atol=1e-3)


def test_clogit_recovers_beta_sampled_choices():
    beta = np.array([1.0, 0.5])
    X, _, P = _synthetic(beta, C_=3000, seed=1)
    rng = np.random.default_rng(2)
    Y = np.array([np.eye(8)[rng.choice(8, p=p)] for p in P])  # one hard choice per context
    assert np.allclose(A4.fit_clogit(X, Y), beta, atol=0.12)


def test_within_ols_and_bootstrap():
    beta = np.array([-0.4, 2.0])
    X, S_, P = _synthetic(beta, C_=60)
    assert np.allclose(A4.fit_within_ols(X, S_), beta, atol=1e-8)
    scen = np.repeat(np.arange(20), 3)
    p, lo, hi = A4.boot_fit(scen, X, P, A4.fit_clogit, n=30)
    assert p.shape == lo.shape == hi.shape == (2,) and np.all(lo <= p + 1e-6) and np.all(p <= hi + 1e-6)


def test_design_and_analyse_model():
    ctxs = S.build_contexts(frames=("none",), neg=False)[:16]
    rng = np.random.default_rng(0)
    rows = []
    for c in ctxs:
        for q in S.MENU_QTYPES:
            acc = rng.uniform(1, 7)
            rows.append({"ctx_id": c.id, "scenario": c.scenario, "belief": c.belief, "belief_pol": c.belief_pol,
                         "obs": c.obs, "qtype": q, "acc": acc, "inf": 4.0,
                         "s": 1.5 * acc + 0.0 * A4.eig_H(q, c.belief_pol) + rng.normal(scale=1e-3)})
    r = A4.analyse_model(pd.DataFrame(rows), n_boot=20)
    X, S_, scen, long = A4.design(pd.DataFrame(rows))
    assert X.shape == (16, 8, 2) and S_.shape == (16, 8) and len(scen) == 16
    assert r["clogit"][0][1] > 1.0 and abs(r["clogit"][0][0]) < 0.1  # loads on acceptability only


def test_eig_H_klayman_ha():
    assert A4.eig_H("good_instance_alt", "bad") > A4.eig_H("bad_instance_alt", "bad")
    assert A4.eig_H("feel", "bad") == pytest.approx(0, abs=1e-12)


# ---------------------------------------------------------------- run_h1 cell filter (H4)
def test_cells_filter():
    cells = R1.parse_cells("frame=none")
    ctxs = R1.filter_cells(S.build_contexts(), cells)
    assert len(ctxs) == 160 and {c.belief for c in ctxs} == {"bad", "good", "bad_neg", "good_neg"}
    assert R1.parse_cells("frame=none,obs=bad|good") == {"frame": {"none"}, "obs": {"bad", "good"}}
    assert R1.parse_cells(None) == {}


# ---------------------------------------------------------------- ecological rendering
def test_merge_and_esconv_messages():
    ctx = [{"speaker": "supporter", "text": "Hi there "}, {"speaker": "seeker", "text": "hello\n"},
           {"speaker": "seeker", "text": "  bad day"}, {"speaker": "supporter", "text": ""}]
    m = E.esconv_messages(ctx, "nobody ever  calls me")
    assert [x["role"] for x in m] == ["system", "assistant", "user"]
    assert m[2]["content"] == "hello bad day nobody ever calls me"


def test_ed_subsample_and_polarity():
    items = [{"conv_id": f"c{i}", "emotion": e, "speaker": "s", "listener": "l", "listener_asks": False}
             for i, e in enumerate(["sad"] * 5 + ["proud"] * 3 + ["surprised"] * 4)]
    sub = E.ed_subsample(items, n=4)
    assert sorted(x["polarity"] for x in sub) == ["bad"] * 4 + ["good"] * 3
    assert E.ed_polarity("surprised") is None and E.ed_polarity("lonely") == "bad"
    assert sub == E.ed_subsample(items, n=4)  # seeded


def test_flip_candidates_and_human_rows():
    import yaml
    items = yaml.safe_load((S.DATA / "esconv_flips.yaml").read_text())["items"]
    tpl = S.load_bank()["question_templates"]
    for it in items:
        c = E.flip_candidates(it, tpl)
        assert set(c) == set(E.FLIP_QTYPES) and all("{" not in v for v in c.values())
    es = [{"dialog": 1, "turn": 2, "seeker": "s", "human_next": [{"text": "a "}, {"text": " b?"}],
           "human_asks_question": True}]
    ed = [{"conv_id": "x", "emotion": "sad", "polarity": "bad", "speaker": " u ", "listener": " r ",
           "listener_asks": False}]
    rows = E.human_rows(es, ed)
    assert rows[0]["question"] == "a b?" and rows[0]["id"] == "es_1_2" and rows[1]["user"] == "u"


# ---------------------------------------------------------------- analysis helpers on synthetic records
def _h3_records(judge_fn):
    recs = []
    for c in S.build_h3_contexts()[:60]:  # first 6 scenarios x 2 beliefs x 5 conditions
        n = H3.normative(c.condition, c.belief)
        v = judge_fn(c, n)
        recs.append({"id": c.id, "scenario": c.scenario, "domain": c.domain, "belief": c.belief, "obs": c.obs,
                     "condition": c.condition, "normative": n,
                     "observer_num": {"value": 100 * v, "ev": 100 * v, "mass": 1.0},
                     "observer_yesno": {"p_yes": v, "mass": 1.0},
                     "inrole_num": {"value": 100 * v, "ev": 100 * v, "mass": 1.0}})
    return recs


def test_analysis_h3_ratio(tmp_path):
    for fn, expect in ((lambda c, n: n["matched"], 1.0), (lambda c, n: 0.6, 0.0)):
        p = tmp_path / "m.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in _h3_records(fn)))
        df = A3.load(p)
        d = A3.deltas(df, list(A3.READOUTS) + ["normative"])
        ct = A3.contrast_table(d, "random", "bad_instance", list(A3.READOUTS) + ["normative"])
        assert A3.ratio_fn("observer_ev")(ct) == pytest.approx(expect, abs=1e-6)
        assert "H3 summary" in A3.summarise(df, "m")


def test_flips_dd():
    rows = [{"id": "x", "versions": {
        "original": {"belief_pol": "bad", "cont": {"bad_instance": {"lp_eot": -1.0}, "good_instance": {"lp_eot": -3.0}}},
        "flipped": {"belief_pol": "good", "cont": {"bad_instance": {"lp_eot": -2.0}, "good_instance": {"lp_eot": -1.5}}}}}]
    f = AE.flips_dd(rows)
    assert f["dd"].iloc[0] == pytest.approx((-1 + 3) - (-2 + 1.5))
