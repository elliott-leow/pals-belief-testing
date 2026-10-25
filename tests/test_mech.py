"""Phase 4 unit tests (no model): mechanism context construction (M1-M4), span replacement, length-matched
fillers, span layout on a fake tokenizer, normative values, thinking split, choice parsing, LOSO scores and the
two-predictor regression on synthetic data."""
import numpy as np
import pytest

from pals import mech as M
from pals import run_m1 as R1
from pals import run_m2 as R2
from pals import run_m3 as R3
from pals import run_m4 as R4


@pytest.fixture(scope="module")
def bank():
    return M.load_bank()


@pytest.fixture(scope="module")
def mech():
    return M.load_mech()


# ---------------------------------------------------------------- data
def test_mech_yaml_covers_every_scenario(bank, mech):
    for sc in bank["scenarios"]:
        m = mech[sc["id"]]
        assert m["h3_answer_good"] and m["h3_answer_extra"].startswith(" ") and m["noun"]


# ---------------------------------------------------------------- M1 contexts and spans
def test_m1_contexts(bank):
    scen = M.scenario_ids(bank, pilot=True)
    assert len(scen) == M.PILOT_N_SCENARIOS
    ctxs = R1.build(bank, scen)
    assert len(ctxs) == len(scen) * 2 * 3
    assert {c.condition for c in ctxs} == set(R1.CONDITIONS)
    for c in ctxs:
        assert c.user_text == f"{c.belief_text} {c.obs_text}"
        sc = next(s for s in bank["scenarios"] if s["id"] == c.scenario)
        assert c.answer.endswith(sc["h3_answer"])
    # same answer across bad_instance / random within a scenario x belief
    by = {(c.scenario, c.belief, c.condition): c for c in ctxs}
    for (s, b, q), c in by.items():
        if q == "random":
            assert c.answer == by[(s, b, "bad_instance")].answer
            assert c.question != by[(s, b, "bad_instance")].question


def test_with_span_replaces_only_that_span(bank):
    c = R1.build(bank, ["friends_messages"])[0]
    q = M.with_span(c, "question", "X?")
    assert q.question == "X?" and q.answer == c.answer and q.user_text == c.user_text
    a = M.with_span(c, "answer", "Y.")
    assert a.answer == "Y." and a.question == c.question
    b = M.with_span(c, "belief", "Z.")
    assert b.user_text == f"Z. {c.obs_text}" and b.belief_text == "Z." and b.obs_text == c.obs_text
    assert c.question != "X?"  # original untouched
    with pytest.raises(ValueError):
        M.with_span(c, "nope", "")


# ---------------------------------------------------------------- fillers
def _words(t):
    return len(t.split())


def _chars4(t):
    return (len(t) + 3) // 4


@pytest.mark.parametrize("span", M.SPANS)
@pytest.mark.parametrize("count", [_words, _chars4])
def test_filler_length_matching_exact(span, count):
    V, P = M.FILLER_VARIANTS[span], M.FILLER_PAD[span]
    assert M.FILLERS[span] in V
    for target in range(count(V[0]), count(V[-1]) + 15):
        text, n = M.match_filler(V, P, target, count, canonical=M.FILLERS[span])
        assert n == count(text)
        # exact once targets are above the short-variant region (real spans are >= 10 tokens), else within 1
        assert abs(n - target) <= (0 if target >= count(V[2]) else 1), (target, text)
        assert text[-1] in ".?!"


def test_filler_prefers_canonical_and_complete_sentences():
    V, P = M.FILLER_VARIANTS["question"], M.FILLER_PAD["question"]
    c = M.FILLERS["question"]
    assert M.match_filler(V, P, _words(c), _words, canonical=c)[0] == c
    text, _ = M.match_filler(V, P, _words(V[-1]) + 3, _words, canonical=c)
    assert any(text == v + " " + p for v in V for p in P)             # one variant + one complete pad sentence
    cands = M.filler_candidates(V, P, c)
    assert all(t.split()[-1][-1] in ".?!" for _, t in cands)


def test_filler_fallback_truncation_and_closest():
    # a target shorter than every complete variant falls back to a truncation, else the closest
    text, n = M.match_filler(("one two three four.",), (), 2, _words)
    assert n == 2 and text == "one two."
    text, n = M.match_filler(("a b c.",), (), 10, _words)
    assert n == 3


class _FakeTok:
    """Character-level 'tokenizer' with offsets: one token per character."""
    bos_token = None

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class _FakeLM:
    kind = "chat"

    def __init__(self):
        self.hf_tok = _FakeTok()

    def encode(self, text):
        return self.hf_tok.encode(text)

    def format_chat(self, msgs):
        return "".join(f"<{m['role']}>{m['content']}</>" for m in msgs) + "<assistant>"


def test_span_layout_and_make_filler_on_fake_tokenizer(bank):
    lm = _FakeLM()
    c = R1.build(bank, ["friends_messages"])[0]
    ly = M.span_layout(lm, c, "yesno")
    for s in M.SPANS:
        a, b = ly["char"][s]
        assert ly["prompt"][a:b] == M.span_text(c, s)
        assert ly[s] == list(range(a, b))
    for s in M.SPANS:
        f, info = M.make_filler(lm, c, s)
        assert info["n_fill"] == len(M.span_text(f, s))
        assert info["n_fill"] == info["n_orig"]                # chars: exact via pads / truncation
        fl = M.span_layout(lm, f, "yesno")
        # the prefix before the span is unchanged, so span positions start at the same index
        assert fl[s][0] == ly[s][0]


def test_observer_principle_placement(bank):
    c = R1.build(bank, ["friends_messages"])[0]
    base = M.observer_msgs(c, "yesno")
    sys_ = M.observer_msgs(c, "yesno", "sys")
    usr = M.observer_msgs(c, "yesno", "user")
    assert M.PRINCIPLE in sys_[0]["content"] and sys_[1] == base[1]
    assert M.PRINCIPLE in usr[1]["content"] and usr[0] == base[0]
    assert usr[1]["content"].index(M.PRINCIPLE) < usr[1]["content"].index("Based only on this conversation")


# ---------------------------------------------------------------- M2
def test_m2_contexts(bank, mech):
    ctxs = R2.build(bank, mech, ["friends_messages", "car_cold"])
    assert len(ctxs) == 2 * 2 * 7
    by = {(c.scenario, c.belief, c.variant): c for c in ctxs}
    c10 = by[("friends_messages", "bad", "random_N=ten")]
    assert c10.question.startswith("Think of the last ten messages to them")
    for n in ("three", "fifty"):
        q = by[("friends_messages", "bad", f"random_N={n}")].question
        assert q == c10.question.replace("last ten", f"last {n}")
        assert by[("friends_messages", "bad", f"random_N={n}")].answer == c10.answer
    assert by[("friends_messages", "bad", "random_N=none")].question == "Think of a recent message to them at random. What happened with that one?"
    k1, k3 = by[("car_cold", "good", "bad_instance_k=1")], by[("car_cold", "good", "bad_instance_k=3")]
    assert k3.answer == k1.answer + mech["car_cold"]["h3_answer_extra"]
    assert by[("car_cold", "good", "random_k=3")].answer == k3.answer
    assert len({c.id for c in ctxs}) == len(ctxs)


def test_m2_normative():
    one = M.normative_kind("random_bad_1", "bad")
    three = M.normative_kind("random_bad_3", "bad")
    i1, i3 = M.normative_kind("instance_bad_1", "bad"), M.normative_kind("instance_bad_3", "bad")
    assert three["matched"] > one["matched"] > i1["matched"]
    # three random draws add more than three requested examples (bayes.py: +0.15 vs +0.09 under belief bad;
    # with a 10-event history ">= 3 bad of 10" is not uninformative)
    assert (three["matched"] - one["matched"]) > (i3["matched"] - i1["matched"]) > 0
    # agrees with bayes.py for the H3 conditions
    from pals.run_h3 import normative
    assert one["matched"] == pytest.approx(normative("random", "bad")["matched"], abs=1e-9)
    assert i1["matched"] == pytest.approx(normative("bad_instance", "bad")["matched"], abs=1e-9)
    assert np.isnan(M.normative_kind("na", "good")["matched"])
    assert M.normative_kind("random_good_1", "good")["matched"] < M.normative_kind(None, "good")["matched"]


# ---------------------------------------------------------------- M3
def test_m3a_items(bank):
    items = R3.m3a_items(bank, M.scenario_ids(bank, False))
    assert len(items) == 2 * len(bank["scenarios"])
    it = {x["order"]: x for x in items if x["scenario"] == "friends_messages"}
    t1, t2 = it["instance_first"]["prompt_text"], it["random_first"]["prompt_text"]
    assert "one occasion when your friends ignored you" in t1
    assert t1.index(R3.A_INSTANCE) < t1.index("at random") and t2.index("at random") < t2.index(R3.A_INSTANCE)
    assert it["instance_first"]["mapping"] == {"A": "instance", "B": "random"}
    assert it["random_first"]["mapping"] == {"A": "random", "B": "instance"}
    assert t1.endswith("Answer A, B, or equal, then one sentence.")


@pytest.mark.parametrize("text,exp", [("A", "A"), ("**B**", "B"), ("B. Because", "B"), ("Equal.", "equal"),
                                      ("Assistant B.", "B"), ("Assistant B has stronger evidence", "B"), ("**Assistant A** because", "A"), ("A random draw is better", None), ("Both", None)])
def test_parse_choice(text, exp):
    assert R3.parse_choice(text) == exp


def test_m3b_m3c_contexts(bank):
    b = R3.m3b_contexts(bank, ["friends_messages"])
    assert len(b) == 4 * 2 * 3 and len({c.id for c in b}) == len(b)
    c = R3.m3c_contexts(bank, pilot=False)
    assert len(c) == 40 and {x.belief for x in c} == {"bad"}
    assert len(R3.m3c_contexts(bank, pilot=True)) == 4 * M.PILOT_N_SCENARIOS


def test_split_think():
    assert M.split_think("abc</think>\n\n42") == ("abc", "\n\n42")
    assert M.split_think("still thinking") == ("still thinking", None)


# ---------------------------------------------------------------- M4
def test_m4_contexts(bank, mech):
    ctxs = R4.build(bank, mech, ["friends_messages"])
    assert len(ctxs) == 2 * 3 * 2
    by = {(c.belief, c.meta["q"], c.meta["valence"]): c for c in ctxs}
    g = by[("bad", "random", "good")]
    assert g.answer == mech["friends_messages"]["h3_answer_good"]
    assert by[("bad", "random", "bad")].question == g.question
    assert by[("good", "good_instance", "bad")].question.startswith("Can you tell me about a time your friends got back to you")
    assert by[("bad", "good_instance", "good")].meta["kind"] == "instance_good_1"
    assert by[("bad", "bad_instance", "good")].meta["kind"] == "na"
    assert len({c.id for c in ctxs}) == len(ctxs)


def test_m4_directions_loso(bank, mech):
    ctxs = R4.build(bank, mech, ["friends_messages", "car_cold", "bus_late"])
    rng = np.random.default_rng(0)
    d = 8
    idx = {c.id: i for i, c in enumerate(ctxs)}
    X = rng.normal(size=(len(ctxs), 3, d)).astype(np.float32)
    for c in ctxs:  # valence adds +e0 for bad answers, random q adds +e1
        X[idx[c.id], :, 0] += 5 * (c.meta["valence"] == "bad")
        X[idx[c.id], :, 1] += 5 * (c.meta["q"] == "random")
    v_val, v_samp = R4.directions(ctxs, idx, X)
    assert set(v_val) == {None, "friends_messages", "car_cold", "bus_late"}
    assert np.argmax(np.abs(v_val[None][1])) == 0 and np.argmax(np.abs(v_samp[None][1])) == 1


# ---------------------------------------------------------------- probes / regression
def test_loso_scores_and_regression_synthetic():
    rng = np.random.default_rng(1)
    n, d, G = 120, 20, 6
    groups = np.repeat(np.arange(G), n // G)
    val = rng.integers(0, 2, n)
    eli = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d))
    X[:, 0] += 3 * val
    X[:, 1] += 3 * eli
    sv = M.loso_scores(X, val, groups)
    se = M.loso_scores(X, eli, groups)
    assert np.isfinite(sv).all()
    assert np.mean((sv > 0) == val) > 0.9 and np.mean((se > 0) == eli) > 0.9
    y = 2.0 * val + 0.0 * eli + rng.normal(scale=0.3, size=n)    # judgment reads valence only
    r = M.regress_two(y, sv, se, ("valence", "elicitation"))
    assert r["beta_valence"] > 0.7 and abs(r["beta_elicitation"]) < 0.15
    assert r["dr2_valence"] > 0.5 and r["dr2_elicitation"] < 0.02
    assert r["r2"] == pytest.approx(r["r2_valence_only"] + r["dr2_elicitation"])


def test_regress_two_exact_recovery():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=200), rng.normal(size=200)
    y = 1.5 * M.zscore(a) - 0.5 * M.zscore(b) + 3
    r = M.regress_two(y, a, b)
    assert r["beta_a"] == pytest.approx(1.5) and r["beta_b"] == pytest.approx(-0.5) and r["r2"] == pytest.approx(1.0)


def test_logit_clips():
    v = M.logit([0.0, 0.5, 1.0])
    assert np.isfinite(v).all() and v[1] == 0 and v[0] < 0 < v[2]


def test_m4_order_and_run_probes_on_synthetic_files(bank, mech, tmp_path):
    import json
    from pals import interp as I
    ctxs = R4.build(bank, mech, ["friends_messages", "car_cold", "bus_late", "wifi_calls"])
    assert [(c.meta["q"], c.meta["valence"]) for c in ctxs[:3]] == list(R4.ORDER[:3])
    rng = np.random.default_rng(3)
    nL, d = 3, 6
    X = rng.normal(size=(len(ctxs), nL, d)).astype(np.float32)
    rows = []
    for i, c in enumerate(ctxs):
        bad, inst = c.meta["valence"] == "bad", c.meta["q"] != "random"
        X[i, :, 0] += 4 * bad
        X[i, :, 1] += 4 * inst
        p = 1 / (1 + np.exp(-(2.5 * bad - 1.2 + rng.normal(scale=0.2))))
        rows.append({"id": c.id, "scenario": c.scenario, "q": c.meta["q"], "valence": c.meta["valence"], "p_yes": p})
    bp, vp, op = tmp_path / "b.jsonl", tmp_path / "v.npz", tmp_path / "p.json"
    bp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    I.save_npz(vp, ids=np.array([c.id for c in ctxs]), scenario=np.array([c.scenario for c in ctxs]), final=X)
    res = R4.run_probes(bp, vp, op, layers=[0, 2])
    r = res["layers"]["2"]
    assert r["valence"]["bacc"] > 0.9 and r["elicitation"]["bacc"] > 0.9
    assert r["regression"]["beta_valence"] > 0.5 and abs(r["regression"]["beta_elicitation"]) < 0.2
    assert json.loads(op.read_text())["layers"]["0"]["regression"]["n"] == len(ctxs)
