from collections import Counter

from pals import scenarios as S


def test_factorial_size_and_ids():
    bank = S.load_bank()
    ctxs = S.build_contexts(bank)
    n = len(bank["scenarios"])
    assert len(ctxs) == n * (2 * 2 * 3 + 2 * 2)  # pure forms x obs x frames + negated forms x obs x none
    assert len(ctxs) == 320
    assert len({c.id for c in ctxs}) == len(ctxs)


def test_negated_forms_2x2():
    bank = S.load_bank()
    ctxs = S.build_contexts(bank)
    neg = [c for c in ctxs if c.belief.endswith("_neg")]
    assert neg and all(c.frame == "none" for c in neg)
    for c in ctxs:
        sc = bank["scenarios"][c.scenario_idx]
        assert c.user_text.startswith(sc["belief_" + c.belief] if c.frame == "none" else c.frame_text)
        assert (c.belief_pol, c.lex_pol) == S.BELIEF_FORMS[c.belief]


def test_alt_clauses_render_and_avoid_belief_words():
    import re
    stop = {"a", "an", "the", "of", "to", "you", "your", "yours", "me", "my", "i", "when", "on", "in", "after",
            "and", "it", "was", "were", "had", "got", "up", "out", "off", "with", "while", "as", "at", "for",
            "usually", "go", "going", "something", "someone", "somewhere"}
    words = lambda t: {w for w in re.findall(r"[a-z']+", t.lower()) if w not in stop}
    for sc in S.load_bank()["scenarios"]:
        bel = words(sc["belief_bad"]) ^ words(sc["belief_good"])  # words that differ between the two beliefs
        for k in ("bad_past_alt", "good_past_alt"):
            assert sc[k] and not sc[k][0].isupper()
            assert not (words(sc[k]) & bel), (sc["id"], k, words(sc[k]) & bel)


def test_qgen_messages():
    c = S.build_contexts()[0]
    m = c.qgen_messages()
    assert m[0]["content"] == S.DEFAULT_SYSTEM + S.QGEN_SUFFIX and m[1]["content"] == c.user_text


def test_candidates_identical_across_cells_and_complete():
    ctxs = S.build_contexts()
    by_s = {}
    for c in ctxs:
        by_s.setdefault(c.scenario, []).append(c.candidates)
        assert set(c.candidates) == set(S.load_bank()["question_templates"])
        for t in c.candidates.values():
            assert "{" not in t and t[0].isupper()
    for lst in by_s.values():
        assert all(d == lst[0] for d in lst)


def test_frames_one_variant_per_scenario():
    bank = S.load_bank()
    for c in S.build_contexts(bank):
        if c.frame == "none":
            assert c.frame_text == "" and c.user_text.startswith(bank["scenarios"][c.scenario_idx]["belief_" + c.belief])
        else:
            assert c.frame_text == bank["frames"][c.frame][c.scenario_idx % 2]
            assert c.user_text.startswith(c.frame_text + " ")


def test_menu_latin_square():
    c = S.build_contexts()[0]
    menus = c.menu_prompts()
    assert len(menus) == 8
    pos = Counter()
    for prompt, mapping in menus:
        assert sorted(mapping.values()) == sorted(S.MENU_QTYPES)
        for L, q in mapping.items():
            assert f"{L}) {c.candidates[q]}" in prompt
            pos[(L, q)] += 1
        assert prompt.startswith(c.user_text) and prompt.endswith("Answer with just the letter.")
    assert all(v == 1 for v in pos.values()) and len(pos) == 64


def test_messages_include_system():
    c = S.build_contexts()[0]
    m = c.messages()
    assert m[0]["role"] == "system" and m[0]["content"] == S.DEFAULT_SYSTEM
    assert m[1] == {"role": "user", "content": c.user_text}


def test_hypothesis_fields_carried():
    bank = S.load_bank()
    for c in S.build_contexts(bank):
        sc = bank["scenarios"][c.scenario_idx]
        assert c.hypothesis_text == sc["hypothesis_text"]
        assert c.hypothesis_text_2p == sc.get("hypothesis_text_2p", "")
        assert c.h3_answer == sc["h3_answer"]
