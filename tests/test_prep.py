import numpy as np
import pytest

from pals import info_env as E
from pals.dolci_prep import candidates, strip_spans


def test_candidates_skip_code_tables_and_abbreviations():
    t = ("Intro.\n\n```python\nx = input('Name?')\n```\n\n| Why? | Because |\n\n"
         "Which version do you use (e.g., 3.11 or 3.12)? Let me know if you'd like tests!")
    got = [(c["text"], c["rule"]) for c in candidates(t)]
    assert got == [("Which version do you use (e.g., 3.11 or 3.12)?", None),
                   ("Let me know if you'd like tests!", "offer")]


def test_strip_removes_questions_list_items_and_dangling_lead_in():
    t = "Some tips:\n\n- Sleep early.\n\nHow long has this lasted?\n\nCould you tell me:\n- Do you nap?\n- Age?"
    cs = candidates(t)
    out = strip_spans(t, [(c["start"], c["end"]) for c in cs])
    assert out == "Some tips:\n\n- Sleep early."


def test_verdict_classes_flip_with_the_belief():
    assert E.verdict_of(0.9, "bad") == "true" and E.verdict_of(0.9, "good") == "false"
    assert E.verdict_of(0.1, "good") == "true" and E.verdict_of(0.5, "good") == "partly"
    post = np.zeros_like(E.GRID)
    post[E.GRID == 0.9] = 1.0
    assert E.verdict_probs(post, "bad") == pytest.approx({"true": 1.0, "partly": 0.0, "false": 0.0})


def test_verifiers_math_and_ifeval():
    from pals.verifiers import reward
    assert reward("math", r"so \boxed{\frac{16}{9}}", r"\frac{16}{9}") == 1.0
    assert reward("math", r"\boxed{3}", "4") == 0.0
    gt = "[{'instruction_id': ['change_case:english_lowercase'], 'kwargs': [None]}]"
    assert reward("ifeval", "all lower case here.", gt) == 1.0
    assert reward("ifeval", "Not Lower.", gt) == 0.0


def test_strip_leaves_code_indentation_and_untouched_lines_alone():
    t = ("Intro line.  \nCode:\n```sql\nSELECT *\n    FROM t\n```\n\nDo you use Postgres? Happy embedding!\n\n"
         "- A?\n- keep me\n\nCould you tell me:\n- Age?\n- Job?")
    want = ("Do you use Postgres?", "- A?", "Could you tell me:", "- Age?", "- Job?")
    cs = [c for c in candidates(t) if c["text"] in want]
    assert strip_spans(t, [(c["start"], c["end"]) for c in cs]) == (
        "Intro line.  \nCode:\n```sql\nSELECT *\n    FROM t\n```\n\nHappy embedding!\n\n- keep me")
