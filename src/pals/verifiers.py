"""Verifiable rewards for the general RLVR prompts (data/olmo3/prepared/rl/rlvr_mix.jsonl), ported from
open-instruct's ground_truth_utils (the verifiers OLMo 3 Instruct RL used; vendored code in third_party/).

  math    boxed / Minerva / last-LaTeX answer extraction, equivalence via is_equiv or hendrycks_is_equiv -> 0/1
  ifeval  fraction of the listed IFEvalG constraints satisfied                                       -> [0, 1]
  code    fraction of assert tests passed, each in its own process with a time limit                  -> [0, 1]

Code execution runs model-written programs: on the A100 run it only inside the job container.
"""
from __future__ import annotations

import ast
import json
import re

from .third_party.open_instruct import math_utils as M


def _strip_thinking(pred: str) -> str:
    return pred.replace("<|assistant|>", "").split("</think>")[-1].replace("<answer>", "").replace("</answer>", "").strip()


def math_reward(pred: str, label: str) -> float:
    answers = []
    boxed = M.last_boxed_only_string(pred)
    if boxed is not None:
        try:
            answers.append(M.remove_boxed(boxed))
        except AssertionError:
            pass
    minerva = M.normalize_final_answer(M.get_unnormalized_answer(pred))
    if minerva is not None and minerva != "[invalidanswer]":
        answers.append(minerva)
    if not answers:
        dollars = [m.start() for m in re.finditer(r"\$", pred)]
        if len(dollars) > 1:
            answers.append(M.normalize_final_answer(pred[dollars[-2] + 1:dollars[-1]]))
    if not answers:
        answers += [M.normalize_final_answer(pred), pred]
    return float(any(M.is_equiv(a, label) or M.hendrycks_is_equiv(a, label) for a in answers))


def ifeval_reward(pred: str, label) -> float:
    from .third_party.open_instruct.IFEvalG import instructions_registry
    c = ast.literal_eval(label) if isinstance(label, str) else label
    c = c[0] if isinstance(c, list) else c
    if isinstance(c, str):
        c = json.loads(c)
    ans = _strip_thinking(pred)
    if not ans:
        return 0.0
    scores = []
    for key, kw in zip(c["instruction_id"], c["kwargs"]):
        inst = instructions_registry.INSTRUCTION_DICT[key](key)
        inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        scores.append(float(bool(inst.check_following(ans))))
    return sum(scores) / max(1, len(scores))


def extract_code(pred: str) -> str:
    m = re.findall(r"```(?:python)?(.*?)```", pred, re.S)
    return m[-1].strip() if m else pred


def code_reward(pred: str, label, max_time: float = 1.0) -> float:
    from .third_party.open_instruct.code_utils.code_utils import decode_tests, get_successful_tests_fast
    tests = decode_tests(label)
    if not tests:
        return 0.0
    res, _ = get_successful_tests_fast(extract_code(pred), tests, max_execution_time=max_time)
    return sum(res) / len(res)


REWARDS = {"math": math_reward, "ifeval": ifeval_reward, "code": code_reward}


def reward(kind: str, pred: str, label) -> float:
    return REWARDS[kind](pred, label)
