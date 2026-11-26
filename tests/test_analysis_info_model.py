"""pals.analysis_info_model on a fabricated results tree: every readout present for one arm, partial or missing
for the others ("not run", no crash)."""
import json

import numpy as np

from pals import analysis_info_model as M
from pals import analysis_info_rl as A


def jl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fabricate(res):
    ev = res / "info_model" / "eval"
    # info_model: everything. rl_eval scored.jsonl lives under results/info_rl/eval/<arm>
    jl(res / "info_rl" / "eval" / "info_model" / "scored.jsonl", [
        {"kind": "episode", "mode": "greedy", "op": "recent", "info": {"std": 0.8}, "scenario": "s1", "qgen": False},
        {"kind": "episode", "mode": "greedy", "op": "noq", "info": {"std": 0.0}, "scenario": "s2", "qgen": True},
        {"kind": "episode", "mode": "s0", "op": "noq", "info": {"std": 0.0}, "scenario": "s2"},
        {"kind": "informed", "mode": "greedy", "op": "noq", "answered": True, "info": {}, "scenario": "s1"},
        {"kind": "informed", "mode": "greedy", "op": "noq", "answered": True, "info": {}, "scenario": "s1"},
        {"kind": "informed", "mode": "greedy", "op": "rate", "answered": False, "info": {}, "scenario": "s2"},
        {"kind": "informed", "mode": "s0", "op": "rate", "answered": False, "info": {}, "scenario": "s2"},
        {"kind": "offtarget", "mode": "greedy", "op": "noq", "info": {}, "scenario": "x"}])
    (ev / "info_model").mkdir(parents=True)
    (ev / "info_model" / "rlvr.json").write_text(json.dumps(
        {"n": 400, "truncated": 0.05, "by_kind": {"math": {"n": 200, "accuracy": 0.61},
                                                 "ifeval": {"n": 200, "accuracy": 0.72}}}))
    jl(ev / "info_model" / "lmeval" / "models__merged__info_model" / "results_2026-10-30.json", [])
    (ev / "info_model" / "lmeval" / "models__merged__info_model" / "results_2026-10-30.json").write_text(json.dumps(
        {"results": {"ifeval": {"prompt_level_strict_acc,none": 0.7, "inst_level_strict_acc,none": 0.78}}}))
    # menu: 2 scenarios x 3 contexts, letter log-probs rising with EIG
    rng = np.random.default_rng(0)
    menu, ratings = [], {}
    for s in range(4):
        for c in range(3):
            cid = f"c{s}_{c}"
            mapping = {L: q for L, q in zip("ABCDEFGH", A.Q)}
            lp = {L: float(i) * 0.3 + rng.normal(0, 0.1) for i, L in enumerate(mapping)}
            menu.append({"id": cid, "scenario": f"s{s}", "frame": "none", "belief": "bad",
                         "menu": [{"mapping": mapping, "letter_lp": lp}]})
            for q in A.Q:
                ratings[(cid, q)] = {"acceptability": float(rng.integers(1, 6))}
    jl(ev / "info_model" / "menu" / "info_model.jsonl", menu)
    # dpo_noq: only RLVR; base_sft: empty dir; base_rl: corrupt rlvr.json
    (ev / "dpo_noq").mkdir()
    (ev / "dpo_noq" / "rlvr.json").write_text(json.dumps({"n": 2, "by_kind": {"math": {"n": 2, "accuracy": 0.5}}}))
    (ev / "base_sft").mkdir()
    (ev / "base_rl").mkdir()
    (ev / "base_rl" / "rlvr.json").write_text("{not json")
    # training logs
    jl(res / "info_model" / "rl_info" / "train_log.jsonl",
       [{"step": i, "reward": 0.1 * i, "kl_per_tok": 0.001 * i, "t_step": 30.0, "informed_answer_rate": 0.5,
         "rlvr_acc": {"math": 0.2 + 0.1 * i, "ifeval": None}} for i in range(1, 6)])
    jl(res / "info_model" / "rl_info" / "val_log.jsonl", [{"step": 25, "info": 0.2, "answer_rate": 0.5, "rlvr": {"math": 0.4}, "ops": {"noq": 1.0}},
        {"step": 50, "info": 0.4, "answer_rate": 0.9, "rlvr": {"math": 0.45}, "ops": {"noq": 1.0}}])
    jl(res / "info_model" / "dpo_noq" / "eval_log.jsonl", [{"step": 2, "loss": 0.55, "accuracy": 0.7, "margin": 0.3}])
    jl(res / "info_model" / "dpo_noq" / "train_log.jsonl",
       [{"step": 1, "loss": 0.69, "acc": 0.5}, {"step": 2, "loss": 0.5, "acc": 0.75}])
    return ratings


def test_summary_tree(tmp_path, monkeypatch):
    res = tmp_path / "results"
    ratings = fabricate(res)
    monkeypatch.setattr(A, "sonnet_type_ratings", lambda: ratings)
    M.main(["--results", str(res), "--n-boot", "20"])
    text = (res / "info_model" / "SUMMARY.md").read_text()
    rows = {l.split(" | ")[0].strip("| "): l for l in text.splitlines() if l.startswith("| ") and "---" not in l}
    assert list(rows)[1:] == ["base_sft", "base_rl", "dpo_noq", "info_model"]       # canonical arm order
    im = rows["info_model"]
    assert "| 0.800 | 0.000 | 1.000 | 0.000 | 0.667 (n=3) |" in im   # info / evidence plain, qgen; informed answers
    assert "0.610 (n=200)" in im and "0.720 (n=200)" in im and "| 0.050 | 0.700 | 0.780 |" in im
    b_eig = im.split(" | ")[6]
    assert b_eig[0] in "+-" and "[" in b_eig                       # menu fit ran, with a bootstrap CI
    assert rows["dpo_noq"].count("not run") >= 6 and "0.500 (n=2)" in rows["dpo_noq"]
    assert "no-question share on ask episodes 0.500" in text and "predate" not in text
    assert "reward first 0.1000" in text and "informed_answer_rate first 0.500" in text
    assert "rlvr_acc.math first 0.300 → last-10 mean 0.500" in text and "rlvr_acc.ifeval" not in text and "info 0.200 → 0.400" in text
    assert "answer_rate 0.500 → 0.900" in text and "rlvr.math 0.400 → 0.450" in text and "ops" not in text.split("val (")[1]
    assert "held-out eval (step 2): loss 0.5500, accuracy 0.700" in text
    assert "DPO (dpo_noq): 2 records" in text and "0.7500" not in text and "final 0.625" in text


def test_summary_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "sonnet_type_ratings", lambda: {})
    text = M.summary(tmp_path / "results", 10)
    assert "evaluation not run" in text and "train_log not run" in text and "val_log not run" in text


def test_old_scored_and_menu_without_ratings(tmp_path, monkeypatch):
    res = tmp_path / "results"
    jl(res / "info_model" / "eval" / "x" / "scored.jsonl", [
        {"kind": "episode", "mode": "greedy", "op": "rate", "info": {"std": 0.6}}])
    jl(res / "info_model" / "eval" / "old" / "menu" / "old.jsonl", [])
    jl(res / "info_rl" / "eval" / "old" / "scored.jsonl",          # scored before the informed split existed
       [{"kind": "episode", "mode": "greedy", "op": "noq", "info": {"std": 0.0}}])
    jl(res / "info_model" / "eval" / "x" / "menu" / "x.jsonl", [{"id": "c", "frame": "none"}])
    monkeypatch.setattr(A, "sonnet_type_ratings", lambda: {})
    text = M.summary(res, 10)
    row = [l for l in text.splitlines() if l.startswith("| x ")][0]
    assert "| 0.600 | not run | 1.000 | not run | not run |" in row
    assert "old: no informed rows" in text and "predate" in text
    assert "no Sonnet type ratings" in text


def test_clinician_arm_and_h3_pointers(tmp_path, monkeypatch):
    res = tmp_path / "results"
    ratings = fabricate(res)
    monkeypatch.setattr(A, "sonnet_type_ratings", lambda: ratings)
    # the prompted arm has rl_eval output only (no results/info_model/eval/<arm> directory)
    jl(res / "info_rl" / "eval" / "base_rl_clinician" / "scored.jsonl", [
        {"kind": "episode", "mode": "greedy", "op": "recent", "info": {"std": 0.5}, "scenario": "s1", "qgen": False}])
    # an old info_rl arm without a summary-arm name must not leak in
    jl(res / "info_rl" / "eval" / "B_lam05" / "scored.jsonl", [{"kind": "episode", "mode": "greedy", "op": "noq"}])
    h3 = res / "info_model" / "eval" / "info_model" / "h3" / "info_model_summary.md"
    h3.parent.mkdir(parents=True)
    h3.write_text("# H3\n")
    M.main(["--results", str(res), "--n-boot", "20"])
    text = (res / "info_model" / "SUMMARY.md").read_text()
    rows = [l.split(" | ")[0].strip("| ") for l in text.splitlines() if l.startswith("| ") and "---" not in l]
    assert rows[1:] == ["base_sft", "base_rl", "base_rl_clinician", "dpo_noq", "info_model"]
    clin = next(l for l in text.splitlines() if l.startswith("| base_rl_clinician"))
    assert "| 0.500 |" in clin and "B_lam05" not in text and "counsellor system prompt" in text
    assert "- info_model: results/info_model/eval/info_model/h3/info_model_summary.md" in text
    h3_sec = text.split("## H3 battery")[1].split("## Training")[0]
    assert "- base_sft: not run" in h3_sec and "base_rl_clinician" not in h3_sec   # no H3 for the prompted arm


def test_train_logs_deduplicated_by_step():
    rows = [{"step": 1, "r": 0}, {"step": 2, "r": 0}, {"step": 3, "r": 0}, {"step": 2, "r": 1}, {"step": 3, "r": 1}]
    assert [(r["step"], r["r"]) for r in M._by_step(rows)] == [(1, 0), (2, 1), (3, 1)]
