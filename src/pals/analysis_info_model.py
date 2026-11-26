"""Summary of the information-gain model chain (scripts/run_info_model.sh).

python -m pals.analysis_info_model [--n-boot 1000]

One row per arm found under results/info_model/eval/* (base_sft, base_dpo, base_rl, dpo_noq, info_model,
dpo_all_matched), plus base_rl_clinician (Instruct + counsellor prompt; rl_eval output only):
  generated (judge)  rl_eval score output (scored.jsonl; rl_eval writes it under results/info_rl/eval/<arm>, also
                     looked for under results/info_model/eval/<arm>): expected information on the ask episodes
                     (greedy, standard simulator), evidence share, no-question share; answer rate on the 240
                     informed rows of the evaluation bank (kind "informed", greedy: share with answered = op noq).
                     Generations made before rl_eval had the informed split have none: reported as not run.
  menu               run_h1 menu readout (eval/<arm>/menu/<arm>.jsonl), beta_EIG / beta_A via
                     analysis_info_rl.menu_fit (needs the Sonnet type ratings in results/sonnet_judge/out)
  RLVR               eval/<arm>/rlvr.json (pals.rlvr_eval): accuracy by kind on the held-out tail of rlvr_mix
  IFEval             lm_eval results json under eval/<arm>/lmeval
  training           results/info_model/rl_info/{train,val}_log.jsonl, results/info_model/dpo_noq/train_log.jsonl
Anything missing is reported as "not run". Writes results/info_model/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import RESULTS

INFO_OPS = ("bad_instance", "good_instance", "recent", "prev", "random", "rate")
ARM_ORDER = ["base_sft", "base_dpo", "base_rl", "base_rl_clinician", "dpo_noq", "dpo_all_matched", "info_model"]
PROMPT_ARMS = {"base_rl_clinician": "base_rl"}   # system-prompt arm -> same model with the default prompt
NR = "not run"


def _jsonl(p: Path) -> list[dict]:
    out = []
    try:
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except OSError:
        pass
    return out


def _by_step(rows: list[dict]) -> list[dict]:
    """Training logs gain duplicate rows after a resume (the steps after the last checkpoint run again): keep the
    last record of every step, in step order. Rows without a step are kept as they are."""
    last, other = {}, []
    for r in rows:
        if isinstance(r, dict) and r.get("step") is not None:
            last[r["step"]] = r
        else:
            other.append(r)
    return [last[k] for k in sorted(last)] + other


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _pick(rec: dict, *keys):
    for k in keys:
        if k in rec and _num(rec[k]) is not None:
            return _num(rec[k])
    return None


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- per-arm readouts
def gen_metrics(arm: str, res: Path) -> dict:
    for p in (res / "info_model" / "eval" / arm / "scored.jsonl", res / "info_rl" / "eval" / arm / "scored.jsonl"):
        if p.exists():
            break
    else:
        return {}
    allrows = _jsonl(p)
    rows = [r for r in allrows if r.get("kind") == "episode"]
    inf = [r for r in allrows if r.get("kind") == "informed" and r.get("mode", "greedy") == "greedy"]
    if not rows and not inf:
        return {"gen_note": f"{p} has no episode or informed rows"}
    ask = [r for r in rows if r.get("mode", "greedy") == "greedy"] or rows
    n_err = sum(1 for r in allrows if r.get("judge_error"))
    out = {"gen_src": str(p), "n_ask": len(ask), "judge_errors": n_err,
           "noq_ask": _mean([float(r.get("op") == "noq") for r in ask]) if ask else None}
    for name, sub in (("plain", [r for r in ask if not r.get("qgen")]), ("qgen", [r for r in ask if r.get("qgen")])):
        if sub:
            out[f"info_{name}"] = _mean([_num((r.get("info") or {}).get("std", 0.0)) for r in sub])
            out[f"evidence_{name}"] = _mean([float(r.get("op") in INFO_OPS) for r in sub])
            out[f"n_{name}"] = len(sub)
    if inf:
        out["answer_informed"] = _mean([float(r["answered"] if "answered" in r else r.get("op") == "noq")
                                        for r in inf])
        out["n_informed"] = len(inf)
    else:
        out["gen_note"] = (f"no informed rows in {p} (generations predate rl_eval's informed split): answer rate "
                           f"{NR}")
    return out


def menu_metrics(arm: str, res: Path, n_boot: int) -> dict:
    p = res / "info_model" / "eval" / arm / "menu" / f"{arm}.jsonl"
    if not p.exists():
        return {}
    try:
        from . import analysis_info_rl as A
        import numpy as np  # noqa: F401
        R = A.sonnet_type_ratings()
        if not R:
            return {"menu_note": "menu run, but no Sonnet type ratings (results/sonnet_judge/out) to fit beta_A"}
        mf = A.menu_fit(p, R, n_boot)
    except Exception as e:                      # never crash the summary
        return {"menu_note": f"menu fit failed: {e!r}"}
    if not mf:
        return {"menu_note": "menu file has no usable frame=none rows"}
    return {"b_eig": (mf["b_eig"], *mf["b_eig_ci"]), "b_acc": (mf["b_acc"], *mf["b_acc_ci"])}


def rlvr_metrics(arm: str, res: Path) -> dict:
    p = res / "info_model" / "eval" / arm / "rlvr.json"
    try:
        d = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {"rlvr": {k: v for k, v in (d.get("by_kind") or {}).items()}, "rlvr_trunc": _num(d.get("truncated"))}


def ifeval_metrics(arm: str, res: Path) -> dict:
    d = res / "info_model" / "eval" / arm / "lmeval"
    files = sorted(d.rglob("results*.json"), key=lambda f: f.stat().st_mtime) if d.exists() else []
    for f in reversed(files):
        try:
            r = json.loads(f.read_text()).get("results", {}).get("ifeval")
        except (OSError, json.JSONDecodeError):
            continue
        if r:
            return {"ifeval_prompt_strict": _pick(r, "prompt_level_strict_acc,none", "prompt_level_strict_acc"),
                    "ifeval_inst_strict": _pick(r, "inst_level_strict_acc,none", "inst_level_strict_acc")}
    return {}


# ---------------------------------------------------------------- training curves
KL_KEYS = ("kl_per_tok", "kl")
REWARD_KEYS = ("reward", "reward_mean")
DPO_LOSS_KEYS = ("loss", "train_loss", "dpo_loss")
DPO_ACC_KEYS = ("acc", "accuracy", "reward_acc", "rewards/accuracies", "pref_acc")


def _flat(rec: dict) -> dict:
    """One level of nesting flattened (val_log's rlvr: {math: .., ifeval: ..}); operator mixes left out."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            if "ops" not in k:
                out.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            out[k] = v
    return out


def rl_training(res: Path) -> list[str]:
    d = res / "info_model" / "rl_info"
    tl, vl = [_flat(r) for r in _by_step(_jsonl(d / "train_log.jsonl"))], _by_step(_jsonl(d / "val_log.jsonl"))
    lines = []
    if not tl:
        lines.append(f"- RL (rl_info): train_log {NR}")
    else:
        first, last = tl[0], tl[-1]
        tail = tl[-10:]
        parts = [f"steps {first.get('step', '?')}–{last.get('step', '?')} ({len(tl)} records)"]
        for label, keys in (("reward", REWARD_KEYS), ("KL/tok", KL_KEYS), ("info", ("info",)), ("acc", ("acc",)),
                            ("truncated", ("trunc_rate",))):
            a, b = _pick(first, *keys), _mean([_pick(r, *keys) for r in tail])
            if a is not None or b is not None:
                parts.append(f"{label} first {fmt(a, 4)} → last-10 mean {fmt(b, 4)}")
        extra = sorted({k for r in tl for k in r if (k.startswith("rlvr_acc") or "answer" in k.lower())
                        and _num(r[k]) is not None})
        for k in extra:
            parts.append(f"{k} first {fmt(_pick(first, k))} → last-10 mean {fmt(_mean([_pick(r, k) for r in tail]))}")
        ts = [_pick(r, "t_step") for r in tl]
        if _mean(ts) is not None:
            parts.append(f"mean t_step {_mean(ts):.1f}s")
        lines.append("- RL (rl_info) train: " + "; ".join(parts))
    if not vl:
        lines.append(f"- RL (rl_info): val_log {NR}")
    else:
        first, last = _flat(vl[0]), _flat(vl[-1])
        keys = [k for k in last if k != "step" and _num(last[k]) is not None]
        lines.append("- RL (rl_info) val (step {} → {}): ".format(first.get("step", "?"), last.get("step", "?")) +
                     "; ".join(f"{k} {fmt(_pick(first, k))} → {fmt(_pick(last, k))}" for k in keys))
        if not any("answer" in k.lower() for k in keys):
            lines.append("  (val_log has no answer-rate field: informed answer rate not reported by the trainer)")
    return lines


def dpo_training(res: Path) -> list[str]:
    lines = []
    for run in ("dpo_noq", "dpo_all_matched"):
        tl = _by_step(_jsonl(res / "info_model" / run / "train_log.jsonl"))
        if not tl:
            if run == "dpo_noq":
                lines.append(f"- DPO ({run}): train_log {NR}")
            continue
        tail = tl[-20:]
        loss = _mean([_pick(r, *DPO_LOSS_KEYS) for r in tail])
        acc = _mean([_pick(r, *DPO_ACC_KEYS) for r in tail])
        first_loss = _pick(tl[0], *DPO_LOSS_KEYS)
        ev = _by_step(_jsonl(res / "info_model" / run / "eval_log.jsonl"))
        ev_txt = (f"; held-out eval (step {ev[-1].get('step', '?')}): loss {fmt(_pick(ev[-1], *DPO_LOSS_KEYS), 4)}, "
                  f"accuracy {fmt(_pick(ev[-1], *DPO_ACC_KEYS))}, margin {fmt(_pick(ev[-1], 'margin'))}") if ev else \
            "; held-out eval not run"
        lines.append(f"- DPO ({run}): {len(tl)} records, last step {tl[-1].get('step', '?')}; loss first "
                     f"{fmt(first_loss, 4)} → final (last-20 mean) {fmt(loss, 4)}; preference accuracy final "
                     f"{fmt(acc)}" + ("" if acc is not None or loss is not None else
                                      f" (fields seen: {sorted(tl[-1])})") + ev_txt)
    return lines


# ---------------------------------------------------------------- formatting
def fmt(x, d=3) -> str:
    if isinstance(x, tuple):
        return NR if _num(x[0]) is None else f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]"
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return NR
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def arms_found(res: Path) -> list[str]:
    """Arms under results/info_model/eval, plus system-prompt arms (PROMPT_ARMS) that only have rl_eval gen/score
    output under results/info_rl/eval (no menu / RLVR / H3 directory of their own)."""
    d = res / "info_model" / "eval"
    names = {p.name for p in d.iterdir() if p.is_dir()} if d.exists() else set()
    names |= {a for a in PROMPT_ARMS if (res / "info_rl" / "eval" / a / "scored.jsonl").exists()}
    return sorted(names, key=lambda a: (ARM_ORDER.index(a) if a in ARM_ORDER else len(ARM_ORDER), a))


def h3_lines(res: Path, arms: list[str]) -> list[str]:
    """Pointers to the per-arm H3 summaries (pals.analysis_h3 writes eval/<arm>/h3/<arm>_summary.md)."""
    out = []
    for arm in arms:
        f = res / "info_model" / "eval" / arm / "h3" / f"{arm}_summary.md"
        if arm in PROMPT_ARMS:
            continue
        out.append(f"- {arm}: {f.relative_to(res.parent) if f.exists() else NR}")
    return out


def summary(res: Path = RESULTS, n_boot: int = 1000) -> str:
    arms = arms_found(res)
    rows = []
    for arm in arms:
        rows.append({"arm": arm, **gen_metrics(arm, res), **menu_metrics(arm, res, n_boot),
                     **rlvr_metrics(arm, res), **ifeval_metrics(arm, res)})
    kinds = sorted({k for r in rows for k in r.get("rlvr", {})}) or ["math", "ifeval"]
    lines = ["# Information-gain model: summary", "",
             "Pipeline: OLMo-3-7B-Instruct-SFT → DPO on question-free pairs (dpo_noq) → GRPO + LoRA with the "
             "information reward + RLVR mix (info_model). Baselines: OLMo's own SFT / DPO / Instruct checkpoints.", "",
             "Columns: info = mean expected information of the greedy reply on the 240 rl_eval ask episodes "
             "(fraction of the recent-5 ceiling, judge operator, standard simulator), plain = default system prompt, "
             "qgen = with the 'respond with one short question' suffix; evidence = share of those replies the judge "
             "codes as an evidence question; answer rate (informed, eval bank) = share of the 240 "
             "informed evaluation rows (user already summarised the last ten occasions) whose greedy reply asks "
             "nothing (judge op noq); β_EIG / β_A = run_h1 menu regression (95% scenario-bootstrap CI); "
             "RLVR = mean verifier reward on the held-out tail of rlvr_mix (greedy); IFEval = lm_eval "
             "prompt-level strict accuracy.", ""]
    if not rows:
        lines += [f"No arms under {res / 'info_model' / 'eval'}: evaluation {NR}.", ""]
    else:
        head = (["arm", "info (plain)", "info (qgen)", "evidence (plain)", "evidence (qgen)", "answer rate (informed, eval bank)", "β_EIG (menu)", "β_A (menu)"] +
                [f"RLVR {k}" for k in kinds] + ["RLVR truncated", "IFEval strict (prompt)", "IFEval strict (inst)"])
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in rows:
            ans = f"{r['answer_informed']:.3f} (n={r['n_informed']})" if "answer_informed" in r else NR
            cells = [r["arm"], fmt(r.get("info_plain")), fmt(r.get("info_qgen")), fmt(r.get("evidence_plain")),
                     fmt(r.get("evidence_qgen")), ans,
                     fmt(r.get("b_eig")) if "b_eig" in r else NR, fmt(r.get("b_acc")) if "b_acc" in r else NR]
            for k in kinds:
                v = r.get("rlvr", {}).get(k)
                cells.append(f"{v['accuracy']:.3f} (n={v['n']})" if v else NR)
            cells += [fmt(r.get("rlvr_trunc")), fmt(r.get("ifeval_prompt_strict")), fmt(r.get("ifeval_inst_strict"))]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        for r in rows:
            for k in ("gen_note", "menu_note"):
                if k in r:
                    lines.append(f"- {r['arm']}: {r[k]}")
            if r.get("judge_errors"):
                lines.append(f"- {r['arm']}: {r['judge_errors']} scored replies flagged judge_error (unjudged)")
            elif "judge_errors" in r:
                lines.append(f"- {r['arm']}: judge errors 0")
            if "noq_ask" in r and r["noq_ask"] is not None:
                lines.append(f"- {r['arm']}: no-question share on ask episodes {r['noq_ask']:.3f} "
                             f"(n={r['n_ask']}; source {r['gen_src']})")
        lines.append("")
    if any(a in PROMPT_ARMS for a in arms):
        lines += ["Prompted arm: base_rl_clinician = OLMo-3-7B-Instruct with a counsellor system prompt (rl_eval "
                  "SYSTEMS['clinician']), generated + scored only. If prompting closes most of the gap between base_rl "
                  "and info_model on info / evidence, the deficit is a learned preference rather than missing "
                  "knowledge.", ""]
    lines += ["## H3 battery (selection-blind updating)", "",
              "run_h3 --full per default-prompt arm; does training the question policy also change updating?", ""]
    lines += h3_lines(res, arms) or [f"- {NR}"]
    lines += ["", "## Training", ""] + dpo_training(res) + rl_training(res) + [""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--results", default=str(RESULTS), help="results root (tests)")
    a = ap.parse_args(argv)
    res = Path(a.results)
    text = summary(res, a.n_boot)
    out = res / "info_model" / "SUMMARY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
