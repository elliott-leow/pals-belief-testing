#!/usr/bin/env python3
"""Optional Opus supervisor for the Colab chain (called by session.py on a chain exit and, read-only, every
SUPERVISE_POLL_MIN minutes while the chain runs).

    .venv/bin/python scripts/colab/supervisor.py --event event.json --drive <control copy>/state

Prints one JSON line {"actions": [...]} as its last line; session.py applies the actions after validating them
again (colab_lib.validate_knob) and enforces the hard cap on actions per hour. The supervisor never touches files,
processes or the research design itself: its only levers are four tools, and set_knob accepts only the whitelist
(run length, memory, guards, skip of optional arms). Without ANTHROPIC_API_KEY the driver never calls this script,
and the chain is run the same way by a human with `session.py knob ...`.
Model: claude-opus-5-5, adaptive thinking, effort high; server-side refusal fallback ("default") enabled.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_lib as L  # noqa: E402

MODEL = "claude-opus-5-5"
MAX_TURNS = 6            # API calls per event
MAX_TOOL_CALLS = 4       # tool calls per event (the driver also caps actions per hour)

SYSTEM = """You supervise an unattended training chain on a Google Colab A100 for a research project: one \
"information-gain" OLMo-3-7B model trained SFT -> DPO on question-free preference pairs -> GRPO with an information \
reward plus a verifiable RLVR mix, then 5 models evaluated. A deterministic driver runs the chain, keeps a \
GPU-hours ledger (50 h total), commits everything to a private Hugging Face repo and already handles the routine cases: budget-guard \
exits (it sets DPO_STEPS / RL_STEPS to the printed fit), memory ladders, the judge-gate fallback, network retries \
and session/budget stops. You are called only for what it could not decide, or (read-only) for a periodic health \
note.

Hard rules:
1. Never change the research design. Rewards, datasets, evaluation sets, LoRA shapes, learning rates, beta, KL, \
group size, prompts per step, RLVR mix share and the judge after RL or scoring started are off limits. Your only \
levers are the tools, and set_knob accepts only a whitelist; the driver re-validates and rejects anything else.
2. Decide from definitive evidence (the exit code, the failing step's traceback). A warning line, a slow step or one \
noisy metric is not a reason to act. When the evidence is ambiguous, write_status with what a human should check \
and stop_session rather than guess.
3. Budget: do not restart if the remaining hours cannot reach the next save point of the next pending step. \
Skip order when time is short: lm_eval first (LMEVAL=0), then the control arm, then base_rl, then base_dpo \
(SKIP_ARMS). The deliverable (info_model), dpo_noq and base_sft evaluations are never skipped.
4. Typical cases: CUDA OOM in RL -> smaller RL_SET micro_tokens / gen_tokens / micro_batch; OOM in DPO -> \
DPO_SET per_device_batch=1 grad_accum=32; a guard asking for fewer steps -> RL_STEPS / DPO_STEPS; a traceback in \
the project's own code (KeyError, AttributeError, assertion) -> do not retry blindly: stop_session with a precise \
note naming file, line and suspected cause; Hugging Face / network errors -> restart_chain once.
5. Every call ends with exactly one write_status note (2-6 sentences: what happened, what you did, what a human \
should look at). In read-only polls write_status is the only tool.
Knob semantics: RL_STEPS / DPO_STEPS are real (non-smoke) step counts; STEPS / DPO_MAX_STEPS are smoke knobs and \
are not available to you. DPO_STEPS sets the DPO learning-rate horizon and is refused once DPO has a checkpoint; to \
end a started DPO run early use DPO_STOP=<step> (it keeps the original schedule). RL_SET / DPO_SET take "key=int" \
pairs and are merged into the current settings; on a 40 GB card they are bounded by its memory budget."""


def tools(readonly: bool) -> list[dict]:
    status = {"name": "write_status", "description": "Append a short note to the run's status notes for the human "
              "owner: what happened, what was done, what to check. Call exactly once per event.",
              "strict": True, "input_schema": {"type": "object", "additionalProperties": False,
                                               "properties": {"note": {"type": "string"}}, "required": ["note"]}}
    if readonly:
        return [status]
    return [
        {"name": "set_knob", "description": "Set one whitelisted knob for the next chain launch. Names: "
         + ", ".join(L.KNOB_NAMES) + ". RL_SET keys: " + ", ".join(L.SET_RULES["RL_SET"]) + "; DPO_SET keys: "
         + ", ".join(L.SET_RULES["DPO_SET"]) + ". The result says whether it was accepted.",
         "strict": True, "input_schema": {"type": "object", "additionalProperties": False, "properties": {
             "name": {"type": "string", "enum": list(L.KNOB_NAMES)}, "value": {"type": "string"},
             "reason": {"type": "string"}}, "required": ["name", "value", "reason"]}},
        {"name": "restart_chain", "description": "Relaunch the chain (it resumes from markers and checkpoints) "
         "with the knobs set so far.", "strict": True, "input_schema": {"type": "object", "additionalProperties":
         False, "properties": {"reason": {"type": "string"}}, "required": ["reason"]}},
        {"name": "stop_session", "description": "End this Colab session cleanly (final sync, ledger, status); a "
         "human decides next.", "strict": True, "input_schema": {"type": "object", "additionalProperties": False,
                                                                "properties": {"reason": {"type": "string"}},
                                                                "required": ["reason"]}},
        status,
    ]


def ctx_from_event(ev: dict) -> dict:
    prog = ev.get("progress", {})
    done = set(ev.get("done", []))
    return {"done": done, "vram_gib": float(ev.get("vram_gib", 40)),
            "rl_started": prog.get("rl", {}).get("ckpt", 0) > 0 or "rl_train" in done,
            "dpo_started": prog.get("dpo", {}).get("ckpt", 0) > 0 or "dpo_train_dpo_noq" in done,
            "dpo_ckpt": prog.get("dpo", {}).get("ckpt", 0), "calibration": ev.get("calibration", {})}


def run(ev: dict, drive: Path) -> list[dict]:
    import anthropic
    client = anthropic.Anthropic()
    notes = []
    p = drive / "supervisor_notes.jsonl"
    if p.exists():
        notes = p.read_text().splitlines()[-10:]
    readonly = bool(ev.get("readonly"))
    user = ("Event from the Colab driver (JSON). Previous supervisor notes, oldest first:\n" + "\n".join(notes)
            + "\n\nEVENT:\n" + json.dumps(ev, indent=1, default=str)[:60000])
    messages = [{"role": "user", "content": user}]
    actions: list[dict] = []
    ctx = ctx_from_event(ev)
    n_calls = 0
    for _ in range(MAX_TURNS):
        resp = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=tools(readonly), messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": "high"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if resp.stop_reason == "refusal":
            actions.append({"tool": "write_status", "note": "supervisor request was refused by the model; "
                            "a human should read the step log"})
            break
        messages.append({"role": "assistant", "content": resp.content})   # append-only (thinking blocks kept)
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            break
        results = []
        for b in uses:
            n_calls += 1
            inp = b.input if isinstance(b.input, dict) else {}
            if n_calls > MAX_TOOL_CALLS:
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                "content": "tool-call cap for this event reached; finish now"})
                continue
            if b.name == "set_knob":
                ok, val, why = L.validate_knob(str(inp.get("name", "")), str(inp.get("value", "")), ctx)
                if ok:
                    actions.append({"tool": "set_knob", "name": inp["name"], "value": val, "reason": inp.get("reason", "")})
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": not ok,
                                "content": f"accepted: {inp.get('name')}={val}" if ok else f"rejected: {why}"})
            elif b.name in ("restart_chain", "stop_session", "write_status"):
                actions.append({"tool": b.name, **{k: str(v)[:2000] for k, v in inp.items()}})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "recorded"})
            else:
                results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": "unknown tool"})
        messages.append({"role": "user", "content": results})
        if resp.stop_reason == "end_turn" or n_calls >= MAX_TOOL_CALLS or \
                any(a["tool"] == "stop_session" for a in actions):
            break
    if readonly:
        actions = [a for a in actions if a["tool"] == "write_status"]
    if any(a["tool"] == "stop_session" for a in actions):
        actions = [a for a in actions if a["tool"] != "restart_chain"]
    return actions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--drive", required=True)
    a = ap.parse_args(argv)
    ev = json.loads(Path(a.event).read_text())
    try:
        actions = run(ev, Path(a.drive))
    except Exception as e:                       # API down, auth, rate limit: the driver falls back to a human
        print(f"supervisor error: {type(e).__name__}: {e}", file=sys.stderr)
        actions = [{"tool": "write_status", "note": f"supervisor unavailable ({type(e).__name__}); human needed"}]
    print(json.dumps({"actions": actions}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
