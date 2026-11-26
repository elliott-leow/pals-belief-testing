"""Colab support (scripts/colab/colab_lib.py): ledger arithmetic, knob selection from VRAM, budget decisions,
replanning, crash-safe Drive sync / restore, marker hygiene, exit classification and the knob whitelist."""
import json
import os
import time
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
import colab_lib as L  # noqa: E402
import mirror as Mr  # noqa: E402

H = 3600.0


# ---------------------------------------------------------------- ledger
def test_ledger_sessions_pads_and_lost_session():
    led = L.new_ledger(50)
    L.start_session(led, "s1", "A100-40GB", 39.4, now=0, pad_h=0.05)
    L.heartbeat(led, "s1", 2 * H)
    assert L.used_hours(led, 2 * H) == pytest.approx(2.05)
    # s1 dies without a stop record; its last heartbeat was at 2 h. s2 starts at 10 h.
    L.start_session(led, "s2", "A100-80GB", 79.2, now=10 * H, pad_h=0.05)
    s1 = led["sessions"][0]
    assert s1["end"] == 2 * H + L.LOST_PAD_S and s1["end_reason"].startswith("lost")
    assert L.used_hours(led, 11 * H) == pytest.approx(2.05 + L.LOST_PAD_S / H + 1.05)
    L.end_session(led, "s2", 13 * H, "chain finished")
    assert L.used_hours(led, 99 * H) == pytest.approx(2.05 + L.LOST_PAD_S / H + 3.05)   # closed: now ignored
    assert L.remaining_hours(led, 99 * H) == pytest.approx(50 - L.used_hours(led, 99 * H))
    assert led["sessions"][1]["start_utc"].endswith("Z")                                  # UTC, never local time


def test_ledger_steps_and_stage_hours():
    led = L.new_ledger(50)
    L.start_session(led, "s", "g", 40, now=0, pad_h=0.0)
    L.step_start(led, "s", "dpo_train_dpo_noq", 0.5 * H)
    L.step_end(led, "s", "dpo_train_dpo_noq", 0, 3.5 * H)
    L.step_start(led, "s", "gen_info_model", 4 * H)
    L.step_end(led, "s", "gen_info_model", 0, 4.25 * H)
    by = L.hours_by_stage(led, 5 * H)
    assert by["dpo"] == 3.0 and by["eval_core"] == 0.25
    assert by["overhead (setup, idle, between steps)"] == pytest.approx(1.75)
    assert L.measured_step_h(led, "gen_info_model") == 0.25
    # an unfinished step of a session that ends is marked interrupted
    L.step_start(led, "s", "rl_train", 5 * H)
    L.end_session(led, "s", 6 * H, "budget")
    assert led["steps"][-1]["rc"] == "interrupted"


def test_ledger_io_drive_failure_is_tolerated(tmp_path):
    drive = tmp_path / "drive_readonly" / "ledger.json"
    drive.parent.mkdir()
    os.chmod(drive.parent, 0o500)
    try:
        lg = L.Ledger(tmp_path / "local" / "ledger.json", drive, 50, clock=lambda: 100.0)
        d = lg.update(lambda d, t: L.start_session(d, "s", "g", 40, t))
        assert d["sessions"][0]["start"] == 100.0 and (tmp_path / "local" / "ledger.json").exists()
        assert lg.warn and "control-copy write failed" in lg.warn[0]
    finally:
        os.chmod(drive.parent, 0o700)
    # a new local dir (new Colab VM) reads the Drive copy
    lg2 = L.Ledger(tmp_path / "local2" / "ledger.json", tmp_path / "d2.json", 50, clock=lambda: 5.0)
    lg2.update(lambda d, t: L.start_session(d, "a", "g", 40, t))
    lg3 = L.Ledger(tmp_path / "local3" / "ledger.json", tmp_path / "d2.json", 50)
    assert [s["id"] for s in lg3.snapshot()["sessions"]] == ["a"]


# ---------------------------------------------------------------- knobs from VRAM
def test_select_knobs_40_and_80_gb():
    # default: the Claude judge, off-GPU -> the larger 40 GB RL setting
    kc = L.select_knobs(39.4)
    assert kc["JUDGE"] == "claude" and "micro_batch=16" in kc["RL_SET"] and "micro_tokens=12288" in kc["RL_SET"]
    assert "gen_tokens=32768" in kc["RL_SET"] and "rl_blocked" not in kc
    # the local Qwen judge on the GPU -> the tighter setting
    k40 = L.select_knobs(39.4, "Qwen/Qwen3.5-9B", "nf4")
    assert k40["card"] == "A100-40GB" and k40["PALS_JUDGE_QUANT"] == "nf4"
    assert "per_device_batch=2 grad_accum=16" in k40["DPO_SET"]
    assert "micro_batch=8" in k40["RL_SET"] and "micro_tokens=8192" in k40["RL_SET"] and "gen_tokens=20480" in k40["RL_SET"]
    assert k40["RLVR_BATCH"] == "16" and k40["MAX_MEM_GB"] == "34" and "rl_blocked" not in k40
    assert L.select_knobs(40960 / 1024)["MAX_MEM_GB"] == "35"     # what nvidia-smi reports for an A100-40GB
    k80 = L.select_knobs(79.2)
    assert k80["card"] == "A100-80GB" and k80["MAX_MEM_GB"] == "72" and k80["RLVR_BATCH"] == "32"
    assert "micro_tokens" not in k80["RL_SET"] and "per_device_batch" not in k80["DPO_SET"]
    # the bf16 9B judge does not leave room for the RL KV cache on 40 GB; NF4 does
    assert "rl_blocked" in L.select_knobs(39.4, "Qwen/Qwen3.5-9B", "")
    assert "rl_blocked" not in L.select_knobs(39.4, "Qwen/Qwen3.5-9B", "nf4")
    assert "rl_blocked" not in L.select_knobs(79.2, "Qwen/Qwen3.5-9B", "")
    with pytest.raises(ValueError):
        L.select_knobs(22.0)


def test_memory_numbers_with_the_judge_off_gpu():
    kv = 0.5 / 1024                                           # GiB per token
    static = 13.6 + 0.6
    gen = static + 32768 * kv                                 # gen_tokens budget
    head = 12288 * 0.85 * 100278 * (2 + 4 + 4) / 2**30        # LM head on completion tokens of a micro_tokens chunk
    logprob = static + 12288 * 4096 * 2 * 32 / 2**30 + 1.5 + head
    assert gen < 31 and logprob < 29 and max(gen, logprob) < 35   # MAX_MEM_GB for 40,960 MiB


def test_memory_numbers_behind_the_40gb_setting():
    kv_mib = 32 * 32 * 128 * 2 * 2 / 2**20                   # layers x kv heads x head dim x (K,V) x bf16
    assert kv_mib == 0.5
    static = 13.6 + 0.6 + L.JUDGE_GIB[("Qwen/Qwen3.5-4B", "")]
    worst_gen = 8 * (2032 + 1024) * kv_mib / 1024             # one ifeval prompt of max length x 8 samples
    old_gen = 16 * (2032 + 1024) * kv_mib / 1024              # micro_batch 16 = 2 prompts x 8 samples
    assert static + worst_gen < 35.5 < static + old_gen
    assert static + 20480 * kv_mib / 1024 < 34                # the gen_tokens budget itself


def test_merge_set_and_memory_ladders():
    assert L.merge_set("micro_batch=8 micro_tokens=8192", "micro_tokens=6144 save_every=10") == \
        "micro_batch=8 micro_tokens=6144 save_every=10"
    s0 = "micro_batch=8 micro_tokens=8192 gen_tokens=20480"
    s1 = L.next_mem_setting(s0, L.RL_MEM_LADDER)
    assert "micro_tokens=6144" in s1 and "gen_tokens=16384" in s1
    s2 = L.next_mem_setting(s1, L.RL_MEM_LADDER)
    assert "micro_tokens=4096" in s2 and L.next_mem_setting(s2, L.RL_MEM_LADDER) is None
    d1 = L.next_mem_setting("save_every=100", L.DPO_MEM_LADDER)       # 80 GB default batch 4 -> 2
    assert "per_device_batch=2" in d1 and "grad_accum=16" in d1
    d2 = L.next_mem_setting(d1, L.DPO_MEM_LADDER)
    assert "per_device_batch=1" in d2 and "grad_accum=32" in d2 and L.next_mem_setting(d2, L.DPO_MEM_LADDER) is None


# ---------------------------------------------------------------- budget decisions
def test_pre_step_decision_mandatory_optional_and_session_cap():
    pend = L.chain_steps(["Qwen/Qwen3.5-4B"])[-15:]            # tail of the evaluation, lm_eval last
    assert L.pre_step_decision("gen_info_model", 2.0, 1.0, pend)[0] == "go"
    assert L.pre_step_decision("gen_info_model", 0.6, 1.0, pend)[0] == "stop"   # 0.3 h > 0.6 - 0.5 reserve
    assert L.pre_step_decision("gen_info_model", 10, 23.3, pend)[0] == "stop"   # session cap
    assert L.pre_step_decision("analysis_123", 0.1, 23.9, pend)[0] == "go"
    # lm_eval (rank 4) needs every higher-priority pending step to fit first; base_rl (rank 2) only ranks 0-1
    rest = ["gen_base_rl", "score_base_rl", "menu_base_rl", "esconv_base_rl", "rlvr_base_rl", "lmeval_info_model"]
    need_rl = sum(L.est_h(s) for s in rest[:5])
    assert L.pre_step_decision("lmeval_info_model", 0.5 + need_rl, 1, rest)[0] == "skip"
    assert L.pre_step_decision("lmeval_info_model", 0.5 + need_rl + 0.35, 1, rest)[0] == "go"
    assert L.pre_step_decision("gen_base_rl", 0.5 + 0.35, 1, rest)[0] == "go"   # lm_eval does not block base_rl
    assert L.rank_of("dpo_train_dpo_all_matched") == L.RANK["control"] > L.RANK["base_rl"]
    assert L.rank_of("rlvr_dpo_noq") == 0 and L.rank_of("score_base_dpo") == L.RANK["base_dpo"]
    # H3 of the core arms and the clinician arm: just below the core evaluation, above base_dpo / base_rl
    for st in ("h3_info_model", "h3a_dpo_noq", "h3_base_sft", "gen_base_rl_clinician", "score_base_rl_clinician"):
        assert L.rank_of(st) == L.RANK["core_extra"] == 1
    assert L.rank_of("h3_base_dpo") == L.RANK["base_dpo"] and L.rank_of("h3_base_rl") == L.RANK["base_rl"]
    # base_dpo must leave room for the pending H3 / clinician work, which in turn only needs the core to fit
    pend = ["h3_info_model", "gen_base_rl_clinician", "score_base_rl_clinician", "gen_base_dpo"]
    extra = L.est_h("h3_info_model") + L.est_h("gen_base_rl_clinician") + L.est_h("score_base_rl_clinician")
    assert L.pre_step_decision("gen_base_dpo", 0.5 + extra + 0.29, 1, pend)[0] == "skip"
    assert L.pre_step_decision("gen_base_dpo", 0.5 + extra + 0.31, 1, pend)[0] == "go"
    assert L.pre_step_decision("h3_info_model", 0.5 + 0.31, 1, pend)[0] == "go"


def test_trainer_need_is_one_checkpoint_interval():
    prog = {"dpo": {"ckpt_interval_h": 1.1, "remaining_h": 9.0}, "rl": {"ckpt_interval_h": 0.5, "remaining_h": 12}}
    assert L.need_h("dpo_train_dpo_noq", None, prog) == 1.1 and L.est_h("dpo_train_dpo_noq", None, prog) == 9.0
    assert L.pre_step_decision("rl_train", 1.2, 1, ["rl_train"], None, prog)[0] == "go"   # 0.5 <= 0.7
    assert L.pre_step_decision("rl_train", 0.9, 1, ["rl_train"], None, prog)[0] == "stop"


def _prog(dpo_ckpt=0, dpo_t=35.0, rl_ckpt=0, rl_t=170.0, knobs=None):
    knobs = knobs or {}
    dt, rt = int(knobs.get("DPO_STEPS", L.DPO_EPOCH_STEPS)), int(knobs.get("RL_STEPS", 300))
    return {"dpo": {"t_step_s": dpo_t, "ckpt": dpo_ckpt, "target": dt, "save_every": 100,
                    "remaining_h": (dt - dpo_ckpt) * dpo_t / H * 1.06, "ckpt_interval_h": 100 * dpo_t / H},
            "rl": {"t_step_s": rl_t, "ckpt": rl_ckpt, "target": rt, "save_every": 10,
                   "remaining_h": (rt - rl_ckpt) * rl_t * 1.15 / H, "ckpt_interval_h": 10 * rl_t * 1.15 / H}}


def test_replan_fresh_project_and_squeezes():
    pend = [s for s in L.chain_steps(["Qwen/Qwen3.5-4B"]) if not s.startswith(("download_", "preflight"))]
    p = L.replan(49.5, pend, _prog(), {})
    assert 9 < float(p["env"]["DPO_BUDGET_H"]) <= L.PLAN_DPO_H and 8 < float(p["env"]["RL_BUDGET_H"]) <= L.PLAN_RL_H
    assert not p["knobs"]
    # DPO half done but only 15 h left: DPO is cut to a checkpoint multiple, leaving >= RL_MIN_H for RL
    pend2 = [s for s in pend if s not in ("qop_calibration", "dpo_preflight")]
    p2 = L.replan(15.0, pend2, _prog(dpo_ckpt=700, dpo_t=60.0), {})
    assert "DPO_STEPS" not in p2["knobs"]                  # never the horizon of a started run (LR collapse)
    steps = int(p2["knobs"]["DPO_STOP"])
    assert 700 <= steps < L.DPO_EPOCH_STEPS and steps % 100 == 0
    assert float(p2["env"]["RL_BUDGET_H"]) >= L.RL_MIN_H - 1e-6
    # RL in progress and short of time: RL_STEPS cut to a multiple of 10 at or above the current checkpoint
    pend3 = ["rl_train", "merge_info_model"] + [x for a in L.CORE_ARMS for x in L.arm_steps(a)]
    p3 = L.replan(8.0, pend3, _prog(rl_ckpt=120), {})
    r = int(p3["knobs"]["RL_STEPS"])
    assert 120 <= r < 300 and r % 10 == 0


# ---------------------------------------------------------------- sync safety (the store: a LocalDirMirror here)
def _store(tmp_path, name="store"):
    return Mr.LocalDirMirror(tmp_path / name, tmp_path / f"{name}_local")


def _put_ckpt(store, src: Path, rel_dir: str):
    """Store a checkpoint the way sync does (files + _COMPLETE.json, one commit)."""
    want = {f.name: f.stat().st_size for f in src.iterdir() if f.is_file()}
    for n in want:
        store.put_file(f"{rel_dir}/{n}", src / n)
    store.put_bytes(f"{rel_dir}/_COMPLETE.json", json.dumps({"files": want}).encode())
    assert store.commit("test ckpt")
def _ckpt(d: Path, rl=True, size=10):
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"x" * size)
    (d / "adapter_config.json").write_text("{}")
    (d / ("trainer.pt" if rl else "trainer_state.json")).write_bytes(b"s")


def test_sync_stores_complete_checkpoints_and_prunes_old_optimizers(tmp_path):
    repo, store = tmp_path / "repo", _store(tmp_path)
    run = repo / "results" / "info_model" / "rl_info"
    for s in (10, 20, 30):
        _ckpt(run / f"ckpt_{s:05d}")
    _ckpt(run / "ckpt_00040")                               # newer than latest: being written
    (run / "ckpt_00050").mkdir()                            # no files yet
    (run / "checkpoint-60").mkdir()                         # HF in-progress dir (DPO)
    (run / "latest").write_text("ckpt_00030")
    (run / "train_log.jsonl").write_text('{"step": 1}\n{"step": 2}\n{"step": 3, "rew')   # line being written
    (run / "x.jsonl.partial").write_text("tmp")
    pre = repo / "results" / "info_model" / "_rl_preflight"
    _ckpt(pre / "ckpt_00003")
    (pre / "latest").write_text("ckpt_00003")
    (pre / "train_log.jsonl").write_text('{"mem_gb": 30}\n')
    st = L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "state.json"), keep_opt=2)
    m = store.root / "mirror" / "results" / "info_model" / "rl_info"
    assert st["committed"] and st["ckpts"] == 3 and not st["errors"]
    assert sorted(p.name for p in m.iterdir() if p.is_dir()) == ["ckpt_00010", "ckpt_00020", "ckpt_00030"]
    assert not (m / "ckpt_00010" / "trainer.pt").exists()                      # optimizer only for the newest two
    assert (m / "ckpt_00020" / "trainer.pt").exists() and (m / "ckpt_00030" / "trainer.pt").exists()
    assert (m / "latest").read_text() == "ckpt_00030" and L.ckpt_valid(store, "mirror/results/info_model/rl_info/ckpt_00030")
    assert L.ckpt_valid(store, "mirror/results/info_model/rl_info/ckpt_00010")     # adapter-only, still valid
    assert (m / "train_log.jsonl").read_text() == '{"step": 1}\n{"step": 2}\n'      # complete lines only
    assert not (m / "x.jsonl.partial").exists()
    assert not (store.root / "mirror" / "results" / "info_model" / "_rl_preflight" / "ckpt_00003").exists()
    assert (store.root / "mirror" / "results" / "info_model" / "_rl_preflight" / "train_log.jsonl").exists()
    # next checkpoint completes: stored, the optimizer of ckpt_00020 pruned (manifest rewritten), latest advanced
    (run / "latest").write_text("ckpt_00040")
    st2 = L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "state.json"), keep_opt=2)
    assert st2["ckpts"] == 1 and st2["pruned"] == 1 and st2["files"] == 0
    assert not (m / "ckpt_00020" / "trainer.pt").exists() and L.ckpt_valid(store, "mirror/results/info_model/rl_info/ckpt_00020")
    assert (m / "latest").read_text() == "ckpt_00040"


def test_restore_takes_the_newest_valid_checkpoint_and_never_overwrites_local(tmp_path):
    repo, store = tmp_path / "repo", _store(tmp_path)
    src = tmp_path / "src" / "results" / "info_model" / "dpo_noq"
    for s in (100, 200):
        _ckpt(src / f"ckpt_{s:05d}", rl=False)
        _put_ckpt(store, src / f"ckpt_{s:05d}", f"mirror/results/info_model/dpo_noq/ckpt_{s:05d}")
    md = store.root / "mirror" / "results" / "info_model" / "dpo_noq"
    (md / "latest").write_text("ckpt_00200")
    # a store whose newest checkpoint does not match its manifest (belt and braces: impossible on the Hub)
    (md / "ckpt_00200" / "adapter_model.safetensors").write_bytes(b"x" * 3)
    (md / "eval_log.jsonl").write_text('{"step": 200}\n')
    (repo / "results" / "info_model" / "dpo_noq").mkdir(parents=True)
    (repo / "results" / "info_model" / "dpo_noq" / "eval_log.jsonl").write_text("LOCAL\n")
    st = L.restore_from_mirror(store, repo, L.SyncState(tmp_path / "s.json"))
    loc = repo / "results" / "info_model" / "dpo_noq"
    assert (loc / "latest").read_text() == "ckpt_00100" and (loc / "ckpt_00100" / "trainer_state.json").exists()
    assert not (loc / "ckpt_00200").exists() and st["invalid_ckpts"] == ["results/info_model/dpo_noq/ckpt_00200"]
    assert (loc / "eval_log.jsonl").read_text() == "LOCAL\n"
    assert L.ckpt_step(loc) == 100


def _markers(repo: Path, names):
    d = repo / "logs" / "info_model_done"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_text("t")


def test_invalidate_markers_after_new_session(tmp_path):
    repo = tmp_path
    base = ["preflight", "download_allenai_Olmo-3-7B-Instruct-SFT", "qop_calibration", "dpo_preflight",
            "dpo_train_dpo_noq", "merge_dpo_noq", "grpo_preflight"]
    _markers(repo, base)
    removed = L.invalidate_markers(repo)
    assert {"preflight", "download_allenai_Olmo-3-7B-Instruct-SFT", "merge_dpo_noq"} <= set(removed)
    assert "dpo_train_dpo_noq" in L.done_steps(repo)
    # RL done and merged, every dpo_noq-dependent step done, info_model evaluation pending
    _markers(repo, ["merge_dpo_noq", "rl_train", "merge_info_model"] + [f"{k}_dpo_noq" for k in
             ("gen", "score", "menu", "esconv", "rlvr", "lmeval")])
    removed = L.invalidate_markers(repo)
    assert "merge_info_model" in removed and "merge_dpo_noq" in removed   # re-merging info_model needs dpo_noq
    # everything that needs the merged models done: nothing to re-merge
    _markers(repo, ["merge_dpo_noq", "merge_info_model"] + [f"{k}_{a}" for a in ("info_model", "dpo_noq") for k in
             ("gen", "score", "h3", "h3a", "menu", "esconv", "rlvr", "lmeval")])
    assert L.invalidate_markers(repo) == []
    # ... unless the merged deliverable must still be exported
    assert "merge_info_model" in L.invalidate_markers(repo, {"info_model"})


def test_needed_repos(tmp_path):
    arms = ["info_model", "dpo_noq", "base_sft", "base_dpo", "base_rl"]
    j = "Qwen/Qwen3.5-4B"
    assert L.needed_repos(tmp_path, j, arms) == ["allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO",
                                                 "allenai/Olmo-3-7B-Instruct", j]
    done = ["dpo_preflight", "dpo_train_dpo_noq", "merge_dpo_noq", "qop_calibration", "grpo_preflight", "rl_train"]
    for a in ("base_sft", "base_dpo"):
        done += [f"{k}_{a}" for k in ("gen", "score", "h3", "h3a", "menu", "esconv", "rlvr", "lmeval")]
    done += ["score_info_model", "score_dpo_noq", "score_base_rl"]
    _markers(tmp_path, done)
    assert L.needed_repos(tmp_path, j, arms) == ["allenai/Olmo-3-7B-Instruct"]
    # only the clinician arm left on the Instruct model: still needs that repo and the judge for its scoring
    _markers(tmp_path, [f"{k}_base_rl" for k in ("gen", "h3", "h3a", "menu", "esconv", "rlvr", "lmeval")])
    assert L.needed_repos(tmp_path, j, arms + ["base_rl_clinician"]) == ["allenai/Olmo-3-7B-Instruct", j]
    _markers(tmp_path, ["gen_base_rl_clinician", "score_base_rl_clinician"])
    assert L.needed_repos(tmp_path, j, arms + ["base_rl_clinician"]) == []


# ---------------------------------------------------------------- exits and whitelist
def test_classify_exit():
    assert L.classify_exit(14, "[grpo_preflight] OVER BUDGET ... Options: RL_STEPS=217 (~13 h)", "") == \
        {"kind": "rl_budget", "fit": 217}
    banner = "=== info_model chain start ... DPO_STEPS=1300 RL_STEPS=250 ...\n"
    assert L.classify_exit(12, banner + "[dpo_preflight] OVER BUDGET: ... Options: DPO_STEPS=1100 (partial", "")["fit"] == 1100
    assert L.classify_exit(14, banner + "[grpo_preflight] OVER BUDGET: ... Options: RL_STEPS=180 (~", "")["fit"] == 180
    assert L.classify_exit(12, banner + "no guard line", "")["fit"] is None   # never the banner's value
    assert L.classify_exit(17, "", "")["kind"] == "dpo_horizon"
    tail = "=== preflight SKIP\n=== rl_train exit=1 end 2026\n=== STOP: RL stage failed"
    assert L.classify_exit(1, tail, "torch.OutOfMemoryError: CUDA out of memory.") == {"kind": "oom", "step": "rl_train"}
    assert L.classify_exit(1, tail, "requests.exceptions.ConnectionError: HTTPSConnectionPool")["kind"] == "network"
    assert L.classify_exit(1, tail, "KeyError: 'rlvr_kind'")["kind"] == "unknown"
    assert L.classify_exit(16, "", "")["kind"] == "judge_gate"


def test_validate_knob_whitelist():
    ctx = {"done": set(), "vram_gib": 39.4, "rl_started": False,
           "calibration": {"0.4": {"evidence": 0.81, "precision": 0.8}, "0.5": {"evidence": 0.79, "precision": 0.9}}}
    ok = lambda n, v, c=ctx: L.validate_knob(n, v, c)[0]   # noqa: E731
    assert ok("RL_STEPS", "200") and not ok("RL_STEPS", "400") and not ok("STEPS", "3")
    assert ok("DPO_STEPS", "1000") and not ok("DPO_STEPS", "5")
    assert ok("RL_SET", "micro_tokens=6144 gen_tokens=16384") and not ok("RL_SET", "lr=1e-4")
    assert not ok("RL_SET", "kl_beta=0") and not ok("RL_SET", "micro_tokens=999999")
    assert ok("DPO_SET", "per_device_batch=1 grad_accum=32") and not ok("DPO_SET", "per_device_batch=1 grad_accum=16")
    assert ok("MIN_CONF", "0.4") and not ok("MIN_CONF", "0.5") and not ok("MIN_CONF", "0.3")
    assert not ok("RL_BUDGET_H", "0") and ok("RL_BUDGET_H", "10")
    assert ok("SKIP_ARMS", "base_rl base_dpo") and not ok("SKIP_ARMS", "base_sft")
    assert ok("JUDGE", "Qwen/Qwen3.5-9B") and not ok("JUDGE", "gpt-judge")
    started = {**ctx, "rl_started": True}
    assert not ok("JUDGE", "Qwen/Qwen3.5-9B", started) and not ok("MIN_CONF", "0.4", started)
    assert not ok("RL_SET", "rlvr.max_new_tokens=768", started) and ok("RL_SET", "micro_tokens=4096", started)
    assert not ok("MAX_MEM_GB", "60") and ok("MAX_MEM_GB", "34")


def test_reset_preflight(tmp_path):
    _markers(tmp_path, ["grpo_preflight", "rl_train"])
    (tmp_path / "results" / "info_model" / "_rl_preflight").mkdir(parents=True)
    L.reset_preflight(tmp_path, "rl")
    assert L.done_steps(tmp_path) == {"rl_train"}
    assert not (tmp_path / "results" / "info_model" / "_rl_preflight").exists()


def test_chain_steps_order_matches_priority():
    s = L.chain_steps(["Qwen/Qwen3.5-4B"], control=True)
    assert s.index("gen_info_model") < s.index("gen_dpo_noq") < s.index("gen_base_sft") < \
        s.index("gen_base_rl_clinician") < s.index("gen_base_dpo") < s.index("gen_base_rl") < \
        s.index("gen_dpo_all_matched") < s.index("lmeval_info_model")
    assert [x for x in s if x.endswith("_base_rl_clinician")] == ["gen_base_rl_clinician", "score_base_rl_clinician"]
    assert "h3_info_model" in s and "h3a_base_rl" in s and "lmeval_base_rl_clinician" not in s
    assert L.stage_of("h3_dpo_noq") == "eval_h3" and L.stage_of("score_base_rl_clinician") == "eval_clinician"
    assert json.dumps(s)


def test_chain_steps_match_the_dry_run():
    """colab_lib's step list (used by the hook's priority rule and STATUS) equals what the real chain runs."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, DRY="1", JUDGE="Qwen/Qwen3.5-4B")
    out = subprocess.run(["bash", str(root / "scripts" / "run_info_model.sh")], cwd=root, env=env,
                         capture_output=True, text=True).stdout
    dry = [l.split("]")[0][len("DRY ["):] for l in out.splitlines() if l.startswith("DRY [")]
    dry = [x for x in dry if not x.startswith(("download_", "dpo_projection", "grpo_projection", "analysis_"))]
    assert dry == [x for x in L.chain_steps(["Qwen/Qwen3.5-4B"]) if not x.startswith("download_")]


def test_supervisor_loop_validates_and_caps(tmp_path, monkeypatch):
    import types
    import supervisor as S

    class B:
        def __init__(self, **k):
            self.__dict__.update(k)

    script = [
        types.SimpleNamespace(stop_reason="tool_use", content=[
            B(type="tool_use", id="1", name="set_knob", input={"name": "RL_STEPS", "value": "150", "reason": "guard"}),
            B(type="tool_use", id="2", name="set_knob", input={"name": "RL_SET", "value": "kl_beta=0", "reason": "x"}),
            B(type="tool_use", id="3", name="restart_chain", input={"reason": "r"})]),
        types.SimpleNamespace(stop_reason="tool_use", content=[
            B(type="tool_use", id="4", name="stop_session", input={"reason": "unclear traceback"}),
            B(type="tool_use", id="5", name="write_status", input={"note": "n"})]),
    ]
    sent = []

    class Msgs:
        def create(self, **kw):
            sent.append(kw)
            return script[len(sent) - 1]

    fake = types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(beta=types.SimpleNamespace(messages=Msgs())))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    acts = S.run({"readonly": False, "progress": {"rl": {"ckpt": 0}}, "done": []}, tmp_path)
    assert sent[0]["model"] == "claude-opus-5-5" and sent[0]["fallbacks"] == "default"
    assert {"tool": "set_knob", "name": "RL_STEPS", "value": "150", "reason": "guard"} in acts
    assert not any(a.get("name") == "RL_SET" for a in acts)                 # rejected by the whitelist
    assert not any(a["tool"] == "restart_chain" for a in acts)              # stop_session wins over restart
    assert len(sent) == 2                                                   # tool-call cap (4) ends the loop
    tr = sent[1]["messages"][2]["content"]
    assert tr[1]["is_error"] and "rejected" in tr[1]["content"]
    # read-only poll: only notes survive, and only write_status is offered
    sent.clear()
    script[:] = [types.SimpleNamespace(stop_reason="end_turn", content=[
        B(type="tool_use", id="9", name="write_status", input={"note": "healthy"})])]
    acts = S.run({"readonly": True}, tmp_path)
    assert acts == [{"tool": "write_status", "note": "healthy"}]
    assert [t["name"] for t in sent[0]["tools"]] == ["write_status"]


def test_hf_quant_kwargs():
    pytest.importorskip("torch")
    from pals.backends.hf import quant_kwargs
    import torch
    assert quant_kwargs(None, torch.bfloat16) == {} and quant_kwargs("", torch.bfloat16) == {}
    with pytest.raises(ValueError):
        quant_kwargs("fp8", torch.bfloat16)
    q = quant_kwargs("nf4", torch.bfloat16)["quantization_config"]
    assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4"



# ---------------------------------------------------------------- review round (2026-10-25 late)
def test_dpo_knobs_after_start_and_card_aware_rules():
    ctx = {"done": set(), "vram_gib": 40.0, "rl_started": False, "dpo_started": True, "dpo_ckpt": 700}
    ok = lambda n, v, c=ctx: L.validate_knob(n, v, c)[0]   # noqa: E731
    assert not ok("DPO_STEPS", "1000") and "DPO_STOP" in L.validate_knob("DPO_STEPS", "1000", ctx)[2]
    assert ok("DPO_STEPS", "1000", {**ctx, "dpo_started": False})
    assert ok("DPO_STOP", "900") and not ok("DPO_STOP", "600") and not ok("DPO_STOP", "2000")
    assert not ok("RL_SET", "gen_tokens=65536") and ok("RL_SET", "gen_tokens=65536", {**ctx, "vram_gib": 80.0})
    assert not ok("RL_SET", "micro_tokens=16384") and not ok("DPO_SET", "per_device_batch=4 grad_accum=8")


def test_deletions_reach_the_store(tmp_path):
    repo, store = tmp_path / "repo", _store(tmp_path)
    for base in (repo, store.root / "mirror"):
        _markers(base, ["grpo_preflight", "qop_calibration"])
        (base / "results" / "info_model" / "_rl_preflight").mkdir(parents=True)
        (base / "results" / "info_model" / "_rl_preflight" / "train_log.jsonl").write_text("{}\n")
    L.reset_preflight(repo, "rl", store)
    L.mirror_unlink(repo, store, "logs/info_model_done/qop_calibration")
    for base in (repo, store.root / "mirror"):
        assert L.done_steps(base) == set() and not (base / "results" / "info_model" / "_rl_preflight").exists()
    L.restore_from_mirror(store, repo)                      # and a restore no longer brings them back
    assert L.done_steps(repo) == set()


def test_trainer_marker_durability(tmp_path):
    """R1: a trainer marker without its final checkpoint on the store must not survive a restore."""
    repo, store = tmp_path / "repo", _store(tmp_path)
    run = repo / "results" / "info_model" / "dpo_noq"
    for s_ in (1400, 1439):
        _ckpt(run / f"ckpt_{s_:05d}", rl=False)
    (run / "latest").write_text("ckpt_01439")
    _markers(repo, ["dpo_train_dpo_noq"])
    m = store.root / "mirror"
    L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "s1.json"))        # unrecorded marker: not synced
    assert "dpo_train_dpo_noq" not in L.done_steps(m)
    assert L.record_trainer_marker(repo, "dpo_train_dpo_noq") == "ckpt_01439"
    L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "s2.json"))
    assert L.final_ckpt_of(m / "logs" / "info_model_done" / "dpo_train_dpo_noq") == "ckpt_01439"
    # a store where the final checkpoint is missing (a marker that landed without it)
    import shutil
    shutil.rmtree(m / "results" / "info_model" / "dpo_noq" / "ckpt_01439")
    fresh = tmp_path / "fresh"
    L.restore_from_mirror(store, fresh)
    assert (fresh / "results" / "info_model" / "dpo_noq" / "latest").read_text() == "ckpt_01400"
    removed = L.invalidate_markers(fresh, mirror=store)
    assert "dpo_train_dpo_noq" in removed and "dpo_train_dpo_noq" not in L.done_steps(fresh) | L.done_steps(m)
    # an intact store keeps the marker
    _put_ckpt(store, run / "ckpt_01439", "mirror/results/info_model/dpo_noq/ckpt_01439")
    (m / "logs" / "info_model_done" / "dpo_train_dpo_noq").write_text("t final=ckpt_01439\n")
    fresh2 = tmp_path / "fresh2"
    L.restore_from_mirror(store, fresh2)
    assert "dpo_train_dpo_noq" not in L.invalidate_markers(fresh2, mirror=store)


def test_ckpt_lag_vm_age_and_adapter_sha(tmp_path):
    repo, store = tmp_path / "repo", _store(tmp_path)
    run = repo / "results" / "info_model" / "rl_info"
    _ckpt(run / "ckpt_00010")
    (run / "latest").write_text("ckpt_00010")
    os.utime(run / "latest", (1000.0, 1000.0))
    assert L.ckpt_lag_s(repo, store, "rl_info", now=4600.0) == 3600.0      # not on the store for an hour
    _put_ckpt(store, run / "ckpt_00010", "mirror/results/info_model/rl_info/ckpt_00010")
    assert L.ckpt_lag_s(repo, store, "rl_info", now=4600.0) == 0.0
    assert L.ckpt_lag_s(repo, store, "dpo_noq") == 0.0
    assert L.vm_age_h(5.0) >= 5.0
    a = L.adapter_sha(run)
    assert a and len(a) == 64 and L.adapter_sha(tmp_path / "none") is None


def test_eval_markers_record_outputs_and_are_dropped_without_them(tmp_path):
    repo, store = tmp_path / "repo", _store(tmp_path)
    m = store.root / "mirror"
    _markers(repo, ["gen_info_model", "rlvr_dpo_noq", "h3a_base_sft"])
    out = repo / "results" / "info_rl" / "eval" / "info_model" / "generations.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text('{"a": 1}\n')
    (repo / "results" / "info_model" / "eval" / "dpo_noq").mkdir(parents=True)
    (repo / "results" / "info_model" / "eval" / "dpo_noq" / "rlvr.json").write_text("{}")
    assert L.record_eval_marker(repo, "gen_info_model") == ["results/info_rl/eval/info_model/generations.jsonl"]
    assert L.record_eval_marker(repo, "rlvr_dpo_noq") == ["results/info_model/eval/dpo_noq/rlvr.json"]
    L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "s.json"))
    synced = L.done_steps(m)
    assert {"gen_info_model", "rlvr_dpo_noq"} <= synced and "h3a_base_sft" not in synced   # unrecorded: not synced
    (m / "results" / "info_model" / "eval" / "dpo_noq" / "rlvr.json").unlink()     # the output is missing
    fresh = tmp_path / "fresh"
    L.restore_from_mirror(store, fresh)
    removed = L.invalidate_markers(fresh, mirror=store)
    assert "rlvr_dpo_noq" in removed and "gen_info_model" not in removed
    assert "rlvr_dpo_noq" not in L.done_steps(m)


def test_failed_commit_is_never_a_success(tmp_path):
    """A commit that fails leaves the data staged and the sync unmarked: the next sync retries it."""
    repo, store = tmp_path / "repo", _store(tmp_path)
    f = repo / "results" / "info_model" / "a.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    real = store._apply
    store._apply = lambda *a: (_ for _ in ()).throw(OSError("quota exceeded"))
    st = L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "s.json"))
    assert st["committed"] is False and "quota exceeded" in st["errors"][-1] and store.last_error
    assert not (store.root / "mirror" / "results" / "info_model" / "a.json").exists()
    store._apply = real
    st = L.sync_to_mirror(repo, store, L.SyncState(tmp_path / "s.json"))
    assert st["committed"] and (store.root / "mirror" / "results" / "info_model" / "a.json").exists()


def test_container_age_from_pid1(tmp_path):
    proc = tmp_path / "proc"
    (proc / "1").mkdir(parents=True)
    (proc / "uptime").write_text("100000.0 5.0\n")                 # the HOST has been up ~27.8 h
    tck = os.sysconf("SC_CLK_TCK")
    start = (100000.0 - 1800.0) * tck                               # PID 1 started 30 min ago
    fields = ["S"] + ["0"] * 18 + [str(int(start))] + ["0"] * 10    # fields 3.. ; field 22 = starttime
    (proc / "1" / "stat").write_text("1 (docker-init) " + " ".join(fields) + "\n")
    a = L.container_age_h(proc)
    assert a["uptime"] == pytest.approx(27.78, abs=0.01) and a["pid1"] == pytest.approx(0.5, abs=0.01)
    assert L.vm_age_h(2.0, offset_h=0.5) == 2.5
    assert L.container_age_h(tmp_path / "nope") == {"uptime": None, "pid1": None}


def test_measured_estimate_carries_across_arms():
    led = L.new_ledger(50)
    L.start_session(led, "s", "g", 40, now=0, pad_h=0)
    L.step_start(led, "s", "h3_info_model", 0)
    L.step_end(led, "s", "h3_info_model", 0, 0.5 * H)
    L.step_start(led, "s", "h3a_info_model", 0.5 * H)
    L.step_end(led, "s", "h3a_info_model", 0, 0.51 * H)
    assert L.est_h("h3_base_rl", led) == 0.5                      # first measured H3 replaces the 0.3 h guess
    assert L.est_h("h3a_dpo_noq", led) == pytest.approx(0.01)
    assert L.est_h("gen_base_rl", led) == L.EST_H["gen"]


def test_lost_session_with_adopted_orphan_counts_until_now():
    led = L.new_ledger(50)
    L.start_session(led, "a", "g", 40, now=0, pad_h=0)
    L.heartbeat(led, "a", 1 * H)
    L.start_session(led, "b", "g", 40, now=3 * H, pad_h=0, orphan_alive=True)
    assert led["sessions"][0]["end"] == 3 * H and "orphaned" in led["sessions"][0]["end_reason"]


def test_vm_age_policy(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("COLAB_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("PALS_MIRROR", "local:" + str(tmp_path / "drive"))
    monkeypatch.setenv("REPO", str(tmp_path / "repo"))
    import session as S
    S = importlib.reload(S)
    monkeypatch.setattr(S.L, "container_age_h", lambda: {"uptime": 400.0, "pid1": 30.0})
    notes = []
    a = S.record_vm_age(notes)                                        # >= 24 h: implausible, driver time
    assert a["source"].startswith("driver time") and notes and "WARNING" in notes[0]
    assert S.vm_age_now(1.0) == pytest.approx(1.0, abs=0.01)
    (tmp_path / "local" / "vm_age.json").unlink()
    monkeypatch.setattr(S.L, "container_age_h", lambda: {"uptime": 400.0, "pid1": 2.0})
    notes = []
    S.record_vm_age(notes)                                            # cells 1-2 run 2 h ago: trusted, warned
    assert S.vm_age_now(0.0) == pytest.approx(2.0, abs=0.01) and "WARNING" in notes[0]
    (tmp_path / "local" / "vm_age.json").unlink()
    monkeypatch.setattr(S.L, "container_age_h", lambda: {"uptime": 400.0, "pid1": 0.4})
    S.record_vm_age([])
    assert S.vm_age_now(0.0) == pytest.approx(0.4, abs=0.01)          # VM idle 24 min before the first driver
    assert S.record_vm_age([])["pid1_age_h"] == 0.4                   # later drivers keep the first record



def test_lmeval_marker_records_its_results_files(tmp_path):
    _markers(tmp_path, ["lmeval_info_model"])
    d = tmp_path / "results" / "info_model" / "eval" / "info_model" / "lmeval" / "models__merged__info_model"
    d.mkdir(parents=True)
    (d / "results_2026-11-01.json").write_text("{}")
    assert L.record_eval_marker(tmp_path, "lmeval_info_model") == [
        "results/info_model/eval/info_model/lmeval/models__merged__info_model/results_2026-11-01.json"]


def test_chain_alive_ignores_unrelated_process_groups(tmp_path, monkeypatch):
    import importlib
    import subprocess
    monkeypatch.setenv("COLAB_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("REPO", str(tmp_path / "repo"))
    import session as S
    S = importlib.reload(S)
    (tmp_path / "local").mkdir()
    q = subprocess.Popen(["sleep", "30"], start_new_session=True)       # e.g. a recycled pid: not our chain
    try:
        (tmp_path / "local" / "chain.pid").write_text(str(q.pid))
        assert S.chain_alive() is None
        (tmp_path / "local" / "driver.pid").write_text(str(q.pid))
        assert S.other_driver_alive() is None                          # alive, but not `session.py run`
    finally:
        q.kill()
