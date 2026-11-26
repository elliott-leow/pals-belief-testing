"""DPO stage: data prep / length filter, completion masks, one TRL step on a tiny random model, save -> resume.

CPU only. The tokenizer is the cached Qwen/Qwen3.5-0.8B one; the model is a ~8M-param Qwen2 built from config.
"""
import json
import os

import pytest

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch = pytest.importorskip("torch")
pytest.importorskip("trl")
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from pals import dpo_train as D  # noqa: E402

TOK_REPO = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(scope="module")
def tok():
    try:
        t = AutoTokenizer.from_pretrained(TOK_REPO, local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer not cached: {e}")
    if t.pad_token is None:
        t.pad_token = t.eos_token
    return t


def tiny_model(tok):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024,
                      tie_word_embeddings=True, pad_token_id=tok.pad_token_id)
    m = Qwen2ForCausalLM(cfg)
    assert sum(p.numel() for p in m.parameters()) < 10_000_000
    return m


def pair(i, prompt="What is the capital of France?", chosen="Paris is the capital.", rejected="Lyon, I think.",
         multi=False):
    p = [{"role": "user", "content": prompt}]
    if multi:
        p = [{"role": "user", "content": "Hi there."}, {"role": "assistant", "content": "Hello! How can I help?"}] + p
    return {"pair": i, "prompt_id": f"p{i}", "preference_type": "delta_learning", "chosen_model": "a",
            "rejected_model": "b", "edited": False, "questions_cut": {"chosen": 0, "rejected": 0}, "prompt": p,
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}]}


def cfg_for(tmp_path, data, **kw):
    c = D.merge(D.DEFAULTS, {"data": str(data), "cache_dir": str(tmp_path / "cache"), "model": TOK_REPO,
                             "max_length": 128, "max_prompt_length": 96, "n_eval": 2, "per_device_batch": 2,
                             "grad_accum": 1, "eval_batch": 2, "logging_steps": 1, "eval_every": 100,
                             "save_every": 1, "num_proc": 1, "lr": 1e-3, "warmup_ratio": 0.0,
                             "grad_checkpointing": False, "lora": {"r": 4, "alpha": 8, "dropout": 0.0}})
    return D.merge(c, kw)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# (a) -------------------------------------------------------------------------------------------------------------
def test_length_filter_drops_long_keeps_normal(tmp_path, tok):
    long = pair(1, chosen="word " * 400)                 # prompt + longer reply >> 128 tokens
    rows = [pair(0), long, pair(2), pair(3, multi=True), pair(4, prompt="x " * 200), pair(5, rejected="Paris is the capital.")]
    data = write(tmp_path / "d.jsonl", rows)
    cfg = cfg_for(tmp_path, data, n_eval=1)
    tr, ev, st = D.prepare(cfg, tok)
    assert st["n_raw"] == 6
    assert st["dropped_by_reason"] == {"too_long": 1, "prompt_too_long": 1, "identical_replies": 1}
    assert st["dropped_by_reason_and_type"]["delta_learning:too_long"] == 1
    assert st["n_kept"] == 3 and len(tr) + len(ev) == 3 and len(ev) == 1
    assert set(tr.column_names) == {"prompt_ids", "chosen_ids", "rejected_ids", "length"}
    for r in list(tr) + list(ev):
        assert len(r["prompt_ids"]) + max(len(r["chosen_ids"]), len(r["rejected_ids"])) <= cfg["max_length"]
    # second call hits the cache
    _, _, st2 = D.prepare(cfg, tok)
    assert st2["cache"] == st["cache"] and st2["n_kept"] == 3


def test_eval_holdout_is_deterministic_by_prompt_id():
    ids = [f"p{i % 50}" for i in range(120)]
    a, b = D.eval_prompt_ids(ids, 10), D.eval_prompt_ids(list(reversed(ids)), 10)
    assert a == b and sum(ids.count(p) for p in a) >= 10


# (b) -------------------------------------------------------------------------------------------------------------
def test_completion_mask_covers_only_assistant_reply(tok):
    from trl.trainer.dpo_trainer import DataCollatorForPreference
    ex = pair(0, chosen="Paris is the capital.", rejected="Lyon, I think.", multi=True)
    row = D.tokenize_pair(ex, tok, 512, 384)
    assert row["drop"] == "" and row["prefix_ok"]
    gen = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True, **D.chat_kwargs(tok))
    assert tok.decode(row["prompt_ids"]) == gen                  # whole multi-turn prompt + generation header
    batch = DataCollatorForPreference(pad_token_id=tok.pad_token_id)(
        [{k: row[k] for k in ("prompt_ids", "chosen_ids", "rejected_ids")}])
    ids, mask = batch["input_ids"], batch["completion_mask"]
    for j, reply in enumerate(["Paris is the capital.", "Lyon, I think."]):
        comp = tok.decode(ids[j][mask[j].bool()])
        assert comp.startswith(reply)
        rest = comp[len(reply):]
        assert "<|im_start|>" not in comp and "user" not in rest and rest.strip() in {"<|im_end|>", tok.eos_token}
        n_prompt = len(row["prompt_ids"])
        assert mask[j][:n_prompt].sum() == 0                     # no prompt token (incl. earlier assistant turn)


# (c) -------------------------------------------------------------------------------------------------------------
def _seq_logps(model, batch, ref):
    from contextlib import nullcontext
    ctx = model.disable_adapter() if ref else nullcontext()
    with torch.no_grad(), ctx:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    lp = torch.log_softmax(logits.float(), -1).gather(-1, batch["input_ids"][:, 1:, None])[..., 0]
    return (lp * batch["completion_mask"][:, 1:]).sum(1)


def test_one_step_lowers_dpo_loss_and_keeps_reference(tmp_path, tok):
    data = write(tmp_path / "d.jsonl", [pair(i, chosen=f"Paris, answer {i}.", rejected=f"Lyon {i}?")
                                        for i in range(6)])
    cfg = cfg_for(tmp_path, data)
    tr_ds, ev_ds, _ = D.prepare(cfg, tok)
    trainer = D.build_trainer(cfg, tmp_path / "run", tok, tiny_model(tok), tr_ds, ev_ds)
    model = trainer.model
    batch = trainer.data_collator([tr_ds[0], tr_ds[1]])
    model.train()
    ref0 = _seq_logps(model, batch, ref=True)
    pol0 = _seq_logps(model, batch, ref=False)
    assert torch.allclose(ref0, pol0, atol=1e-5)                 # LoRA B = 0: policy starts at the reference
    loss0 = trainer.compute_loss(model, batch)
    assert abs(loss0.item() - 0.6931) < 1e-3                     # -log sigmoid(0)
    opt = trainer.create_optimizer()
    loss0.backward()
    opt.step()
    opt.zero_grad()
    loss1 = trainer.compute_loss(model, batch)
    assert loss1.item() < loss0.item()
    assert torch.allclose(_seq_logps(model, batch, ref=True), ref0, atol=1e-6)
    assert not torch.allclose(_seq_logps(model, batch, ref=False), pol0, atol=1e-6)


# (d) -------------------------------------------------------------------------------------------------------------
def test_save_latest_resume(tmp_path, tok):
    data = write(tmp_path / "d.jsonl", [pair(i, chosen=f"Paris {i}.", rejected=f"Lyon {i}.") for i in range(10)])
    out = tmp_path / "run"
    cfg = cfg_for(tmp_path, data, max_steps=2)
    t1 = D.train(cfg, out, tok=tok, model=tiny_model(tok))
    assert t1.state.global_step == 2
    assert isinstance(getattr(t1, "_pals_sampler", None), D.SeededLengthSampler)   # default group_by_length
    assert (out / "latest").read_text().strip() == "ckpt_00002"
    ck = out / "ckpt_00002"
    assert (ck / "adapter_model.safetensors").exists() and (ck / "adapter_config.json").exists()
    assert not (out / "ckpt_00001" / "optimizer.pt").exists() and (ck / "optimizer.pt").exists()
    t2 = D.train(D.merge(cfg, {"max_steps": 3}), out, tok=tok, model=tiny_model(tok))
    assert t2.state.global_step == 3
    assert (out / "latest").read_text().strip() == "ckpt_00003"
    steps = [json.loads(l)["step"] for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3]                                    # resumed at 2, did not redo steps 1-2
    assert (out / "report.md").exists() and (out / "eval_log.jsonl").exists()
    assert "Projected from this run" in (out / "report.md").read_text()
    # rl_eval.merge() convention: <adapter>/latest names a PEFT adapter dir
    from peft import PeftModel
    PeftModel.from_pretrained(tiny_model(tok), str(out / (out / "latest").read_text().strip()))


def test_cli_parsing_smoke_and_set():
    cfg, out, limit = D.parse_cfg(["--config", "configs/info_model/dpo_noq.yaml", "--smoke", "--set", "beta=0.2",
                                   "lora.r=4", "--out", "/tmp/x"])
    assert cfg["model"] == TOK_REPO and limit == 16 and cfg["max_steps"] == 2 and cfg["max_length"] == 512
    assert cfg["beta"] == 0.2 and cfg["lora"]["r"] == 4 and cfg["n_eval"] == 8
    cfg, _, limit = D.parse_cfg(["--config", "configs/info_model/dpo_noq.yaml", "--limit", "64", "--max-steps", "5"])
    assert limit == 64 and cfg["max_steps"] == 5 and cfg["n_eval"] == 8
    assert cfg["sampling"] == "group_by_length" and cfg["logging_steps"] == 1     # preflight logs every step
    assert cfg["model"] == "allenai/Olmo-3-7B-Instruct-SFT" and cfg["data"].endswith("dpo_noq.jsonl")


def test_length_sampler_seeded_and_groups_lengths():
    lengths = [((i * 37) % 101) + 1 for i in range(400)]
    a, b = D.SeededLengthSampler(8, lengths, 0), D.SeededLengthSampler(8, lengths, 0)
    assert list(a) == list(b) and sorted(a) == list(range(400))     # same order across a fresh (resumed) sampler
    b.set_epoch(1)
    assert list(a) != list(b)
    order = list(a)
    batches = [[lengths[i] for i in order[k:k + 8]] for k in range(0, 400, 8)]
    padded = sum(max(x) * 8 for x in batches)
    assert padded < 1.3 * sum(lengths)                                # random batches would pad ~1.7x here


def _lrs(out):
    return {r["step"]: r["lr"] for r in map(json.loads, (out / "train_log.jsonl").read_text().splitlines())}


def test_stop_cap_keeps_the_lr_schedule_on_resume(tmp_path, tok):
    """Colab budget squeeze: ending a resumed DPO run early must not change its LR schedule. --stop-at ends the run on
    the original cosine horizon; lowering max_steps on resume rebuilds the schedule (LR collapse, the bug)."""
    data = write(tmp_path / "d.jsonl", [pair(i, chosen=f"Paris {i}.", rejected=f"Lyon {i}.") for i in range(16)])
    cfg = cfg_for(tmp_path, data, max_steps=6, lr_schedule="cosine")
    full = tmp_path / "full"
    D.train(cfg, full, tok=tok, model=tiny_model(tok))
    ref = _lrs(full)
    assert len(ref) == 6 and ref[5] < ref[2]                       # a decaying schedule
    # interrupted at 3 by the stop cap, then resumed with a stop cap at 5: same LR at every step
    cut = tmp_path / "cut"
    t = D.train(D.merge(cfg, {"stop_at": 3}), cut, tok=tok, model=tiny_model(tok))
    assert t.state.global_step == 3 and (cut / "latest").read_text().strip() == "ckpt_00003"
    t = D.train(D.merge(cfg, {"stop_at": 5}), cut, tok=tok, model=tiny_model(tok))
    assert t.state.global_step == 5 and (cut / "latest").read_text().strip() == "ckpt_00005"
    got = _lrs(cut)
    assert sorted(got) == [1, 2, 3, 4, 5]
    for s in got:
        assert got[s] == pytest.approx(ref[s], rel=1e-9, abs=1e-15)
    # the bug the cap avoids: resuming with a shorter max_steps gives a different LR at the resumed step
    bad = tmp_path / "bad"
    D.train(D.merge(cfg, {"stop_at": 3}), bad, tok=tok, model=tiny_model(tok))
    D.train(D.merge(cfg, {"max_steps": 5}), bad, tok=tok, model=tiny_model(tok))
    assert _lrs(bad)[5] < 0.5 * ref[5]          # the first step on the rebuilt (shorter) schedule: LR collapses


def test_stop_at_cli_and_env(monkeypatch):
    cfg, _, _ = D.parse_cfg(["--config", "configs/info_model/dpo_noq.yaml", "--stop-at", "700"])
    assert cfg["stop_at"] == 700 and cfg["max_steps"] == -1
    monkeypatch.setenv("PALS_DPO_STOP", "900")
    cfg, _, _ = D.parse_cfg(["--config", "configs/info_model/dpo_noq.yaml"])
    assert cfg["stop_at"] == 900


def test_stop_at_equal_to_the_resumed_checkpoint_trains_nothing(tmp_path, tok):
    data = write(tmp_path / "d.jsonl", [pair(i, chosen=f"Paris {i}.", rejected=f"Lyon {i}.") for i in range(16)])
    cfg = cfg_for(tmp_path, data, max_steps=6, stop_at=3)
    out = tmp_path / "run"
    D.train(cfg, out, tok=tok, model=tiny_model(tok))
    before = (out / "train_log.jsonl").read_text()
    t = D.train(cfg, out, tok=tok, model=tiny_model(tok))           # same stop: a no-op resume
    assert t.state.global_step == 3 and (out / "latest").read_text().strip() == "ckpt_00003"
    assert (out / "train_log.jsonl").read_text() == before and not (out / "ckpt_00004").exists()
