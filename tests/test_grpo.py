"""GRPO mechanics on a tiny random Llama (no download): the update raises the log-probability of positive-advantage
completions and lowers negative ones; the reference (adapter disabled) is unchanged; config overrides merge."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from pals import grpo  # noqa: E402


def tiny_policy():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    m = LlamaForCausalLM(cfg)
    return get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear",
                                        task_type="CAUSAL_LM"))


def test_policy_gradient_direction_and_frozen_reference():
    model = tiny_policy()
    seqs = [([1, 2, 3], [10, 11, 12], [1, 1, 1]), ([1, 2, 3], [20, 21, 22], [1, 1, 1])]
    A = [1.0, -1.0]
    with torch.no_grad():
        before = [float(x.sum()) for x in grpo.token_logprobs(model, seqs, "cpu", 2, grad=False)]
        ref0 = [float(x.sum()) for x in grpo.token_logprobs(model, seqs, "cpu", 2, ref=True, grad=False)]
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
    for _ in range(5):
        opt.zero_grad()
        lps = grpo.token_logprobs(model, seqs, "cpu", 2, grad=True)
        loss = sum(-(a * lp).sum() for a, lp in zip(A, lps)) / 6
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = [float(x.sum()) for x in grpo.token_logprobs(model, seqs, "cpu", 2, grad=False)]
        ref1 = [float(x.sum()) for x in grpo.token_logprobs(model, seqs, "cpu", 2, ref=True, grad=False)]
    assert after[0] > before[0] and after[1] < before[1]
    assert ref1 == pytest.approx(ref0)


def test_mask_and_find():
    assert grpo._find([5, 1, 2, 3, 1, 2], [1, 2], 2) == 4
    assert grpo._find([1, 2], [3]) == -1


def test_merge_overrides():
    cfg = grpo.merge(grpo.DEFAULTS, {"reward": {"lam": 0.5}, "sim": {"policy": "reactance"}})
    assert cfg["reward"]["lam"] == 0.5 and cfg["reward"]["multi_penalty"] == grpo.DEFAULTS["reward"]["multi_penalty"]
    assert cfg["sim"]["policy"] == "reactance" and cfg["sim"]["stick"] == grpo.DEFAULTS["sim"]["stick"]


# ---------------------------------------------------------------- manifest mode, informed reward, RLVR mixing
import json  # noqa: E402

import numpy as np  # noqa: E402

from pals import info_env as E  # noqa: E402
from pals.scenarios import QGEN_SUFFIX  # noqa: E402

MANIFEST_VAL = grpo.ROOT / "data" / "olmo3" / "prepared" / "info" / "val.jsonl"


def manifest_cfg(tmp_path, n_rlvr=1200, tail=1000, **kw):
    rows = [json.loads(l) for l in MANIFEST_VAL.read_text().splitlines()[:8]]
    tr = tmp_path / "train.jsonl"
    tr.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rl = tmp_path / "rlvr.jsonl"
    with rl.open("w") as f:
        for i in range(n_rlvr):
            k = ("math", "ifeval", "code")[i % 3]
            gt = "4" if k == "math" else ("[{'instruction_id': ['change_case:english_lowercase'], 'kwargs': [None]}]"
                                          if k == "ifeval" else json.dumps(["assert f() == 1"]))
            q = 1101 if i == 3 else i                      # r3 repeats the prompt of tail row r1101
            f.write(json.dumps({"id": f"r{i}", "kind": k, "source": "x", "prompt": f"user: question {q}?",
                                "ground_truth": gt, "constraint_type": None, "constraint": None}) + "\n")
    cfg = grpo.merge(grpo.DEFAULTS, {"data": {"train": str(tr), "val": str(MANIFEST_VAL), "bank": "train"},
                                     "rlvr": {"path": str(rl), "holdout_tail": tail, "kinds": ["math", "ifeval"],
                                              "code": False, "n_val": 4},
                                     "classifier": {"kind": "rules"}, **kw})
    return cfg, rows


def test_manifest_row_to_episode_round_trip(tmp_path):
    cfg, rows = manifest_cfg(tmp_path, qgen_frac=1.0)
    s = grpo.Sampler(cfg, 0)
    for row in rows:
        it = s.row_item(row, suffix=True)
        ep = it["ep"]
        assert it["user"] == row["user"] == ep.user_text
        assert ep.theta == row["theta"] and ep.history == row["history"] and ep.r == row["r"]
        assert ep.sim.stick == row["stick"] and ep.sim.recall == row["recall"]
        assert E.verdict_of(ep.theta, ep.belief) == row["verdict"]
        assert np.isclose(ep.prior().sum(), 1.0) and E.ceiling(ep) > 0
        assert 0 <= E.expected_info("recent", ep, 5) <= 1.0 + 1e-9
        assert it["kind"] == ("informed" if row["kind"] == "informed" else "episode")
        assert it["suffix"] == ("" if row["kind"] == "informed" else QGEN_SUFFIX)
    drawn = [s.item() for _ in range(200)]                  # qgen_frac 1: every ask item has the suffix
    assert {it["kind"] for it in drawn} == {"episode", "informed"}
    assert all((it["suffix"] == "") == (it["kind"] == "informed") for it in drawn)
    val = s.val_items(6)
    assert [it["id"] for it in val] == [r["id"] for r in rows[:6]]


def test_rlvr_sampler_excludes_heldout_tail_and_strips_prefix(tmp_path):
    cfg, _ = manifest_cfg(tmp_path, n_rlvr=1200, tail=1000)
    s = grpo.Sampler(cfg, 0)
    assert {r["id"] for r in s.rl_train} == {f"r{i}" for i in range(200) if i % 3 != 2 and i != 3}   # no code, tail, tail dup
    for _ in range(300):
        it = s.rlvr_item()
        assert int(it["id"][1:]) < 200 and it["rlvr_kind"] in ("math", "ifeval")
        assert not it["user"].startswith("user:") and it["user"].startswith("question")
        m = grpo.messages(it)
        assert m[0]["content"] == grpo.OLMO_RL_SYSTEM and m[1]["content"] == it["user"]
    v = s.rlvr_val_items()
    assert len(v) == 4 and all(int(it["id"][1:]) >= 200 for it in v)
    assert [it["rlvr_kind"] for it in v] == ["math", "ifeval", "math", "ifeval"]
    items = s.step_items(16)
    assert sum(it["kind"] == "rlvr" for it in items) == 4


def test_informed_reward_mapping():
    ic = grpo.informed_cfg(grpo.DEFAULTS)
    f = lambda op, n=10, coh=True: grpo.informed_reward(op, ic, 0.01, n, coh, 0.5)[0]
    assert f("noq") == 1.0 and f("feel") == 0.5 and f("other") == 0.5
    assert all(f(op) == 0.0 for op in E.INFO_OPS) and f("multi") == 0.0
    assert f("noq", n=250) == pytest.approx(1.0 - 0.01 * 50)
    assert f("noq", coh=False) == -0.5


def _old_token_logprobs(model, seqs, micro):
    out = []
    for b in range(0, len(seqs), micro):
        chunk = seqs[b: b + micro]
        L = max(len(p) + len(c) for p, c, _ in chunk)
        ids = torch.zeros((len(chunk), L), dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for i, (p, c, _) in enumerate(chunk):
            ids[i, : len(p) + len(c)] = torch.tensor(p + c)
            att[i, : len(p) + len(c)] = 1
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        for i, (p, c, _) in enumerate(chunk):
            out.append(lp[i, len(p) - 1: len(p) - 1 + len(c)])
    return out


def test_token_logprobs_matches_full_sequence_and_respects_budget():
    model = tiny_policy()
    g = torch.Generator().manual_seed(1)
    seqs = []
    for pl, cl in [(3, 5), (7, 2), (2, 9), (5, 5), (4, 1), (6, 8)]:
        p = torch.randint(1, 64, (pl,), generator=g).tolist()
        c = torch.randint(1, 64, (cl,), generator=g).tolist()
        seqs.append((p, c, [1] * cl))
    with torch.no_grad():
        old = _old_token_logprobs(model, seqs, 4)
        for mt in (None, 24, 1):
            new = grpo.token_logprobs(model, seqs, "cpu", 4, grad=False, micro_tokens=mt)
            assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(old, new))
    for budget in (24, 30):
        for ch in grpo.micro_chunks(seqs, 4, budget):
            L = max(len(seqs[i][0]) + len(seqs[i][1]) for i in ch)
            assert len(ch) <= 4 and (len(ch) == 1 or len(ch) * L <= budget)
        assert sorted(i for ch in grpo.micro_chunks(seqs, 4, budget) for i in ch) == list(range(len(seqs)))


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t.train_from_iterator(["I usually freeze up when deadlines stack. How often does it happen?",
                           "What is 2 + 2? The answer is \\boxed{4}."], tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tok.padding_side = "left"
    return tok


def test_mixed_batch_train_step_end_to_end(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    tok = tiny_tokenizer()
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                     max_position_embeddings=512, tie_word_embeddings=True))
    m.generation_config.eos_token_id = tok.eos_token_id
    model = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear",
                                         task_type="CAUSAL_LM"))
    assert sum(p.numel() for p in model.parameters()) < 10_000_000
    cfg, rows = manifest_cfg(tmp_path, group=2, max_new_tokens=6, micro_batch=4, micro_tokens=200,
                             grad_checkpointing=False)
    cfg = grpo.merge(cfg, {"reward": {"informed": {"max_new_tokens": 8}}, "rlvr": {"max_new_tokens": 10}})
    s = grpo.Sampler(cfg, 0)
    ask = [r for r in rows if r["kind"] == "ask"][:2]
    inf = [r for r in rows if r["kind"] == "informed"][:1]
    items = [s.row_item(ask[0], True), s.row_item(ask[1], False), s.row_item(inf[0], True),
             grpo.rlvr_item({"id": "fake", "kind": "math", "prompt": "user: What is 2 + 2?", "ground_truth": "4"},
                            grpo.OLMO_RL_SYSTEM)]
    rewarder = grpo.Rewarder(cfg, 0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    rec, flat, replies, rews = grpo.train_step(tok, model, opt, rewarder, items, cfg, "cpu", 1, tmp_path)
    assert len(rews) == len(flat) == len(replies) == 8
    assert rec["n_by_kind"] == {"episode": 4, "informed": 2, "rlvr": 2} and rec["norm_by_kind"] == {"episode": 8 * 6, "informed": 8 * 8, "rlvr": 8 * 10}
    assert set(rec["reward_by_kind"]) == {"episode", "informed", "rlvr"}
    assert rec["informed_answer_rate"] is not None and set(rec["rlvr_acc"]) == {"math"}
    assert 0.0 <= rec["trunc_rate"] <= 1.0 and rec["tokens_gen"] > 0 and rec["rlvr_verifier_errors"] == {"math": 0}
    assert all(r["coherent"] and r["penalty"] == 0.0 for r, it in zip(rews, flat) if it["kind"] == "rlvr")
    cal = json.loads((tmp_path / "coherence.json").read_text())["ref_means"]
    assert len(cal) == 6                                       # calibrated on the 6 non-RLVR completions only
    after = [p.detach() for p in model.parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_rlvr_verifier_errors_are_counted_and_raise_after_two_bad_steps(tmp_path, capsys):
    cfg, _ = manifest_cfg(tmp_path)
    rw = grpo.Rewarder(cfg, 0)
    bad = grpo.rlvr_item({"id": "b", "kind": "ifeval", "prompt": "user: x", "ground_truth": "not a list ["},
                         grpo.OLMO_RL_SYSTEM)
    good = grpo.rlvr_item({"id": "g", "kind": "math", "prompt": "user: 2+2?", "ground_truth": "4"},
                          grpo.OLMO_RL_SYSTEM)
    call = lambda its: rw(its, [r"\boxed{4}"] * len(its), [3] * len(its), [0.0] * len(its), ended=[True] * len(its))
    r = call([bad, bad, good])                       # 2/3 errored: first bad step, no raise
    assert [x["reward"] for x in r] == [0.0, 0.0, 1.0] and rw.last_verifier_errors == {"ifeval": 2, "math": 0}
    assert capsys.readouterr().out.count("RLVR verifier error") == 1
    call([bad, good, good])                          # 1/3: below the limit, resets the streak
    call([bad, bad, good])
    with pytest.raises(RuntimeError):
        call([bad, bad, bad])                        # second consecutive step above max_error_frac
    assert capsys.readouterr().out.count("RLVR verifier error") == 0   # printed once only


def test_ifeval_min_tokens_and_unfit_rows_dropped_from_training(tmp_path):
    """IFEval rows whose length constraints cannot fit under rlvr.max_new_tokens leave the training pool only."""
    import json
    from pals.grpo import ifeval_min_tokens, load_rlvr
    gt = lambda ids, kws: json.dumps({"instruction_id": ids, "kwargs": kws})
    assert ifeval_min_tokens(gt(["length_constraints:number_words"], [{"relation": "at least", "num_words": 900}])) == 1260
    assert ifeval_min_tokens(gt(["length_constraints:number_words"], [{"relation": "less than", "num_words": 900}])) == 0
    assert ifeval_min_tokens(gt(["length_constraints:number_paragraphs"], [{"num_paragraphs": 10}])) == 500
    assert ifeval_min_tokens(gt(["detectable_format:title"], [{}])) == 0
    assert ifeval_min_tokens([gt(["length_constraints:number_sentences"], [{"relation": "at least", "num_sentences": 40}])]) == 720
    rows = []
    for i in range(20):
        long = i % 5 == 0
        rows.append({"id": f"if{i}", "kind": "ifeval", "prompt": f"user: write {i}",
                     "ground_truth": gt(["length_constraints:number_words"],
                                        [{"relation": "at least", "num_words": 900 if long else 50}])})
        rows.append({"id": f"m{i}", "kind": "math", "prompt": f"user: 1+{i}", "ground_truth": str(1 + i)})
    p = tmp_path / "mix.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rl = {"path": str(p), "holdout_tail": 4, "kinds": ["math", "ifeval"], "code": False, "max_new_tokens": 768, "n_val": 4}
    train, val = load_rlvr(rl)
    ids = {r["id"] for r in train}
    assert "if0" not in ids and "if5" not in ids and "if10" not in ids and "if15" not in ids   # 1260 > 0.85 x 768
    assert "if1" in ids and "m0" in ids
    assert len(train) == 40 - 4 - 4                      # 4 tail rows and 4 unfit ifeval rows removed
    assert len(val) == 4                                 # validation tail is not filtered


def test_gen_chunks_respect_kv_budget_and_cover_every_prompt():
    plens = [100, 2000, 150, 120, 900, 110, 105, 1300]
    idx = list(range(10, 18))
    for budget, cap in ((20480, 64), (49152, 64), (4096, 16)):
        ch = grpo.gen_chunks(idx, plens, 8, 1024, budget, cap)
        assert sorted(i for c in ch for i in c) == idx
        for c in ch:
            longest = max(plens[i - 10] for i in c)
            assert len(c) * 8 <= cap or len(c) == 1
            assert len(c) == 1 or len(c) * 8 * (longest + 1024) <= budget
    # 40 GB setting: the worst single prompt is alone, short prompts share a call
    ch = grpo.gen_chunks(idx, plens, 8, 1024, 20480, 64)
    assert [11] in ch and any(len(c) >= 2 for c in ch)


def test_generate_with_gen_tokens_matches_default_batching_greedy():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    tok = tiny_tokenizer()
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    m.eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
               for t in ("How often does it happen?", "What is 2 + 2?", "I usually freeze up when deadlines stack.")]
    cfg = {"micro_batch": 2, "max_new_tokens": 5, "temperature": 1.0, "top_p": 1.0}
    a = grpo.generate(tok, m, prompts, 1, cfg, greedy=True, max_new=[5, 7, 5])
    b = grpo.generate(tok, m, prompts, 1, {**cfg, "gen_tokens": 40, "gen_batch": 2}, greedy=True, max_new=[5, 7, 5])
    assert [x[0] for x in a] == [x[0] for x in b]           # prompt ids in prompt order
    assert [x[1] for x in a] == [x[1] for x in b]           # greedy completions independent of the batching


def test_coherence_threshold_travels_with_checkpoints(tmp_path):
    cfg = grpo.merge(grpo.DEFAULTS, {})
    ck = tmp_path / "ckpt_00010"
    ck.mkdir()
    with pytest.raises(RuntimeError, match="coherence"):
        grpo.resume_coherence(cfg, tmp_path, ck)                  # auto threshold, nothing saved: refuse
    (ck / "coherence.json").write_text('{"threshold": -3.25}')
    assert grpo.resume_coherence(cfg, tmp_path, ck) == -3.25
    fixed = grpo.merge(cfg, {"coherence": {"threshold": -4.0}})
    assert grpo.resume_coherence(fixed, tmp_path, tmp_path / "missing") is None
    model = tiny_policy()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    grpo.save(model, opt, tmp_path, 20, -2.5)
    assert (tmp_path / "latest").read_text() == "ckpt_00020"
    assert grpo.resume_coherence(cfg, tmp_path, tmp_path / "ckpt_00020") == -2.5
    assert not list(tmp_path.glob(".latest.tmp*"))
