"""Interrupted training resumes exactly (Colab sessions can end at any time), and the extra second-turn states can be
backpropagated one at a time with the same gradient. Uses a tiny model built from the cached OLMo-3 config."""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pals import belief_rl as B

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/belief/private/build5/v5_train.jsonl"
SNAP = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/*/")))
pytestmark = pytest.mark.skipif(not (SNAP and DATA.exists()), reason="OLMo config or private data missing")
TRAIN = ROOT / "scripts/prelim/belief_rl_train.py"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    d = tmp_path_factory.mktemp("tiny_olmo"); cfg = AutoConfig.from_pretrained(SNAP[0])
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 64, 128, 4, 4
    cfg.layer_types = ["sliding_attention", "full_attention"]
    torch.manual_seed(0); AutoModelForCausalLM.from_config(cfg).save_pretrained(d); AutoTokenizer.from_pretrained(SNAP[0]).save_pretrained(d)
    return d


def run(args):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    p = subprocess.run([sys.executable, str(TRAIN)] + args, capture_output=True, text=True, env=env, timeout=3000)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def weights(d):
    from safetensors.torch import load_file
    w = load_file(str(d / "lora" / "adapter_model.safetensors")); h = torch.load(d / "heads.pt")
    return w, h


@pytest.mark.parametrize("arm,extra2", [("A", 2), ("B", 0)])
def test_interrupted_run_resumes_exactly(tiny_dir, tmp_path, arm, extra2):
    common = ["--model", str(tiny_dir), "--arm", arm, "--device", "cpu", "--dtype", "fp32", "--smoke", "--tau-ref", "0.5",
              "--max-episodes", "12", "--ckpt-every", "8", "--save-every", "4", "--extra2", str(extra2), "--cand-chunk", "8"]
    run(common + ["--out", str(tmp_path / "straight")])
    out = run(common + ["--out", str(tmp_path / "cut"), "--stop-after", "4"])
    assert "STOPPED after episode 4" in out and not (tmp_path / "cut" / "test_results.json").exists()
    out = run(common + ["--out", str(tmp_path / "cut"), "--resume"])
    assert "RESUMED after episode 4" in out
    (wa, ha), (wb, hb) = weights(tmp_path / "straight" / "last"), weights(tmp_path / "cut" / "last")
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    assert torch.equal(ha["head"]["weight"], hb["head"]["weight"]) and ha["tau_ref"] == hb["tau_ref"]
    ra = json.load(open(tmp_path / "straight" / "test_results.json")); rb = json.load(open(tmp_path / "cut" / "test_results.json"))
    assert ra == rb
    sa = json.load(open(tmp_path / "straight" / "last" / "state.json")); sb = json.load(open(tmp_path / "cut" / "last" / "state.json"))
    assert sa["episode"] == sb["episode"] == 12 and sa["train_done"] and sb["train_done"]
    out = run(common + ["--out", str(tmp_path / "cut"), "--resume"])   # resuming a finished run only re-reads the results
    assert "already scored" in out and json.load(open(tmp_path / "cut" / "test_results.json")) == rb


def test_backward_one_state_at_a_time_gives_the_same_gradient(tiny_dir):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    m = get_peft_model(AutoModelForCausalLM.from_pretrained(tiny_dir), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    pol = B.Policy(m, AutoTokenizer.from_pretrained(tiny_dir), "cpu"); torch.nn.init.normal_(pol.head.weight, std=0.1)
    rec = B.load_records(DATA)[5]; params = [p for p in pol.parameters() if p.requires_grad]
    for method in ("spi", "distill"):
        loss, st = B.episode_loss(pol, rec, method, np.random.default_rng(7), B.RefCache(), adv_scale=50.0, extra2=3)
        g1 = torch.autograd.grad(loss, params, allow_unused=True)
        acc = [torch.zeros_like(p) for p in params]

        def bw(l):
            for a, g in zip(acc, torch.autograd.grad(l, params, allow_unused=True)):
                if g is not None:
                    a += g
        loss2, st2 = B.episode_loss(pol, rec, method, np.random.default_rng(7), B.RefCache(), adv_scale=50.0, extra2=3, backward=bw)
        for a, g in zip(acc, torch.autograd.grad(loss2, params, allow_unused=True)):
            if g is not None:
                a += g
        assert st["n_turn2"] == st2["n_turn2"] == 4 and abs(st["loss"] - st2["loss"]) < 1e-5
        for x, y in zip(g1, acc):
            assert torch.allclose(x if x is not None else torch.zeros_like(y), y, atol=1e-6, rtol=1e-4)
