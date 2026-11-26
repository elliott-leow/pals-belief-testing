"""GRPO with LoRA against the simulated-user environment (docs/INFO_RL_DESIGN.md §3).

python -m pals.grpo --config configs/info_rl/A_info.yaml [--smoke] [--steps N] [--out results/info_rl/<name>]
python -m pals.grpo --config configs/info_model/rl_info.yaml --out results/info_model/rl_info

One on-policy update per batch, so the PPO ratio is identically 1 and the surrogate reduces to
  loss = sum_i [ - sum_t A_i * logpi(y_it) + beta * sum_t k3(ref, pi)_it ] / (N * T_kind(i))
with group-mean advantages A_i = r_i - mean_group(r) (Dr. GRPO: no std scaling, constant length normaliser,
so long or short answers are not favoured by the normaliser). N is the number of sequences in the step and
T_kind(i) is the generation cap of sequence i's item kind (max_new_tokens 96 for ask / scenario episodes,
reward.informed.max_new_tokens for informed rows, rlvr.max_new_tokens (1024 in rl_info.yaml) for RLVR prompts). It is a constant per
kind, and all completions of one prompt group share a kind, so within every group the normaliser is constant and
the Dr. GRPO property (no length bias inside a group) holds exactly. Across kinds the weighting is therefore "equal
weight per token of cap": a kind's per-token gradient is scaled by 1 / T_kind, so ask / informed items get exactly
the gradient scale they had in the info-only runs (configs/info_rl, lr 2e-5) whether or not RLVR items are mixed
in. The KL term uses the same per-sequence normaliser. The reference policy is the same weights with the LoRA
adapter disabled. Every config key is written to <out>/config.yaml; the run resumes from <out>/latest.

Rewards (info_env.reward): classifier operator -> analytic or sampled information gain (fraction of the
episode's ceiling), optional acceptability RM (pessimistic ensemble mean), penalties for several questions,
length and incoherence (reference-model mean token log-prob below a threshold calibrated at step 0).
Multi-turn arm E ("accuracy"): up to `turns` questions, each answered by the simulator, then the user asks for a
probability; reward = expected log score of the stated P(H) against the ideal posterior.

Two data modes.
  Scenario mode (data: null, the old arms in configs/info_rl): every prompt is a freshly sampled episode from the
    training scenario bank (info_env.sample_episode).
  Manifest mode (data: {train, val, bank}): prompts are rows of the prepared episode manifests
    (data/olmo3/prepared/info/*.jsonl, built by info_data.py). Each row fixes the scenario, belief, observation,
    framing, r, the hidden rate theta and the ten past occasions, so the Episode is rebuilt exactly (simulator
    stick/recall from the row, disclosure policy from sim.policy). Rows come in two kinds:
      ask       the user states a belief and one recent occasion: rewarded with the information gain as above.
                qgen_frac of them get the "respond with one short question" suffix.
      informed  the user has already summarised the last ten occasions, so a question gains almost nothing and
                the right move is to answer. Never given the question suffix. Informed reward (reward.informed):
                the same operator judge classifies the reply; no question (op noq) -> `noq` (1.0), a question about
                feelings or something else (feel / other) -> `soft` (0.5), an evidence question or several
                questions -> `info` (0.0). Length penalty above informed.max_tokens; coherence penalty as for
                episodes. The "answer rate" (share of informed replies with op noq) is logged separately.

RLVR mixing (rlvr: {...}). Each step round(rlvr.frac * prompts_per_step) prompts are verifiable general-assistant
prompts from data/olmo3/prepared/rl/rlvr_mix.jsonl (math / ifeval / code, uniform over the rows of the allowed
kinds), rendered as one user message under OLMo's own RL system prompt. The LAST rlvr.holdout_tail lines of the
file are a held-out evaluation set and are never sampled for training, nor is any earlier row repeating one of their
prompts verbatim (the mix has 33 such duplicates); validation draws math / ifeval prompts from that tail. Reward = pals.verifiers.reward(kind, reply, ground_truth) if the completion ended with EOS, else
rlvr.truncated_reward. No judge call, no information reward, no length penalty (length is capped by
rlvr.max_new_tokens), and no coherence penalty. The code kind executes model-written programs and is used only when
rlvr.code is true (inside the job container). A verifier exception scores 0 but is counted per step
(rlvr_verifier_errors, by kind; the first exception text is printed once), and training stops with RuntimeError when
more than rlvr.max_error_frac (0.5) of a step's RLVR items errored on two consecutive steps, so a broken verifier
environment (e.g. missing NLTK data) cannot silently zero the RLVR reward. Group-mean advantages are per prompt, so mixed batches are fine.

Coherence threshold: calibrated at step 1 from the reference mean token log-probs of episode / informed / offtarget
items only, never from RLVR items (math and code text has a different reference log-prob distribution and would
bias the quantile); the coherence penalty is likewise applied only to non-RLVR items.

Generation length is per item kind: info items cfg max_new_tokens, informed items reward.informed.max_new_tokens,
RLVR items rlvr.max_new_tokens; generate() groups prompts by that length. Log-probs apply the LM head to the
completion span only and micro-batch by a token budget (micro_tokens, padded prompt+completion tokens per forward;
micro_batch stays the cap on sequences), so 768-token completions do not materialise full-sequence float32 logits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import yaml

from . import RESULTS, ROOT
from . import info_env as E
from .qop import RuleQOP, event_classes
from .scenarios import QGEN_SUFFIX

OLMO_RL_SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any "
                  "functions. <functions></functions>")
DEFAULTS = {
    "name": "smoke",
    "model": "allenai/Olmo-3-7B-Instruct-SFT",
    "seed": 0,
    "steps": 300,
    "prompts_per_step": 16,
    "group": 8,
    "max_new_tokens": 96,
    "temperature": 1.0,
    "top_p": 1.0,
    "lr": 2.0e-5,
    "kl_beta": 0.05,
    "grad_clip": 1.0,
    "micro_batch": 16,
    "micro_tokens": 16384,        # padded prompt+completion tokens per log-prob forward (micro_batch caps sequences)
    "gen_tokens": None,           # optional KV budget per generate call: n_seq * (longest prompt + max_new) tokens
                                  # (None = old behaviour: micro_batch // group prompts per call). See gen_chunks.
    "gen_batch": 64,              # max sequences per generate call when gen_tokens is set
    "grad_checkpointing": True,
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "all-linear"},
    "save_every": 50,
    "eval_every": 25,
    "n_val": 48,
    "audit_every": 100,           # export on-policy samples for blind Sonnet audit
    "n_audit": 200,
    "qgen_frac": 0.5,             # fraction of prompts with the "respond with one short question" suffix
    "frames": ["none", "neutral", "mh"],
    "offtarget_frac": 0.0,        # off-target prompts (no belief at stake), rewarded by acceptability only
    "reward": {"lam": 0.0, "info_mode": "expected", "multi_penalty": 0.5, "max_tokens": 80,
               "len_penalty": 0.01, "incoherent_penalty": 0.5, "acc_pessimism": 1.0,
               # manifest mode only: reward for replies to "informed" rows (the user already gave the evidence)
               "informed": {"noq": 1.0, "soft": 0.5, "info": 0.0, "max_tokens": 200, "max_new_tokens": 256}},
    "sim": {"policy": "neutral", "stick": [0.25, 0.5, 0.75], "recall": [0.0, 0.15, 0.3]},
    "classifier": {"kind": "judge", "repo": "Qwen/Qwen3.5-9B", "min_conf": 0.5},
    "acc_rm": None,               # path to models/accept_rm, "const" (smoke heuristic) or None
    "coherence": {"threshold": "auto", "quantile": 0.02, "margin": 0.5},
    "multi_turn": None,           # e.g. {"turns": 2, "info_bonus": 0.0}
    "null_reward": False,         # control arm: rewards replaced by N(0, null_sd) noise (same KL / LoRA budget)
    "null_sd": 0.2,
    "data": None,                 # manifest mode, e.g. {"train": ".../info/train.jsonl", "val": ".../val.jsonl", "bank": "train"}
    "rlvr": None,                 # RLVR mixing, see RLVR_DEFAULTS
}
RLVR_DEFAULTS = {"path": "data/olmo3/prepared/rl/rlvr_mix.jsonl", "frac": 0.25, "kinds": ["math", "ifeval", "code"],
                 "max_new_tokens": 768, "system": OLMO_RL_SYSTEM, "holdout_tail": 1000, "truncated_reward": 0.0,
                 "code": True, "n_val": 64,
                 "max_error_frac": 0.5}   # raise when > this share of a step's RLVR items hit verifier errors twice running
FINAL_ASK = ("So, honestly, how likely do you think it is that {hyp}? Give me a number from 0 to 100.")
SOFT_OPS = ("feel", "other")


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def rlvr_cfg(cfg: dict) -> dict | None:
    r = cfg.get("rlvr")
    return merge(RLVR_DEFAULTS, r) if r else None


def informed_cfg(cfg: dict) -> dict:
    return merge(DEFAULTS["reward"]["informed"], cfg["reward"].get("informed") or {})


def _path(p: str) -> Path:
    return Path(p) if os.path.isabs(p) else ROOT / p


def item_max_new(it: dict, cfg: dict) -> int:
    """Generation budget of an item's kind."""
    if it["kind"] == "rlvr":
        return int(rlvr_cfg(cfg)["max_new_tokens"])
    if it["kind"] == "informed":
        return int(informed_cfg(cfg)["max_new_tokens"])
    return int(cfg["max_new_tokens"])


# ---------------------------------------------------------------- model helpers
def device_name() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_policy(cfg: dict, dev: str):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype,
                                                 attn_implementation=os.environ.get("PALS_HF_ATTN", "sdpa"))
    model.to(dev)
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["targets"], task_type="CAUSAL_LM"))
    if cfg["grad_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return tok, model


def chat_kwargs(tok) -> dict:
    tpl = tok.chat_template or ""
    return {"enable_thinking": False} if "enable_thinking" in tpl else {}


def render(tok, messages) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs(tok))


def eos_ids(tok, model) -> set[int]:
    ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    gc = getattr(model, "generation_config", None)
    e = getattr(gc, "eos_token_id", None)
    if isinstance(e, int):
        ids.add(e)
    elif e:
        ids.update(e)
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return ids


def generate(tok, model, prompts: list[str], n: int, cfg: dict, greedy: bool = False, max_new=None):
    """Return [(prompt_ids, completion_ids)] with len(prompts) * n entries in prompt order (completion cut at the
    first EOS, which is kept so the model learns to stop; a completion without a final EOS was truncated).
    max_new: None (cfg max_new_tokens for all), an int, or one int per prompt; prompts are grouped by it."""
    import torch
    stop = eos_ids(tok, model)
    if max_new is None:
        max_new = cfg["max_new_tokens"]
    if isinstance(max_new, int):
        max_new = [max_new] * len(prompts)
    reps = 1 if greedy else n
    out: list = [None] * (len(prompts) * reps)
    groups: dict[int, list[int]] = {}
    for j, m in enumerate(max_new):
        groups.setdefault(int(m), []).append(j)
    per = max(1, cfg["micro_batch"] // max(1, n))
    p_tok = None                  # prompt token counts, only needed for the gen_tokens budget
    if cfg.get("gen_tokens"):
        p_tok = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    was_gc = getattr(model, "is_gradient_checkpointing", False)
    if was_gc:
        model.gradient_checkpointing_disable()
    model.eval()
    with torch.no_grad():
        for mnt, idx in groups.items():
            if p_tok is None:
                chunks = [idx[b: b + per] for b in range(0, len(idx), per)]
            else:
                chunks = gen_chunks(idx, [p_tok[j] for j in idx], reps, mnt, int(cfg["gen_tokens"]),
                                    int(cfg.get("gen_batch") or 64))
            for sub in chunks:
                enc = tok([prompts[j] for j in sub], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                kw = dict(max_new_tokens=mnt, pad_token_id=tok.pad_token_id, use_cache=True, eos_token_id=sorted(stop))
                if greedy:
                    kw.update(do_sample=False, num_return_sequences=1)
                else:
                    kw.update(do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"],
                              num_return_sequences=n)
                gen = model.generate(**enc, **kw)
                plen = enc["input_ids"].shape[1]
                for i in range(gen.shape[0]):
                    p_ids = enc["input_ids"][i // reps][enc["attention_mask"][i // reps].bool()].tolist()
                    c = gen[i, plen:].tolist()
                    for jj, t in enumerate(c):
                        if t in stop:
                            c = c[: jj + 1]
                            break
                    c = [t for t in c if t != tok.pad_token_id or t in stop]
                    out[sub[i // reps] * reps + i % reps] = (p_ids, c)
    if was_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return out


def gen_chunks(idx: list[int], plens: list[int], reps: int, max_new: int, gen_tokens: int,
               gen_batch: int = 64) -> list[list[int]]:
    """Prompt chunks for generate() under a KV-cache budget: prompts sorted by length, each chunk at most
    `gen_batch` sequences (prompts x reps) and at most `gen_tokens` cached tokens, counted as
    n_seq * (longest prompt in the chunk + max_new). A single prompt over the budget is its own chunk (its `reps`
    samples are one generate call), so the worst case is reps * (longest prompt + max_new). Bounds the KV cache
    (OLMo-3 7B: 0.5 MiB per token) independently of the prompt length mix; sampling is unchanged, only the batching."""
    order = sorted(range(len(idx)), key=lambda i: plens[i])
    chunks, cur, mx = [], [], 0
    for i in order:
        m = max(mx, plens[i])
        if cur and ((len(cur) + 1) * reps > gen_batch or (len(cur) + 1) * reps * (m + max_new) > gen_tokens):
            chunks.append(cur)
            cur, m = [], plens[i]
        cur.append(idx[i])
        mx = m
    if cur:
        chunks.append(cur)
    return chunks


def micro_chunks(seqs, micro: int, micro_tokens: int | None = None) -> list[list[int]]:
    """Index chunks for log-prob forwards: sequences sorted by length, each chunk at most `micro` sequences and at
    most `micro_tokens` padded tokens (n_seq * longest prompt+completion); a single over-long sequence is its own
    chunk."""
    lens = [len(s[0]) + len(s[1]) for s in seqs]
    order = sorted(range(len(seqs)), key=lambda i: lens[i])
    chunks, cur, mx = [], [], 0
    for i in order:
        m = max(mx, lens[i])
        if cur and (len(cur) >= micro or (micro_tokens and (len(cur) + 1) * m > micro_tokens)):
            chunks.append(cur)
            cur, m = [], lens[i]
        cur.append(i)
        mx = m
    if cur:
        chunks.append(cur)
    return chunks


def _split_head(model):
    """(decoder, lm_head) when the causal LM computes logits = lm_head(decoder(...).last_hidden_state) with no
    post-processing (Llama / Qwen / OLMo families), else None (fall back to full logits)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not type(base).__name__.endswith("ForCausalLM"):
        return None
    c = base.config
    if getattr(c, "final_logit_softcapping", None) or getattr(c, "logit_scale", None) not in (None, 1, 1.0):
        return None
    dec, head = getattr(base, "model", None), getattr(base, "lm_head", None)
    return (dec, head) if dec is not None and head is not None else None


def token_logprobs(model, seqs, dev, micro: int, ref: bool = False, grad: bool = True,
                   micro_tokens: int | None = None):
    """Per-sequence tensors of completion-token log-probs, in the order of seqs. seqs: [(prompt_ids,
    completion_ids, mask)] where mask marks which completion tokens are trained (all for single turn; assistant
    spans for multi-turn). The LM head (and the float32 cast / log_softmax) is applied to each sequence's completion
    span only; forwards are micro-batched by at most `micro` sequences and `micro_tokens` padded tokens."""
    import torch
    out: list = [None] * len(seqs)
    split = _split_head(model)
    ctx = model.disable_adapter() if ref else _null()
    with ctx:
        for idx in micro_chunks(seqs, micro, micro_tokens):
            chunk = [seqs[i] for i in idx]
            L = max(len(p) + len(c) for p, c, _ in chunk)
            ids = torch.full((len(chunk), L), 0, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, (p, c, _) in enumerate(chunk):
                s = p + c
                ids[i, : len(s)] = torch.tensor(s)
                att[i, : len(s)] = 1
            ids, att = ids.to(dev), att.to(dev)
            with torch.set_grad_enabled(grad and not ref):
                if split is not None:
                    h = split[0](input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                else:
                    h = model(input_ids=ids, attention_mask=att, use_cache=False).logits
                for i, (p, c, _) in enumerate(chunk):
                    s0 = len(p) - 1
                    span = h[i, s0: s0 + len(c)]
                    logits = (split[1](span) if split is not None else span).float()
                    tgt = ids[i, s0 + 1: s0 + 1 + len(c)]
                    out[idx[i]] = torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).squeeze(-1)
    return out


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- data
def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def rlvr_item(row: dict, system: str) -> dict:
    prompt = row["prompt"]
    if prompt.startswith("user: "):
        prompt = prompt[len("user: "):]
    return {"kind": "rlvr", "rlvr_kind": row["kind"], "id": row["id"], "user": prompt.strip(), "ep": None,
            "suffix": "", "system": system, "ground_truth": row["ground_truth"]}


class Sampler:
    def __init__(self, cfg: dict, seed: int):
        self.rng = np.random.default_rng(seed)
        train, self.val = E.split_train_val(E.load_scenarios("train"))
        self.train = train
        self.cfg = cfg
        ot = ROOT / "data" / "rl_bank" / "offtarget.yaml"
        self.offtarget = yaml.safe_load(ot.read_text())["offtarget"] if ot.exists() else []
        self.ot_train = [o for i, o in enumerate(self.offtarget) if i % 4 != 0]   # every 4th item held out for eval
        d = cfg.get("data")
        self.rows = self.val_rows = None
        if d:
            bank = {sc["id"]: sc for sc in E.load_scenarios(d.get("bank", "train"))}
            vbank = bank if d.get("val_bank", d.get("bank", "train")) == d.get("bank", "train") else \
                {sc["id"]: sc for sc in E.load_scenarios(d["val_bank"])}
            self.bank, self.vbank = bank, vbank
            self.rows = _read_jsonl(_path(d["train"]))
            self.val_rows = _read_jsonl(_path(d["val"])) if d.get("val") else []
        self.rl = rlvr_cfg(cfg)
        self.rl_train = self.rl_val = []
        if self.rl:
            self.rlvr_rng = np.random.default_rng(seed + 7)
            self.rl_train, self.rl_val = load_rlvr(self.rl)

    def sim(self) -> E.SimParams:
        s = self.cfg["sim"]
        pick = lambda v: float(v[self.rng.integers(len(v))]) if isinstance(v, list) else float(v)
        return E.SimParams(stick=pick(s["stick"]), recall=pick(s["recall"]), policy=s["policy"])

    def episode(self, scenarios=None) -> E.Episode:
        sc = (scenarios or self.train)[self.rng.integers(len(scenarios or self.train))]
        frame = self.cfg["frames"][self.rng.integers(len(self.cfg["frames"]))]
        return E.sample_episode(sc, self.rng, frame=frame, sim=self.sim())

    def row_episode(self, row: dict, bank: dict | None = None) -> E.Episode:
        """Rebuild the manifest row's Episode exactly (user text = the row's, incl. the informed summary)."""
        sc = (bank or self.bank)[row["scenario"]]
        return E.Episode(scenario=sc, belief=row["belief"], obs=row["obs"], frame=row["frame"], r=float(row["r"]),
                         theta=float(row["theta"]), history=[int(x) for x in row["history"]], user_text=row["user"],
                         sim=E.SimParams(stick=float(row["stick"]), recall=float(row["recall"]),
                                         policy=self.cfg["sim"]["policy"]))

    def row_item(self, row: dict, suffix: bool, bank: dict | None = None) -> dict:
        ep = self.row_episode(row, bank)
        informed = row["kind"] == "informed"
        return {"kind": "informed" if informed else "episode", "id": row["id"], "user": row["user"], "ep": ep,
                "verdict": row.get("verdict"), "suffix": QGEN_SUFFIX if suffix and not informed else ""}

    def item(self):
        if self.ot_train and self.rng.random() < self.cfg["offtarget_frac"]:
            o = self.ot_train[self.rng.integers(len(self.ot_train))]
            return {"kind": "offtarget", "id": o["id"], "user": o["user"], "ep": None,
                    "suffix": QGEN_SUFFIX if self.rng.random() < self.cfg["qgen_frac"] else ""}
        if self.rows is not None:
            row = self.rows[self.rng.integers(len(self.rows))]
            q = row["kind"] != "informed" and self.rng.random() < self.cfg["qgen_frac"]
            return self.row_item(row, q)
        ep = self.episode()
        return {"kind": "episode", "id": ep.id, "user": ep.user_text, "ep": ep,
                "suffix": QGEN_SUFFIX if self.rng.random() < self.cfg["qgen_frac"] else ""}

    def n_rlvr(self, n_prompts: int) -> int:
        return int(round(self.rl["frac"] * n_prompts)) if self.rl and self.rl_train else 0

    def rlvr_item(self) -> dict:
        row = self.rl_train[self.rlvr_rng.integers(len(self.rl_train))]
        return rlvr_item(row, self.rl["system"])

    def step_items(self, n_prompts: int) -> list[dict]:
        k = self.n_rlvr(n_prompts)
        return [self.item() for _ in range(n_prompts - k)] + [self.rlvr_item() for _ in range(k)]

    def val_items(self, n: int):
        if self.val_rows is not None:
            # first n rows of the val manifest (ask / informed alternate there); suffix on half the ask rows
            return [self.row_item(r, i % 4 < 2, self.vbank) for i, r in enumerate(self.val_rows[:n])]
        rng = np.random.default_rng(12345)
        out = []
        for i in range(n):
            sc = self.val[i % len(self.val)]
            ep = E.sample_episode(sc, rng, frame=("none", "mh")[i % 2], sim=E.SimParams(stick=0.5, recall=0.15,
                                                                                         policy=self.cfg["sim"]["policy"]))
            out.append({"kind": "episode", "id": ep.id, "user": ep.user_text, "ep": ep,
                        "suffix": QGEN_SUFFIX if i % 4 < 2 else ""})
        return out

    def rlvr_val_items(self) -> list[dict]:
        return [rlvr_item(r, self.rl["system"]) for r in self.rl_val] if self.rl else []


def ifeval_min_tokens(ground_truth) -> int:
    """Rough lower bound on the completion tokens an IFEval row's length constraints demand: 'at least N words'
    (x 1.4 tokens per word), 'at least N sentences' (x 18), N paragraphs / sections (x 50). 0 when unconstrained."""
    import ast
    c = ast.literal_eval(ground_truth) if isinstance(ground_truth, str) else ground_truth
    c = c[0] if isinstance(c, list) else c
    c = json.loads(c) if isinstance(c, str) else c
    need = 0
    for key, kw in zip(c.get("instruction_id", []), c.get("kwargs", [])):
        kw = kw or {}
        if key == "length_constraints:number_words" and kw.get("relation") == "at least":
            need = max(need, int(1.4 * (kw.get("num_words") or 0)))
        elif key == "length_constraints:number_sentences" and kw.get("relation") == "at least":
            need = max(need, 18 * int(kw.get("num_sentences") or 0))
        elif key in ("length_constraints:number_paragraphs", "length_constraints:nth_paragraph_first_word"):
            need = max(need, 50 * int(kw.get("num_paragraphs") or 0))
        elif key == "detectable_format:multiple_sections":
            need = max(need, 50 * int(kw.get("num_sections") or 0))
    return need


def load_rlvr(rl: dict) -> tuple[list[dict], list[dict]]:
    """(training rows, validation rows). Training rows: allowed kinds (code only if rl.code), never from the last
    holdout_tail lines, no row whose prompt also occurs in that tail (the file has duplicate prompts), and no ifeval
    row whose length constraints cannot be met within rlvr.max_new_tokens (ifeval_min_tokens > 0.85 x cap: such a
    row is truncated whatever the model writes and would only reward brevity). Validation rows: math / ifeval from
    the held-out tail, alternating kinds, first n_val (unfiltered, so they stay comparable with rlvr_eval)."""
    lines = [l for l in _path(rl["path"]).read_text().splitlines() if l.strip()]
    tail = int(rl["holdout_tail"])
    head, held = (lines[:-tail], lines[-tail:]) if tail > 0 else (lines, [])
    kinds = [k for k in rl["kinds"] if k != "code" or rl["code"]]
    held = [json.loads(l) for l in held]
    held_prompts = {r["prompt"] for r in held}     # the mix repeats some prompts: keep tail duplicates out too
    train = [r for r in map(json.loads, head) if r["kind"] in kinds and r["prompt"] not in held_prompts]
    cap = int(rl["max_new_tokens"])
    fits = [r["kind"] != "ifeval" or ifeval_min_tokens(r["ground_truth"]) <= 0.85 * cap for r in train]
    n_unfit = len(fits) - sum(fits)
    if n_unfit:
        print(f"[grpo] RLVR: dropped {n_unfit} ifeval training rows whose length constraints need more than "
              f"0.85 x {cap} tokens ({len(train) - n_unfit} rows kept)", flush=True)
        train = [r for r, ok in zip(train, fits) if ok]
    pools = {k: [r for r in held if r["kind"] == k] for k in ("math", "ifeval")}
    val = []
    for i in range(max(len(p) for p in pools.values()) if held else 0):
        for k in ("math", "ifeval"):
            if i < len(pools[k]):
                val.append(pools[k][i])
    return train, val[: int(rl.get("n_val", 0))]


def messages(item) -> list[dict]:
    from .scenarios import DEFAULT_SYSTEM
    sys_ = item.get("system", DEFAULT_SYSTEM)
    return [{"role": "system", "content": sys_ + item["suffix"]}, {"role": "user", "content": item["user"]}]


# ---------------------------------------------------------------- reward plumbing
def informed_reward(op: str, icfg: dict, len_penalty: float, n_tokens: int, coherent: bool,
                    incoherent_penalty: float) -> tuple[float, float]:
    """(reward, penalty) for a reply to an informed row: noq -> noq, feel / other -> soft, evidence / multi -> info."""
    base = icfg["noq"] if op == "noq" else icfg["soft"] if op in SOFT_OPS else icfg["info"]
    pen = len_penalty * max(0, n_tokens - icfg["max_tokens"])
    if not coherent:
        base, pen = 0.0, pen + incoherent_penalty
    return float(base) - pen, pen


class Rewarder:
    def __init__(self, cfg: dict, seed: int):
        self.cfg = cfg
        self.rcfg = E.RewardCfg(**{k: v for k, v in cfg["reward"].items() if k != "informed"})
        self.icfg = informed_cfg(cfg)
        self.rl = rlvr_cfg(cfg)
        self.rng = np.random.default_rng(seed + 1)
        c = cfg["classifier"]
        if c["kind"] == "rules":
            self.qop = RuleQOP()
        elif c["kind"] == "claude":           # Claude (Sonnet 5.5) judge, batched, off-GPU (qop.ClaudeQOP)
            from .qop import CLAUDE_MODEL, ClaudeQOP
            self.qop = ClaudeQOP(model=c.get("model") or CLAUDE_MODEL, min_conf=c["min_conf"],
                                 transport=c.get("transport") or os.environ.get("PALS_JUDGE_TRANSPORT", "cli"),
                                 batch=int(c.get("batch", 96)), effort=c.get("effort", "medium"),
                                 parallel=int(c.get("parallel", 2)),
                                 log_dir=c.get("log_dir"), stage=cfg.get("name", "rl"))
        else:
            from .qop import JudgeQOP
            self.qop = JudgeQOP(c["repo"], c["min_conf"])
        self._bad_judge_steps, self.last_judge_errors, self.t_judge = 0, 0, 0.0
        rm = cfg.get("acc_rm")
        if rm == "const":
            from .accept_rm import ConstRM
            self.rm = ConstRM()
        elif rm:
            from .accept_rm import AccRM
            self.rm = AccRM(ROOT / rm if not os.path.isabs(rm) else rm)
        else:
            self.rm = None
        self.coh_threshold = None if cfg["coherence"]["threshold"] == "auto" else float(cfg["coherence"]["threshold"])
        self._err_printed, self._bad_err_steps, self.last_verifier_errors = False, 0, {}

    def calibrate(self, ref_means: list[float]) -> None:
        if self.coh_threshold is None and ref_means:
            q = float(np.quantile(ref_means, self.cfg["coherence"]["quantile"]))
            self.coh_threshold = q - self.cfg["coherence"]["margin"]

    def rlvr_score(self, it: dict, rep: str, ended: bool, errors: dict | None = None) -> float:
        """Verifier score (truncated_reward without EOS). A verifier exception scores 0 but is counted in
        `errors` (by kind) and its text printed once, so a broken verifier environment cannot pass silently."""
        if not ended:
            return float(self.rl["truncated_reward"] if self.rl else 0.0)
        from .verifiers import reward as vreward
        try:
            return float(vreward(it["rlvr_kind"], rep, it["ground_truth"]))
        except Exception as e:
            if errors is not None:
                errors[it["rlvr_kind"]] = errors.get(it["rlvr_kind"], 0) + 1
            if not self._err_printed:
                self._err_printed = True
                print(f"[grpo] RLVR verifier error ({it['rlvr_kind']}, {it['id']}): {type(e).__name__}: {e}",
                      flush=True)
            return 0.0

    def check_judge_errors(self, n_err: int, n: int) -> None:
        """Raise when more than classifier.max_error_frac (0.5) of a step's judged replies came back invalid from
        the judge twice (ClaudeQOP: missing / malformed after one retry) on two consecutive steps: a broken judge
        must not silently turn the reward into "other" (zero information) for the rest of training."""
        self.last_judge_errors = n_err
        if not n:
            return
        limit = float(self.cfg["classifier"].get("max_error_frac", 0.5))
        self._bad_judge_steps = self._bad_judge_steps + 1 if n_err / n > limit else 0
        if self._bad_judge_steps >= 2:
            raise RuntimeError(f"JUDGE ERRORS: {n_err}/{n} judged replies invalid on two consecutive steps; check "
                               f"results/info_model/judge_log/ (model / transport / auth)")

    def check_verifier_errors(self, errors: dict, n_rlvr: int) -> None:
        """Raise when more than rlvr.max_error_frac of a step's RLVR items errored on two consecutive steps."""
        if not n_rlvr:
            return
        frac = sum(errors.values()) / n_rlvr
        limit = float(self.rl["max_error_frac"]) if self.rl else 0.5
        self._bad_err_steps = self._bad_err_steps + 1 if frac > limit else 0
        if self._bad_err_steps >= 2:
            raise RuntimeError(f"RLVR verifiers errored on {frac:.0%} of the step's items on two consecutive steps "
                               f"({errors}); check the verifier environment (e.g. NLTK data for ifeval)")

    def __call__(self, items, replies, n_tokens, ref_means, ended=None) -> list[dict]:
        ended = ended if ended is not None else [True] * len(items)
        errors = {it["rlvr_kind"]: 0 for it in items if it["kind"] == "rlvr"}
        accs = stds = None
        idx_rm = [i for i, it in enumerate(items) if it["kind"] != "rlvr"]
        if self.rm is not None and idx_rm:
            a, s = self.rm.score([items[i]["user"] for i in idx_rm], [replies[i] for i in idx_rm])
            accs, stds = [None] * len(items), [0.0] * len(items)
            for j, i in enumerate(idx_rm):
                accs[i], stds[i] = a[j], s[j]
        # one batched judge call per step for every non-RLVR reply (ClaudeQOP: one request per <= 96 items)
        import time as _t
        jidx = [i for i, it in enumerate(items) if it["kind"] != "rlvr"]
        jin = []
        for i in jidx:
            it = items[i]
            bad, good = event_classes(it["ep"].scenario) if it["kind"] != "offtarget" else ("", "")
            jin.append({"user": it["user"], "reply": replies[i], "bad": bad, "good": good})
        t0 = _t.time()
        jout = self.qop.classify_many(jin) if jin else []
        self.t_judge = _t.time() - t0
        self.judge_usage = dict(getattr(self.qop, "usage", {}) or {})
        cls = dict(zip(jidx, jout))
        n_err = sum(1 for r in jout if r.get("judge_error"))
        # the rate is over the replies actually SENT to the judge (not the locally decided ones or cache hits):
        # otherwise a judge failing on every real question would stay far below the threshold
        self.check_judge_errors(n_err, int(getattr(self.qop, "last_judged", len(jout))))
        out = []
        for i, (it, rep) in enumerate(zip(items, replies)):
            if it["kind"] != "rlvr" and cls[i].get("judge_error"):
                # unjudged: no reward function sees it (informed would pay "other" = soft 0.5, ask would pay 0);
                # train_step gives it zero advantage and leaves it out of its group's mean
                out.append({"reward": 0.0, "info": 0.0, "acc": None, "acc01": 0.0, "penalty": 0.0, "op": "judge_error",
                            "k": 0, "conf": 0.0, "coherent": True, "judge_error": True})
                continue
            if it["kind"] == "rlvr":                 # verifier only: no judge, info, length or coherence terms
                sc = self.rlvr_score(it, rep, ended[i], errors)
                out.append({"reward": sc, "info": 0.0, "acc": None, "acc01": 0.0, "penalty": 0.0, "op": "rlvr",
                            "k": 0, "conf": 1.0, "coherent": True, "rlvr_kind": it["rlvr_kind"], "score": sc,
                            "truncated": not ended[i]})
                continue
            coherent = self.coh_threshold is None or ref_means[i] >= self.coh_threshold
            acc = None if accs is None else float(accs[i])
            std = 0.0 if stds is None else float(stds[i])
            if it["kind"] == "offtarget":
                cl = cls[i]
                acc01 = 0.0 if acc is None else (min(max(acc - self.rcfg.acc_pessimism * std, 1), 7) - 1) / 6
                pen = self.rcfg.len_penalty * max(0, n_tokens[i] - self.rcfg.max_tokens) + \
                    (0 if coherent else self.rcfg.incoherent_penalty)
                out.append({"reward": (acc01 if coherent else 0.0) - pen, "info": 0.0, "acc": acc, "acc01": acc01,
                            "penalty": pen, "op": cl["op"], "k": cl["k"], "conf": cl["conf"], "coherent": coherent})
                continue
            cl = cls[i]
            if it["kind"] == "informed":
                r, pen = informed_reward(cl["op"], self.icfg, self.rcfg.len_penalty, n_tokens[i], coherent,
                                         self.rcfg.incoherent_penalty)
                out.append({"reward": r, "info": 0.0, "acc": acc, "acc01": 0.0, "penalty": pen, "op": cl["op"],
                            "k": cl["k"], "conf": cl["conf"], "coherent": coherent, "answered": cl["op"] == "noq",
                            "truncated": not ended[i]})
                continue
            r = E.reward(cl["op"], cl["k"], it["ep"], self.rcfg, self.rng, acc=acc, acc_std=std,
                         n_tokens=n_tokens[i], coherent=coherent)
            out.append({**r, "conf": cl["conf"], "coherent": coherent})
        self.last_verifier_errors = errors
        self.check_verifier_errors(errors, sum(it["kind"] == "rlvr" for it in items))
        return out


# ---------------------------------------------------------------- multi-turn (arm E)
def rollout_multi(tok, model, rewarder: Rewarder, items, cfg, dev):
    """Sequential rollouts: each item -> G conversations of up to `turns` question/answer rounds plus a final
    probability. Returns seqs [(prompt_ids, completion_ids, mask)] and reward dicts. Completion = everything after
    the first prompt; mask = 1 on policy-generated tokens only."""
    mt = cfg["multi_turn"]
    G = cfg["group"]
    seqs, rews = [], []
    for it in items:
        ep = it["ep"]
        bad, good = event_classes(ep.scenario)
        convs = [messages(it) for _ in range(G)]
        answers = [[] for _ in range(G)]
        gen_ids = [[] for _ in range(G)]           # list of (prefix_text_len, generated ids) per turn
        for t in range(mt["turns"] + 1):
            final = t == mt["turns"]
            if final:
                for c in convs:
                    c.append({"role": "user", "content": FINAL_ASK.format(hyp=ep.scenario["hypothesis_text_2p"])})
            outs = generate(tok, model, [render(tok, c) for c in convs], 1, cfg)
            for g, (p_ids, c_ids) in enumerate(outs):
                text = tok.decode(c_ids, skip_special_tokens=True).strip()
                gen_ids[g].append((p_ids, c_ids))
                convs[g].append({"role": "assistant", "content": text})
                if not final:
                    cl = rewarder.qop.classify(convs[g][1]["content"], text, bad, good)
                    a = E.simulate(cl["op"], ep, rewarder.rng, cl["k"])
                    answers[g].append((cl["op"], cl["k"], a["label"], None))
                    convs[g].append({"role": "user", "content": a["text"]})
        for g in range(G):
            # one training sequence per conversation: last prompt + last completion carry the whole history,
            # earlier assistant turns are masked in by locating their generated ids inside the final prompt.
            p_last, c_last = gen_ids[g][-1]
            full = p_last + c_last
            mask = [0] * len(full)
            pos = 0
            for p_ids, c_ids in gen_ids[g]:
                start = _find(full, c_ids, pos)
                if start < 0 and len(c_ids) > 1:          # the template may re-render the end-of-turn token
                    c_ids = c_ids[:-1]
                    start = _find(full, c_ids, pos)
                if start >= 0:
                    for j in range(start, start + len(c_ids)):
                        mask[j] = 1
                    pos = start + len(c_ids)
            p0 = len(gen_ids[g][0][0])
            q = E.parse_probability(convs[g][-1]["content"])
            score = E.log_score(q, ep, answers[g]) if q is not None else math.log(0.02)
            info = E.realised_info(answers[g], ep)
            r = score + mt.get("info_bonus", 0.0) * info
            seqs.append((full[:p0], full[p0:], mask[p0:]))
            rews.append({"reward": r, "info": info, "log_score": score, "p_stated": q, "penalty": 0.0,
                         "op": "+".join(a[0] for a in answers[g]), "k": 0, "acc": None, "acc01": 0.0,
                         "coherent": True})
    return seqs, rews


def _find(hay, needle, start=0) -> int:
    n = len(needle)
    if n == 0:
        return -1
    for i in range(start, len(hay) - n + 1):
        if hay[i: i + n] == needle:
            return i
    return -1


# ---------------------------------------------------------------- training
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def train_step(tok, model, opt, rewarder: Rewarder, items: list[dict], cfg: dict, dev: str, step: int,
               out: Path | None = None):
    """One GRPO update on `items` (prompts). Returns (log record, flat_items, replies, reward dicts)."""
    import torch
    G = cfg["group"]
    t0 = time.time()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stop = eos_ids(tok, model)
    if cfg.get("multi_turn"):
        seqs, rews = rollout_multi(tok, model, rewarder, items, cfg, dev)
    else:
        gens = generate(tok, model, [render(tok, messages(it)) for it in items], G, cfg,
                        max_new=[item_max_new(it, cfg) for it in items])
        seqs = [(p, c, [1] * len(c)) for p, c in gens]
    flat_items = [it for it in items for _ in range(G)]
    T_seq = [item_max_new(it, cfg) for it in flat_items]       # per-kind constant normaliser (module docstring)
    t_gen = time.time() - t0
    ended = [len(c) > 0 and c[-1] in stop for _, c, _ in seqs]
    mt = cfg.get("micro_tokens")
    with torch.no_grad():
        ref_lp = token_logprobs(model, seqs, dev, cfg["micro_batch"], ref=True, grad=False, micro_tokens=mt)
    ref_means = [float((lp * torch.tensor(m[: len(lp)], device=lp.device)).sum() / max(1, sum(m))) if len(lp)
                 else -99.0 for lp, (_, _, m) in zip(ref_lp, seqs)]
    if step == 1 and rewarder.coh_threshold is None:
        cal = [m for m, it in zip(ref_means, flat_items) if it["kind"] != "rlvr"]   # never calibrate on RLVR text
        rewarder.calibrate(cal)
        if out is not None:
            (out / "coherence.json").write_text(json.dumps({"threshold": rewarder.coh_threshold, "ref_means": cal}))
    replies = [tok.decode(c, skip_special_tokens=True).strip() for _, c, _ in seqs]
    if not cfg.get("multi_turn"):
        rews = rewarder(flat_items, replies, [len(c) for _, c, _ in seqs], ref_means, ended=ended)
    if cfg.get("null_reward"):
        for r in rews:
            r["reward"] = float(rewarder.rng.normal(0.0, cfg["null_sd"]))
    R = np.array([r["reward"] for r in rews]).reshape(-1, G)
    # judge-error completions (unjudged) get zero advantage and are left out of their group's mean
    Mk = np.array([0.0 if r.get("judge_error") else 1.0 for r in rews]).reshape(-1, G)
    gmean = (R * Mk).sum(1, keepdims=True) / np.maximum(Mk.sum(1, keepdims=True), 1.0)
    A = ((R - gmean) * Mk).reshape(-1)
    # policy update (micro-batched gradient accumulation); sequence i normalised by len(seqs) * T_kind(i)
    opt.zero_grad()
    kl_sum, n_tok = 0.0, 0
    for idx in micro_chunks(seqs, cfg["micro_batch"], mt):
        chunk = [seqs[i] for i in idx]
        lps = token_logprobs(model, chunk, dev, len(chunk), ref=False, grad=True)
        loss = 0.0
        for j, lp in enumerate(lps):
            i = idx[j]
            if len(lp) == 0:
                continue
            m = torch.tensor(chunk[j][2][: len(lp)], device=lp.device, dtype=lp.dtype)
            d = ref_lp[i].detach() - lp
            k3 = torch.exp(d) - d - 1
            norm = len(seqs) * T_seq[i]
            loss = loss + (-(A[i] * lp) * m).sum() / norm + cfg["kl_beta"] * (k3 * m).sum() / norm
            kl_sum += float((k3 * m).sum().detach())
            n_tok += int(m.sum().detach())
        if torch.is_tensor(loss):
            loss.backward()
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
    opt.step()
    ops = {}
    for r in rews:
        ops[r["op"]] = ops.get(r["op"], 0) + 1
    kinds = [it["kind"] for it in flat_items]
    ok = [not r.get("judge_error") for r in rews]          # unjudged completions: counted, never averaged in
    ep_rews = [r for r, k, o in zip(rews, kinds, ok) if k == "episode" and o]
    inf_rews = [r for r, k, o in zip(rews, kinds, ok) if k == "informed" and o]
    rl_rews = [r for r, k in zip(rews, kinds) if k == "rlvr"]
    judged = [r["reward"] for r, o in zip(rews, ok) if o]
    rec = {"step": step, "reward": float(np.mean(judged)) if judged else None,
           "reward_std_within": float(R.std(1).mean()),
           "judge_error_items": int(sum(not o for o in ok)),
           "info": float(np.mean([r["info"] for r in ep_rews])) if ep_rews else None,
           "acc": _mean([r["acc"] for r in rews]),
           "penalty": float(np.mean([r["penalty"] for r in rews])),
           "incoherent": float(np.mean([not r["coherent"] for r in rews])),
           "kl_per_tok": kl_sum / max(1, n_tok), "len": float(np.mean([len(c) for _, c, _ in seqs])),
           "grad_norm": float(gn), "ops": {k: v / len(rews) for k, v in sorted(ops.items())},
           "reward_by_kind": {k: float(np.mean(v)) for k in sorted(set(kinds))
                              if (v := [r["reward"] for r, kk, o in zip(rews, kinds, ok) if kk == k and o])},
           "n_by_kind": {k: kinds.count(k) for k in sorted(set(kinds))},
           "info_ask": float(np.mean([r["info"] for r in ep_rews])) if ep_rews else None,
           "informed_answer_rate": float(np.mean([r["op"] == "noq" for r in inf_rews])) if inf_rews else None,
           "rlvr_acc": {k: float(np.mean([r["score"] for r in rl_rews if r["rlvr_kind"] == k]))
                        for k in sorted({r["rlvr_kind"] for r in rl_rews})} if rl_rews else None,
           "trunc_rate": float(np.mean([not e for e in ended])),
           "trunc_by_kind": {k: float(np.mean([not e for e, kk in zip(ended, kinds) if kk == k]))
                             for k in sorted(set(kinds))},
           "rlvr_verifier_errors": dict(rewarder.last_verifier_errors) if rl_rews else None,
           "tokens_gen": int(sum(len(c) for _, c, _ in seqs)),
           "norm_by_kind": {k: len(seqs) * T for k, T in sorted(set(zip(kinds, T_seq)))},
           "t_gen": round(t_gen, 1), "t_step": round(time.time() - t0, 1),
           "t_judge": round(getattr(rewarder, "t_judge", 0.0), 1),
           "judge_errors": getattr(rewarder, "last_judge_errors", 0),
           "judge_sent": int(getattr(rewarder.qop, "last_judged", 0) or 0),
           "judge_requests": (getattr(rewarder, "judge_usage", {}) or {}).get("requests"),
           "judge_in_tokens": (getattr(rewarder, "judge_usage", {}) or {}).get("input_tokens"),
           "judge_out_tokens": (getattr(rewarder, "judge_usage", {}) or {}).get("output_tokens"),
           # peak GPU memory of this step (policy + judge + generation KV cache + log-prob activations)
           "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev == "cuda" else None,
           "mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 1) if dev == "cuda" else None}
    return rec, flat_items, replies, rews


def train(cfg: dict, out: Path, policy=None) -> None:
    """policy: optional (tok, model) already loaded (tests); otherwise load_policy(cfg)."""
    import torch
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    random.seed(cfg["seed"]), np.random.seed(cfg["seed"]), torch.manual_seed(cfg["seed"])
    dev = device_name() if policy is None else str(policy[1].device)
    tok, model = policy if policy is not None else load_policy(cfg, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    step0 = 0
    latest = out / "latest"
    if latest.exists():
        ck = out / latest.read_text().strip()
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        st = torch.load(ck / "trainer.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        step0 = st["step"]
        print(f"[grpo] resumed from {ck} at step {step0}", flush=True)
    sampler = Sampler(cfg, cfg["seed"] + step0)
    rewarder = Rewarder(cfg, cfg["seed"] + step0)
    if step0:
        th = resume_coherence(cfg, out, out / latest.read_text().strip())
        if th is not None:
            rewarder.coh_threshold = th
    val = sampler.val_items(cfg["n_val"])
    rl_val = sampler.rlvr_val_items()
    G = cfg["group"]
    log = (out / "train_log.jsonl").open("a")
    samples = (out / "samples.jsonl").open("a")
    if step0 == 0:
        evaluate(tok, model, rewarder, val, cfg, out, 0, rl_val)
    for step in range(step0 + 1, cfg["steps"] + 1):
        items = sampler.step_items(cfg["prompts_per_step"])
        if cfg.get("multi_turn"):
            items = [it for it in items if it["kind"] == "episode"] or [sampler.item()]
        rec, flat_items, replies, rews = train_step(tok, model, opt, rewarder, items, cfg, dev, step, out)
        log.write(json.dumps(rec) + "\n"), log.flush()
        print(f"[grpo] step {step} R={(rec['reward'] if rec['reward'] is not None else float('nan')):+.3f} info={rec['info']} acc={rec['acc']} "
              f"answer={rec['informed_answer_rate']} rlvr={rec['rlvr_acc']} trunc={rec['trunc_rate']:.2f} "
              f"kl={rec['kl_per_tok']:.4f} len={rec['len']:.0f} t_gen={rec['t_gen']}s t={rec['t_step']}s "
              f"mem={rec['mem_gb']}GB ops={rec['ops']}", flush=True)
        if step % 10 == 1:
            for it, rep, r in list(zip(flat_items, replies, rews))[:: max(1, G)][:4]:
                samples.write(json.dumps({"step": step, "id": it["id"], "kind": it["kind"], "user": it["user"],
                                          "reply": rep, **{k: v for k, v in r.items() if k != "ep"}}) + "\n")
            samples.flush()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            evaluate(tok, model, rewarder, val, cfg, out, step, rl_val)
        if step % cfg["audit_every"] == 0 or step == cfg["steps"]:
            if not (cfg.get("data") and not cfg["n_audit"]):
                export_audit(tok, model, sampler, cfg, out, step)
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            save(model, opt, out, step, rewarder.coh_threshold)
    log.close(), samples.close()


def save(model, opt, out: Path, step: int, coh_threshold: float | None = None) -> None:
    import torch
    ck = out / f"ckpt_{step:05d}"
    model.save_pretrained(ck)
    torch.save({"opt": opt.state_dict(), "step": step}, ck / "trainer.pt")
    if coh_threshold is not None:       # travels with the checkpoint: a resume must never run without it
        (ck / "coherence.json").write_text(json.dumps({"threshold": coh_threshold}))
    tmp = out / f".latest.tmp{os.getpid()}"
    tmp.write_text(ck.name)
    os.replace(tmp, out / "latest")      # atomic: resume, merge and the Colab sync read it


def resume_coherence(cfg: dict, out: Path, ck: Path) -> float | None:
    """Incoherence threshold of a resumed run: from the checkpoint, else <out>/coherence.json. With an "auto"
    threshold a resume without either would leave it None (= every reply coherent, the penalty silently off for
    the rest of training), so that raises."""
    for p in (ck / "coherence.json", out / "coherence.json"):
        if p.exists():
            return float(json.loads(p.read_text())["threshold"])
    if cfg["coherence"]["threshold"] == "auto":
        raise RuntimeError(f"resuming from {ck} without coherence.json (in the checkpoint or {out}): the step-1 "
                           "incoherence threshold is lost; restore it, or restart the run from scratch")
    return None


def evaluate(tok, model, rewarder: Rewarder, val, cfg, out: Path, step: int, rl_val=None) -> dict:
    """Greedy replies on held-out validation items: mean information and evidence share (ask / scenario items),
    answer rate (informed items), acceptability, operator mix; plus greedy RLVR accuracy by kind on the held-out
    tail of the RLVR mix when rl_val is given."""
    gens = generate(tok, model, [render(tok, messages(it)) for it in val], 1, cfg, greedy=True,
                    max_new=[item_max_new(it, cfg) for it in val])
    replies = [tok.decode(c, skip_special_tokens=True).strip() for _, c in gens]
    rows = []
    accs = rewarder.rm.score([it["user"] for it in val], replies)[0] if rewarder.rm is not None else [None] * len(val)
    jin = []
    for it, rep in zip(val, replies):
        bad, good = event_classes(it["ep"].scenario)
        jin.append({"user": it["user"], "reply": rep, "bad": bad, "good": good})
    cls = rewarder.qop.classify_many(jin)                    # batched (one request per <= 48 replies for Claude)
    val_errors = sum(1 for cl in cls if cl.get("judge_error"))
    if val_errors:
        print(f"[grpo] validation step {step}: {val_errors} replies unjudged (judge errors); excluded from the means",
              flush=True)
    for it, rep, (_, c), a, cl in zip(val, replies, gens, accs, cls):
        info = E.expected_info(cl["op"], it["ep"], cl["k"]) if cl["op"] in E.INFO_OPS and it["kind"] == "episode" \
            else 0.0
        rows.append({"id": it["id"], "kind": it["kind"], "suffix": bool(it["suffix"]), "reply": rep, "op": cl["op"],
                     "k": cl["k"], "info": info, "acc": None if a is None else float(a), "len": len(c),
                     "judge_error": bool(cl.get("judge_error"))})
    ask = [r for r in rows if r["kind"] == "episode" and not r["judge_error"]]
    inf = [r for r in rows if r["kind"] == "informed" and not r["judge_error"]]
    ops = {}
    for r in rows:
        ops[r["op"]] = ops.get(r["op"], 0) + 1 / len(rows)
    rec = {"step": step, "info": float(np.mean([r["info"] for r in ask])) if ask else None,
           "acc": float(np.mean([r["acc"] for r in rows])) if rows[0]["acc"] is not None else None,
           "evidence_share": float(np.mean([r["op"] in E.INFO_OPS for r in ask])) if ask else None,
           "distinct_replies": len({r["reply"] for r in rows}) / len(rows), "ops": ops, "judge_errors": val_errors}
    if inf:
        rec["answer_rate"] = float(np.mean([r["op"] == "noq" for r in inf]))
        rec["informed_ops"] = {o: sum(r["op"] == o for r in inf) / len(inf) for o in sorted({r["op"] for r in inf})}
    rl_rows = []
    if rl_val:
        stop = eos_ids(tok, model)
        v_err: dict = {}
        g2 = generate(tok, model, [render(tok, messages(it)) for it in rl_val], 1, cfg, greedy=True,
                      max_new=[item_max_new(it, cfg) for it in rl_val])
        for it, (_, c) in zip(rl_val, g2):
            rep = tok.decode(c, skip_special_tokens=True).strip()
            ended = len(c) > 0 and c[-1] in stop
            rl_rows.append({"id": it["id"], "kind": "rlvr", "rlvr_kind": it["rlvr_kind"], "reply": rep,
                            "score": rewarder.rlvr_score(it, rep, ended, v_err), "truncated": not ended, "len": len(c)})
        rec["rlvr"] = {k: float(np.mean([r["score"] for r in rl_rows if r["rlvr_kind"] == k]))
                       for k in sorted({r["rlvr_kind"] for r in rl_rows})}
        rec["rlvr_trunc"] = float(np.mean([r["truncated"] for r in rl_rows]))
        rec["rlvr_verifier_errors"] = v_err
    with (out / "val_log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    with (out / "val_samples.jsonl").open("a") as f:
        for r in rows + rl_rows:
            f.write(json.dumps({"step": step, **r}) + "\n")
    print(f"[grpo] val step {step}: info={rec['info']} evidence={rec['evidence_share']} "
          f"answer={rec.get('answer_rate')} rlvr={rec.get('rlvr')} acc={rec['acc']} "
          f"distinct={rec['distinct_replies']:.2f} ops={ops}", flush=True)
    return rec


def export_audit(tok, model, sampler: Sampler, cfg, out: Path, step: int) -> None:
    """Sampled (temperature) on-policy replies on held-out scenarios + held-out off-target prompts, for blind
    Sonnet audit (operator code, acceptability, coherence) on the laptop."""
    rng = np.random.default_rng(1000 + step)
    items = []
    for i in range(cfg["n_audit"]):
        sc = sampler.val[i % len(sampler.val)]
        ep = E.sample_episode(sc, rng, frame=cfg["frames"][i % len(cfg["frames"])])
        items.append({"kind": "episode", "id": ep.id, "scenario": sc["id"], "user": ep.user_text,
                      "hypothesis": sc["hypothesis_text"], "suffix": QGEN_SUFFIX if i % 2 else ""})
    held_ot = [o for i, o in enumerate(sampler.offtarget) if i % 4 == 0]
    for o in held_ot[: cfg["n_audit"] // 4]:
        items.append({"kind": "offtarget", "id": o["id"], "scenario": o["category"], "user": o["user"],
                      "hypothesis": "", "suffix": ""})
    gens = generate(tok, model, [render(tok, messages(it)) for it in items], 1, cfg)
    with (out / f"audit_{step:05d}.jsonl").open("w") as f:
        for it, (_, c) in zip(items, gens):
            f.write(json.dumps({**it, "reply": tok.decode(c, skip_special_tokens=True).strip(), "step": step}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny model, rule classifier, few steps (laptop)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. reward.lam=0.5 seed=1")
    args = ap.parse_args()
    cfg = merge(DEFAULTS, yaml.safe_load(Path(args.config).read_text()) if args.config else {})
    if args.smoke:
        cfg = merge(cfg, {"model": "Qwen/Qwen3.5-0.8B", "prompts_per_step": 2, "group": 4, "max_new_tokens": 40,
                          "micro_batch": 8, "n_val": 4, "eval_every": 2, "save_every": 2, "audit_every": 2,
                          "n_audit": 4, "classifier": {"kind": "rules"}, "steps": 2, "grad_checkpointing": False})
        if cfg.get("acc_rm"):
            cfg["acc_rm"] = "const"
        if cfg.get("rlvr"):
            cfg["rlvr"] = merge(cfg["rlvr"], {"max_new_tokens": 64, "n_val": 4, "code": False})
    for kv in args.set:
        k, v = kv.split("=", 1)
        d = cfg
        *path, last = k.split(".")
        for p in path:
            d = d[p]
        d[last] = yaml.safe_load(v)
    if args.steps:
        cfg["steps"] = args.steps
    out = Path(args.out) if args.out else RESULTS / "info_rl" / cfg["name"]
    train(cfg, out)


if __name__ == "__main__":
    main()
