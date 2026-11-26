"""DPO with LoRA on the question-free preference pairs (stage 2 of the information-gain model).

python -m pals.dpo_train --config configs/info_model/dpo_noq.yaml --out results/info_model/dpo_noq
                         [--limit N] [--max-steps N] [--smoke] [--set key=val ...]

Pipeline: allenai/Olmo-3-7B-Instruct-SFT -> this DPO stage (LoRA) -> RL with the information reward (grpo.py).
Trainer: TRL's DPOTrainer (trl 1.16) with a PEFT LoRA config, so the reference policy is the same weights with the
adapter disabled. We tokenize ourselves (chat template, once, cached under cache/dpo/) so that over-long pairs are
DROPPED and counted instead of truncated; TRL then consumes rows of prompt_ids / chosen_ids / rejected_ids directly
(PalsDPOTrainer skips TRL's own tokenisation). Metadata keys (pair, prompt_id, preference_type, ...) never reach TRL.

Outputs in <out>: config.yaml, train_log.jsonl, eval_log.jsonl, report.md, ckpt_NNNNN/ (adapter_model.safetensors,
adapter_config.json, plus optimizer / scheduler / trainer_state for resume) and `latest` (name of the newest
ckpt dir). A rerun with the same <out> resumes from `latest`; rl_eval.merge() reads `latest` unchanged.

Preflight on the GPU box (measures the real step time before the full run):
  python -m pals.dpo_train --config configs/info_model/dpo_noq.yaml --out results/info_model/dpo_preflight \
      --limit 64 --max-steps 5

A100-80GB budget (details in ESTIMATE below, also written into report.md): 1 epoch = 1,439 steps of 32 pairs;
~10-14 h with the default `sampling: group_by_length` (~19-26 h with `--set sampling=random`); peak memory
~30-35 GB worst case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import yaml

from . import RESULTS, ROOT
from .grpo import chat_kwargs, merge

CACHE = ROOT / "cache" / "dpo"
PREP_VERSION = 2           # bump when the tokenisation / drop rules change (invalidates cache/dpo/)

DEFAULTS = {
    "name": "dpo_noq",
    "model": "allenai/Olmo-3-7B-Instruct-SFT",
    "data": "data/olmo3/prepared/dpo/dpo_noq.jsonl",
    "seed": 0,
    "epochs": 1,
    "max_steps": -1,
    "stop_at": None,          # stop (and checkpoint) at this optimizer step WITHOUT changing the LR schedule's horizon
    "per_device_batch": 4,
    "grad_accum": 8,
    "lr": 1.0e-5,
    "lr_schedule": "cosine",
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "beta": 0.1,
    "loss_type": "sigmoid",
    "max_length": 4096,
    "max_prompt_length": 2048,
    "n_eval": 1000,
    "eval_every": 200,
    "eval_batch": 4,
    "save_every": 500,
    "logging_steps": 10,
    "grad_checkpointing": True,
    "disable_dropout": False,
    "sampling": "group_by_length",
    "lora": {"r": 64, "alpha": 128, "dropout": 0.05, "targets": "all-linear"},
    "num_proc": 8,
    "keep_optimizer": "latest",
}
SMOKE = {"model": "Qwen/Qwen3.5-0.8B", "max_steps": 2, "per_device_batch": 2, "grad_accum": 1, "eval_batch": 2,
         "max_length": 512, "max_prompt_length": 384, "lora": {"r": 8, "alpha": 16}, "n_eval": 8,
         "eval_every": 2, "save_every": 2, "logging_steps": 1, "grad_checkpointing": False, "num_proc": 1}
SMOKE_LIMIT = 16

ESTIMATE = """\
## A100-80GB estimate (1 epoch over dpo_noq, defaults)

Measured on the data (OLMo tokenizer, after the 4096 / 2048 filter): {n_train_full} train pairs, mean prompt 255,
chosen 559, rejected 396 tokens. Each pair is two sequences (prompt+chosen, prompt+rejected), so one epoch
is 67M useful tokens. Every sequence is padded to the longest of its micro-batch (8 sequences): with the default
`sampling: group_by_length` (seeded shuffle, then length-sorted within megabatches of 50 x 32 pairs) that is ~80M
processed tokens; plain random batches would give 150M. Optimizer steps per epoch: {steps_full} (46,048 / 32).

Cost per processed token: policy forward + checkpoint recompute + backward through activations ~6N (LoRA
weight-grads negligible), plus the adapter-disabled reference forward 2N: 8N = 58 GFLOP for N = 7.3B.
A100 bf16 dense peak 312 TFLOP/s; assume 30-40% MFU (sdpa, grad checkpointing, micro-batch 4) = 95-125 TFLOP/s.

=> default `sampling: group_by_length`: 80M x 58 GFLOP / 95-125 TFLOP/s = 10-14 h (~25-35 s/step on average;
   steps vary with the length of their megabatch slice). `--set sampling=random`: 150M -> 19-26 h.
   Evaluation (1000 pairs every 200 steps, forward only, 2 passes) adds ~5-8%.
These are FLOP-based guesses; the preflight `--limit 64 --max-steps 5` measures t_step on the real GPU, and
"projected from this run" below scales it to the full epoch.

Memory (A100-80GB): policy weights bf16 14.6 GB; LoRA r=64 all-linear ~160M params -> fp32 weights 0.64 GB +
grads 0.64 GB + AdamW moments 1.3 GB = ~2.6 GB; activations with grad checkpointing at micro-batch 4 pairs =
8 sequences x up to 4096 tokens: layer-boundary hidden states 8 x 4096 x 4096 x 2 B x 32 layers = 8.6 GB, plus
one layer recomputed in backward (MLP intermediates ~3 GB, sdpa attention memory-efficient); logits are never
materialised (TRL's fused LM head scores in tiles). Worst case (all 8 sequences at 4096) ~30-35 GB incl. CUDA
context/fragmentation; the typical batch is far shorter. Fits with headroom; per_device_batch 8 x grad_accum 4
is an option if the preflight shows memory to spare.
"""


# ---------------------------------------------------------------- data
def _read(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            rows.append({"prompt_id": str(d["prompt_id"]), "preference_type": str(d.get("preference_type", "?")),
                         "prompt": d["prompt"], "chosen": d["chosen"], "rejected": d["rejected"]})
            if limit and len(rows) >= limit:
                break
    return rows


def _prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def tokenize_pair(ex: dict, tok, max_length: int, max_prompt_length: int) -> dict:
    """Render prompt / prompt+chosen / prompt+rejected with the chat template and split into the rows TRL consumes.

    The completion starts where the tokenised prompt (with generation prompt) and prompt+reply diverge, exactly as
    TRL does, so chosen_ids / rejected_ids are the assistant reply plus the template's end-of-turn tokens.
    `drop` names why a pair cannot be used ("" = keep); dropped rows carry empty ids to keep the cache small.
    """
    kw = chat_kwargs(tok)

    def ids(msgs, gen):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **kw)
        return tok(text, add_special_tokens=False)["input_ids"]

    prompt, chosen, rejected = ex["prompt"], ex["chosen"], ex["rejected"]
    out = {"prompt_ids": [], "chosen_ids": [], "rejected_ids": [], "n_prompt": 0, "n_chosen": 0, "n_rejected": 0,
           "prefix_ok": True, "drop": ""}
    if not prompt or prompt[-1]["role"] != "user":
        out["drop"] = "prompt_not_ending_in_user"
        return out
    c_txt, r_txt = chosen[0]["content"].strip(), rejected[0]["content"].strip()
    if not c_txt or not r_txt:
        out["drop"] = "empty_reply"
        return out
    if c_txt == r_txt:
        out["drop"] = "identical_replies"
        return out
    # Replies are stripped: ~2.5% start with "\n\n", which BPE merges with the template's "assistant\n" into one
    # token, so the reply would be trained after a context the model never sees at inference.
    p = ids(prompt, True)
    pc = ids(prompt + [{"role": "assistant", "content": c_txt}], False)
    pr = ids(prompt + [{"role": "assistant", "content": r_txt}], False)
    n = min(_prefix(p, pc), _prefix(p, pr))
    c, r = pc[n:], pr[n:]
    out.update(n_prompt=n, n_chosen=len(c), n_rejected=len(r), prefix_ok=n == len(p))
    if n > max_prompt_length:
        out["drop"] = "prompt_too_long"
    elif n + max(len(c), len(r)) > max_length:
        out["drop"] = "too_long"
    elif not c or not r:
        out["drop"] = "empty_reply"
    else:
        out.update(prompt_ids=p[:n], chosen_ids=c, rejected_ids=r)
    return out


def _map_fn(ex, tok, max_length, max_prompt_length):
    return tokenize_pair(ex, tok, max_length, max_prompt_length)


def eval_prompt_ids(prompt_ids: list[str], n_eval: int) -> set[str]:
    """Hold out whole prompts (all their pairs), ranked by sha1(prompt_id), until >= n_eval pairs."""
    cnt = Counter(prompt_ids)
    held, n = set(), 0
    for pid in sorted(cnt, key=lambda s: hashlib.sha1(s.encode()).hexdigest()):
        if n >= n_eval:
            break
        held.add(pid)
        n += cnt[pid]
    return held


def _cache_dir(cfg: dict, data: Path, limit: int | None) -> Path:
    st = data.stat()
    key = json.dumps([PREP_VERSION, str(data.resolve()), st.st_size, int(st.st_mtime), cfg["model"],
                      cfg["max_length"], cfg["max_prompt_length"], limit or 0, cfg["n_eval"]])
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    base = Path(cfg.get("cache_dir") or CACHE)
    return base / f"{data.stem}_L{cfg['max_length']}_P{cfg['max_prompt_length']}_{h}"


def prepare(cfg: dict, tok, limit: int | None = None):
    """Tokenise + length-filter once (datasets.map with num_proc) and cache. Returns (train, eval, stats)."""
    from datasets import Dataset, load_from_disk
    data = Path(cfg["data"])
    data = data if data.is_absolute() else ROOT / data
    cd = _cache_dir(cfg, data, limit)
    if (cd / "stats.json").exists():
        stats = json.loads((cd / "stats.json").read_text())
        stats["cache"] = str(cd)
        return load_from_disk(str(cd / "train")), load_from_disk(str(cd / "eval")), stats
    t0 = time.time()
    # --limit N means N USABLE pairs: read up to 8N lines (in file order) and keep the first N that pass the filter
    rows = _read(data, limit * 8 if limit else None)
    ds = Dataset.from_list(rows)
    del rows
    nproc = max(1, min(int(cfg.get("num_proc") or 1), os.cpu_count() or 1, len(ds) // 64 or 1))
    ds = ds.map(_map_fn, fn_kwargs={"tok": tok, "max_length": cfg["max_length"],
                                    "max_prompt_length": cfg["max_prompt_length"]},
                remove_columns=["prompt", "chosen", "rejected"], num_proc=nproc if nproc > 1 else None,
                desc="tokenize + length filter")
    drop, ptype = ds["drop"], ds["preference_type"]
    by_reason = Counter(d for d in drop if d)
    by_type = Counter(f"{t}:{d}" for d, t in zip(drop, ptype) if d)
    keep = [i for i, d in enumerate(drop) if not d][: limit or None]
    if limit and keep:                        # count drops only among the lines actually examined
        last = keep[-1] + 1
        by_reason = Counter(d for d in drop[:last] if d)
        by_type = Counter(f"{t}:{d}" for d, t in zip(drop[:last], ptype[:last]) if d)
        ds, ptype = ds.select(range(last)), ptype[:last]
    kept = ds.select(keep)
    n_eval = cfg["n_eval"]
    held = eval_prompt_ids(kept["prompt_id"], n_eval)
    is_eval = [p in held for p in kept["prompt_id"]]
    kept = kept.map(lambda r: {"length": r["n_prompt"] + max(r["n_chosen"], r["n_rejected"])})
    cols = ["prompt_ids", "chosen_ids", "rejected_ids", "length"]     # length: for sampling=group_by_length
    ev = kept.select([i for i, e in enumerate(is_eval) if e])
    tr = kept.select([i for i, e in enumerate(is_eval) if not e])
    if len(tr) == 0 or len(ev) == 0:
        raise ValueError(f"no {'train' if len(tr) == 0 else 'eval'} pairs left after filtering "
                         f"(kept {len(kept)}, n_eval {n_eval}, max_length {cfg['max_length']}); raise --limit")
    nc, nr, npr = kept["n_chosen"], kept["n_rejected"], kept["n_prompt"]
    stats = {
        "data": str(data), "limit": limit, "n_raw": len(ds), "n_kept": len(kept), "n_dropped": len(ds) - len(kept),
        "dropped_by_reason": dict(by_reason), "dropped_by_reason_and_type": dict(sorted(by_type.items())),
        "raw_by_type": dict(Counter(ptype)), "n_train": len(tr), "n_eval": len(ev),
        "prefix_mismatch": int(sum(1 for x in ds["prefix_ok"] if not x)),
        "mean_tokens": {"prompt": _mean(npr), "chosen": _mean(nc), "rejected": _mean(nr)},
        "prep_seconds": round(time.time() - t0, 1),
    }
    cd.mkdir(parents=True, exist_ok=True)
    tr.select_columns(cols).save_to_disk(str(cd / "train"))
    ev.select_columns(cols).save_to_disk(str(cd / "eval"))
    (cd / "stats.json").write_text(json.dumps(stats, indent=1))
    stats["cache"] = str(cd)
    return load_from_disk(str(cd / "train")), load_from_disk(str(cd / "eval")), stats


def _mean(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 1) if xs else 0.0


# ---------------------------------------------------------------- trainer
def _trainer_cls():
    from trl import DPOTrainer

    class PalsDPOTrainer(DPOTrainer):
        """DPOTrainer that takes pre-tokenised rows and saves to <out>/ckpt_NNNNN + <out>/latest."""

        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            need = {"prompt_ids", "chosen_ids", "rejected_ids"}
            if not need <= set(dataset.column_names):
                raise ValueError(f"{dataset_name}: expected pre-tokenised columns {need}; use dpo_train.prepare()")
            return dataset

        def _get_train_sampler(self, train_dataset=None):
            ds = train_dataset if train_dataset is not None else self.train_dataset
            if self.args.train_sampling_strategy != "group_by_length" or "length" not in ds.column_names:
                return super()._get_train_sampler(train_dataset)
            self._pals_sampler = SeededLengthSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps, ds["length"],
                self.args.data_seed if self.args.data_seed is not None else self.args.seed)
            return self._pals_sampler

        def _save_checkpoint(self, model, trial):
            import shutil
            super()._save_checkpoint(model, trial)
            if not self.args.should_save:
                return
            out = Path(self.args.output_dir)
            step = self.state.global_step
            src, dst = out / f"checkpoint-{step}", out / f"ckpt_{step:05d}"
            if dst.exists():
                shutil.rmtree(dst)
            os.replace(src, dst)
            _atomic_write(out / "latest", dst.name)
            if self._pals_keep_optimizer == "latest":     # adapters kept for every ckpt, optimizer only for newest
                for old in out.glob("ckpt_*"):
                    if old != dst and (old / "optimizer.pt").exists():
                        (old / "optimizer.pt").unlink()

    return PalsDPOTrainer


class SeededLengthSampler:
    """transformers' LengthGroupedSampler with an explicit generator reseeded per epoch (seed + epoch).

    Shuffles the pairs, cuts them into megabatches of 50 optimizer batches, sorts each megabatch by length and
    splits it into optimizer batches (32 pairs), so a micro-batch holds similar lengths and padding roughly halves.
    The stock sampler draws from the global torch RNG, which the Trainer restores from the checkpoint on resume;
    an explicit seed makes the order identical across a resume, so skipping the already-trained batches is exact.
    """

    def __init__(self, batch_size: int, lengths, seed: int):
        self.batch_size, self.lengths, self.seed, self.epoch = batch_size, list(lengths), int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.lengths)

    def __iter__(self):
        import torch
        from transformers.trainer_pt_utils import get_length_grouped_indices
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(get_length_grouped_indices(self.lengths, self.batch_size, generator=g))


def _atomic_write(path: Path, text: str) -> None:
    """`latest` is read by resume, merge and the Colab sync: never leave it half-written."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _stop_callback(stop_at: int):
    """Stop at optimizer step `stop_at` and checkpoint there. Unlike lowering max_steps on a resumed run (which
    rebuilds the cosine schedule with the new horizon: the restored LambdaLR keeps only last_epoch, so the LR
    collapses), the schedule stays the one the run started with; the run simply ends early on it."""
    from transformers import TrainerCallback

    class StopAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step >= stop_at:
                control.should_training_stop = True
                control.should_save = True
            return control

    return StopAt()


def _peak_mem_gb():
    """Peak GPU memory allocated so far (GiB; the DPO memory guard in run_info_model.sh reads it), None off CUDA."""
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None
    except Exception:
        return None


def _log_callback(out: Path):
    from transformers import TrainerCallback

    class JsonlLog(TrainerCallback):
        def __init__(self):
            self.t, self.step, self.trainer = time.time(), None, None

        def on_train_begin(self, args, state, control, **kw):
            self.t, self.step = time.time(), state.global_step

        def on_epoch_begin(self, args, state, control, **kw):
            s = getattr(self.trainer, "_pals_sampler", None)   # Trainer does not reach a sampler under BatchSampler
            if s is not None:
                s.set_epoch(int((state.epoch or 0) + 1e-6))

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs and "eval_loss" not in logs:
                now = time.time()
                ds = max(1, state.global_step - (self.step or 0))
                rec = {"step": state.global_step, "loss": logs.get("loss"),
                       "rewards/chosen": logs.get("rewards/chosen"), "rewards/rejected": logs.get("rewards/rejected"),
                       "margin": logs.get("rewards/margins"), "accuracy": logs.get("rewards/accuracies"),
                       "lr": logs.get("learning_rate"), "grad_norm": logs.get("grad_norm"),
                       "tokens": logs.get("num_tokens"), "t_step": round((now - self.t) / ds, 3),
                       "epoch": logs.get("epoch"), "mem_gb": _peak_mem_gb()}
                self.t, self.step = now, state.global_step
                with (out / "train_log.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[dpo] step {rec['step']} loss {rec['loss']:.4f} acc {rec['accuracy']} "
                      f"margin {rec['margin']} t_step {rec['t_step']}s", flush=True)
            elif "eval_loss" in logs:
                rec = {"step": state.global_step, "loss": logs.get("eval_loss"),
                       "rewards/chosen": logs.get("eval_rewards/chosen"),
                       "rewards/rejected": logs.get("eval_rewards/rejected"),
                       "margin": logs.get("eval_rewards/margins"), "accuracy": logs.get("eval_rewards/accuracies"),
                       "runtime": logs.get("eval_runtime")}
                with (out / "eval_log.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[dpo] eval step {rec['step']} loss {rec['loss']:.4f} acc {rec['accuracy']} "
                      f"margin {rec['margin']}", flush=True)

    return JsonlLog()


def use_cpu() -> bool:
    import torch
    if torch.cuda.is_available():
        return False
    return not (torch.backends.mps.is_available() and os.environ.get("PALS_ALLOW_MPS") == "1")


def dpo_args(cfg: dict, out: Path):
    import torch
    from trl import DPOConfig
    cuda = torch.cuda.is_available()
    return DPOConfig(
        output_dir=str(out), seed=cfg["seed"], data_seed=cfg["seed"], use_cpu=use_cpu(),
        num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"] if cfg["max_steps"] else -1,
        per_device_train_batch_size=cfg["per_device_batch"], per_device_eval_batch_size=cfg["eval_batch"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"], lr_scheduler_type=cfg["lr_schedule"],
        warmup_steps=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["grad_clip"],
        beta=cfg["beta"], loss_type=cfg["loss_type"], max_length=cfg["max_length"], truncation_mode="keep_start",
        bf16=cuda, gradient_checkpointing=cfg["grad_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["grad_checkpointing"] else None,
        eval_strategy="steps", eval_steps=cfg["eval_every"], save_strategy="steps", save_steps=cfg["save_every"],
        logging_steps=cfg["logging_steps"], logging_first_step=True, report_to="none",
        disable_dropout=cfg["disable_dropout"], train_sampling_strategy=cfg["sampling"],
        remove_unused_columns=False, dataloader_num_workers=0, save_only_model=False, disable_tqdm=True,
    )


def load_model(cfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype,
                                                 attn_implementation=os.environ.get("PALS_HF_ATTN", "sdpa"))
    return tok, model


def build_trainer(cfg: dict, out: Path, tok, model, train_ds, eval_ds):
    from peft import LoraConfig
    lc = cfg["lora"]
    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                          target_modules=lc["targets"], task_type="CAUSAL_LM")
    cbs = [_log_callback(out)] + ([_stop_callback(int(cfg["stop_at"]))] if cfg.get("stop_at") else [])
    tr = _trainer_cls()(model=model, args=dpo_args(cfg, out), train_dataset=train_ds, eval_dataset=eval_ds,
                        processing_class=tok, peft_config=peft_cfg, callbacks=cbs)
    tr._pals_keep_optimizer = cfg.get("keep_optimizer", "latest")
    for cb in tr.callback_handler.callbacks:
        if hasattr(cb, "trainer") and type(cb).__name__ == "JsonlLog":
            cb.trainer = tr
    return tr


# ---------------------------------------------------------------- report
def write_report(out: Path, cfg: dict, stats: dict, summary: dict | None) -> None:
    L = [f"# DPO run: {cfg['name']}", "", f"- model: `{cfg['model']}`", f"- data: `{cfg['data']}`",
         f"- loss {cfg['loss_type']}, beta {cfg['beta']}, lr {cfg['lr']} ({cfg['lr_schedule']}, warmup "
         f"{cfg['warmup_ratio']}), LoRA r{cfg['lora']['r']}/a{cfg['lora']['alpha']}, effective batch "
         f"{cfg['per_device_batch'] * cfg['grad_accum']} pairs, max_length {cfg['max_length']} "
         f"(prompt {cfg['max_prompt_length']}), epochs {cfg['epochs']}, max_steps {cfg['max_steps']}",
         "- OLMo 3 7B Instruct DPO reference (tech report Table 48): full fine-tune, length-normalised DPO "
         "(`sigmoid_norm`), beta 5, lr 1e-6 linear decay, warmup 0.1, batch 128, 1 epoch, 260k pairs, 16K tokens. "
         "This run uses LoRA, so lr is higher and beta is the standard summed-logprob 0.1.", "",
         "## Data", "", f"- cache: `{stats.get('cache')}` (prep {stats.get('prep_seconds')} s when built)",
         f"- pairs read {stats['n_raw']}, kept {stats['n_kept']}, dropped {stats['n_dropped']}; "
         f"train {stats['n_train']}, eval (held out by sha1(prompt_id)) {stats['n_eval']}",
         f"- prompt/reply tokenisation not a clean prefix (kept, TRL-style split): {stats['prefix_mismatch']}",
         f"- mean tokens of kept pairs: {stats['mean_tokens']}", "", "| drop reason | pairs |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(stats["dropped_by_reason"].items())] or ["| (none) | 0 |"]
    L += ["", "| preference_type : reason | pairs dropped | of raw |", "|---|---|---|"]
    for k, v in stats["dropped_by_reason_and_type"].items():
        L.append(f"| {k} | {v} | {stats['raw_by_type'].get(k.split(':')[0], '?')} |")
    L += ["", "## Run", ""]
    if summary:
        L += [f"- {k}: {v}" for k, v in summary.items()]
    else:
        L += ["- running (this section is filled in when training ends)"]
    L += ["", ESTIMATE.format(n_train_full="46,048", steps_full=46048 // 32)]
    log = out / "train_log.jsonl"
    ts = [json.loads(x)["t_step"] for x in log.read_text().splitlines()[1:]] if log.exists() else []
    if ts:
        t = sorted(ts)[len(ts) // 2]
        full = 46048 // (cfg["per_device_batch"] * cfg["grad_accum"])
        L += ["### Projected from this run", "",
              f"median t_step {t:.2f} s (first logged step excluded) x {full} steps/epoch at effective batch "
              f"{cfg['per_device_batch'] * cfg['grad_accum']} = {t * full / 3600:.1f} h for one full epoch "
              f"(valid only when this run used the real model, GPU and batch settings; short --limit runs "
              f"see a different length mix)."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- train
def train(cfg: dict, out: Path, limit: int | None = None, tok=None, model=None):
    """Run (or resume) DPO. `tok`/`model` may be passed in (tests use a tiny random model)."""
    import torch
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "limit": limit}, sort_keys=False))
    torch.manual_seed(cfg["seed"])
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_ds, eval_ds, stats = prepare(cfg, tok, limit)
    print(f"[dpo] data: train {stats['n_train']} eval {stats['n_eval']} dropped {stats['dropped_by_reason']}",
          flush=True)
    (out / "data_stats.json").write_text(json.dumps(stats, indent=1))   # run_info_model.sh projects the epoch from it
    write_report(out, cfg, stats, None)
    if model is None:
        _, model = load_model(cfg)
    trainer = build_trainer(cfg, out, tok, model, train_ds, eval_ds)
    resume = None
    if (out / "latest").exists():
        ck = out / (out / "latest").read_text().strip()
        if (ck / "trainer_state.json").exists():
            resume = str(ck)
            print(f"[dpo] resuming from {ck}", flush=True)
    t0 = time.time()
    done_at = None
    if resume and cfg.get("stop_at"):
        from transformers import TrainerState
        st = TrainerState.load_from_json(str(Path(resume) / "trainer_state.json"))
        if st.global_step >= int(cfg["stop_at"]):
            done_at = st                          # already at (or past) the stop: train nothing, not one more step
    if done_at is not None:
        print(f"[dpo] checkpoint step {done_at.global_step} >= stop_at {cfg['stop_at']}: no training", flush=True)
        trainer._load_from_checkpoint(resume)     # the adapter weights, for the final evaluation below
        trainer.state = done_at
    else:
        trainer.train(resume_from_checkpoint=resume)
    wall = time.time() - t0
    step = trainer.state.global_step
    if not (out / f"ckpt_{step:05d}").exists():
        trainer._save_checkpoint(trainer.model, None)
    ev_log = out / "eval_log.jsonl"
    last = json.loads(ev_log.read_text().splitlines()[-1]) if ev_log.exists() and ev_log.read_text().strip() else {}
    final = last if last.get("step") == step else None
    if final is None:
        trainer.evaluate()
        final = json.loads(ev_log.read_text().splitlines()[-1])
    summary = {"steps": step, "stop_at": cfg.get("stop_at"), "resumed_from": resume, "wall_time_s": round(wall, 1),
               "wall_time_h": round(wall / 3600, 2), "latest": (out / "latest").read_text().strip(),
               "final_eval": {k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()},
               "train_log": "train_log.jsonl (tokens = cumulative trained tokens)"}
    write_report(out, cfg, stats, summary)
    print(f"[dpo] done: {summary}", flush=True)
    return trainer


def parse_cfg(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None, help="read only the first N pairs of the data file")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="LR-schedule horizon: set it BEFORE the run starts, never on a resumed run (use --stop-at)")
    ap.add_argument("--stop-at", type=int, default=None,
                    help="end the run at this step on its original schedule (safe on resume; env PALS_DPO_STOP)")
    ap.add_argument("--smoke", action="store_true", help="Qwen3.5-0.8B, 16 pairs, 2 steps, CPU (laptop)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. beta=0.2 lora.r=32")
    args = ap.parse_args(argv)
    cfg = merge(DEFAULTS, yaml.safe_load(Path(args.config).read_text()) if args.config else {})
    limit = args.limit
    if args.smoke:
        cfg = merge(cfg, SMOKE)
        limit = limit or SMOKE_LIMIT
    for kv in args.set:
        k, v = kv.split("=", 1)
        d = cfg
        *path, last = k.split(".")
        for p in path:
            d = d[p]
        d[last] = yaml.safe_load(v)
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    stop = args.stop_at or int(os.environ.get("PALS_DPO_STOP") or 0)
    if stop:
        cfg["stop_at"] = stop
    if 0 < (cfg["max_steps"] or 0) <= 50:   # short runs (preflight) log every step so report.md can project t_step
        cfg["logging_steps"] = 1
    if limit and not args.smoke:     # a small --limit must still leave pairs to train on
        cfg["n_eval"] = min(cfg["n_eval"], max(1, limit // 8))
    out = Path(args.out) if args.out else RESULTS / "info_model" / cfg["name"]
    return cfg, out, limit


def main():
    cfg, out, limit = parse_cfg()
    train(cfg, out, limit)


if __name__ == "__main__":
    main()
