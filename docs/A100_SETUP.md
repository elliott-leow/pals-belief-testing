# A100 setup (Hugging Face backend)

> Google Colab (40/80 GB A100, persistence in a private Hugging Face run repo, 50 GPU-hour budget): see `docs/INFO_MODEL_PIPELINE.md` §9 and
> `scripts/colab/`. This file describes a dedicated box.

The experiments run unchanged on an NVIDIA A100 through `pals.backends.hf.HFLM` (transformers, bf16, SDPA).
`pals.models.load_lm` picks the backend: MLX on macOS when `mlx` imports, HF everywhere else;
`PALS_BACKEND=hf|mlx` overrides. `scripts/run_a100.sh` sets `PALS_BACKEND=hf` itself.

## 1. Environment

- Python 3.12 (the project requires >= 3.12), Linux x86-64, CUDA 12.x driver.
- torch with CUDA 12.x wheels, transformers with Qwen3.5 (`qwen3_5`, `qwen3_5_moe`), OLMo-3 (`olmo3`) and
  Nemotron-H (`nemotron_h`). The backend was developed and parity-tested with **torch 2.14.1 and
  transformers 5.20.2**; pin those unless there is a reason not to.

```bash
git clone <repo> social_acc_test && cd social_acc_test        # or rsync the laptop tree, minus .venv
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128   # cu126 also fine
uv pip install "transformers==5.20.2" accelerate safetensors "huggingface_hub[cli]" \
               numpy scipy pandas pyyaml matplotlib scikit-learn pytest
uv pip install -e . --no-deps
# Fast kernels (strongly recommended; without them transformers falls back to slow reference code):
uv pip install flash-linear-attention causal-conv1d     # Qwen3.5 Gated-DeltaNet layers
uv pip install mamba-ssm                                # Nemotron-H Mamba-2 layers (needs causal-conv1d)
# Optional, plain generation only (qgen, ESConv free-gen, M3c thinking traces):
uv pip install vllm                                     # then PALS_VLLM=1 (see below)
python -c "import torch, transformers; print(torch.cuda.get_device_name(0), transformers.__version__)"
```

Do not install `mlx` / `mlx_lm` there. `pals.models`, `pals.interp` and `pals.mech` import them only if they
are available. Run the CPU tests as a smoke check: `pytest -q --ignore=tests/test_models.py`. They need
mlx for `tests/test_interp.py` (it builds mx arrays), so expect that file to fail at import on Linux. The rest
should pass.

Environment variables read by the HF backend:

| variable | default | meaning |
|---|---|---|
| `PALS_BACKEND` | `mlx` on macOS with mlx, else `hf` | backend used by `load_lm` |
| `PALS_HF_DEVICE` | `cuda` if available else `cpu` | device (`device_map`) |
| `PALS_HF_DTYPE` | `bfloat16` | `bfloat16`, `float16`, `float32` |
| `PALS_HF_ATTN` | `sdpa` | `attn_implementation` (`flash_attention_2` if installed) |
| `PALS_HF_TRUST_REMOTE_CODE` | `0` | set `1` for a checkpoint whose architecture the installed transformers lacks |
| `PALS_VLLM` | `0` | `1` = route hook-free `generate` calls through vLLM |
| `PALS_VLLM_MEM`, `PALS_VLLM_MAX_LEN` | `0.30`, `8192` | vLLM memory fraction / context length |

vLLM shares the GPU with the transformers copy of the model (scoring and hidden states must stay on
transformers because they use forward hooks). That fits for models up to ~9B on an 80 GB card, not for 27B+.
Greedy decoding can differ from transformers' at near-ties. Use one path per model, and record which one.

## 2. Downloads

`scripts/run_a100.sh download` fetches everything below (about 900 GB in bf16; check disk space first and
set `HF_HOME` to a large volume). Gated repos need `hf auth login` first.

| stage | repos | ~size |
|---|---|---|
| §1 precision | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-4B-Base` | 19 + 9 + 9 GB |
| | `allenai/Olmo-3-1025-7B`, `allenai/Olmo-3-7B-Instruct-SFT`, `-DPO`, `allenai/Olmo-3-7B-Instruct` | 4 x 15 GB |
| | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | 8 GB |
| §2 scale | `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.5-35B-A3B` | 54 + 70 GB |
| | `allenai/Olmo-3.1-32B-Instruct-SFT`, `-DPO`, `allenai/Olmo-3.1-32B-Instruct`, `allenai/Olmo-3.1-32B-Think` | 4 x 64 GB |
| | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | 2 x 63 GB |
| judge | `Qwen/Qwen3.5-9B` (default `JUDGE` for the v1 qgen classifier) | (above) |

Repo names follow `docs/BRIEF_phase5_hf_backend.md`. Check each one on the Hub before a long unattended
run (`hf download <repo> --dry-run`). A typo shows up only as a failed `download_<tag>` step in the chain
log.

Result tags: `pals.models.short_name` maps the bf16 repos of the `Qwen`, `allenai` and `nvidia` orgs to
`<name>-bf16`, with any `-BF16` suffix dropped. Examples: `Qwen/Qwen3.5-9B` becomes `Qwen3.5-9B-bf16` and
`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` becomes `NVIDIA-Nemotron-3-Nano-4B-bf16`. Output files therefore sit
next to the laptop's `-4bit` files, e.g. `results/h1/Qwen3.5-9B-bf16.jsonl` beside
`results/h1/Qwen3.5-9B-4bit.jsonl`. MLX repo ids keep their old names.

## 3. Running

```bash
source .venv/bin/activate
mkdir -p logs
DRY=1 scripts/run_a100.sh                          # print the ordered commands
nohup scripts/run_a100.sh > logs/a100_chain.log 2>&1 &   # full chain: §1 precision, then §2 scale
STAGES=precision nohup scripts/run_a100.sh > logs/a100_chain.log 2>&1 &
MODELS="Qwen/Qwen3.5-9B" scripts/run_a100.sh       # one chat model (BASE_MODELS=... for base models)
tail -f logs/a100_chain.log
```

The chain runs the plan's order (A100_PLAN §1–2). Each model gets its own python processes, one model in
memory at a time:

- **Chat models**, in this order:
  1. preflight (the chat template renders with thinking off; CUDA present)
  2. `run_h1 --full --qgen`
  3. v1 classifier (`JUDGE`, default `Qwen/Qwen3.5-9B`), then `analysis_h1`
  4. `run_h3 --full` (240 contexts including `volunteer`), then `analysis_h3`
  5. the H4 transcript stage run (`--format transcript --cells frame=none --no-menu`)
  6. for OLMo-SFT, OLMo-DPO and Qwen3.5-4B only: the frame=none chat run that the laptop's H4 analysis used
- **Base models** (`Olmo-3-1025-7B`, `Qwen3.5-4B-Base`): only the H4 transcript run, with `--kind base`.

The chain resumes on restart. A step that exited 0 writes `logs/a100_done/<step>` and is skipped on the next
start. A step that was killed resumes inside the runner, because every runner skips context ids that are
already in its output file. To redo a step, delete its marker and the output file. Each step logs to
`logs/a100_<step>.log` and the chain summary goes to stdout. A failed step is logged and the chain moves on.
If a model's preflight fails, that model is skipped.

The chain does **not** run three things:

- `analysis_h4`. Its stage table is hard-wired to the `-4bit` tags.
- The cell-by-cell 4-bit vs bf16 comparison that A100_PLAN §1 asks for. No script for it exists yet. Both
  inputs are in the same directories under matching tags.
- The strong-judge recoding (A100_PLAN §2–3).

The judge also differs from the laptop: the laptop's v1 labels came from the 4-bit Qwen3.5-9B. To keep
precision effects separate from judge effects, also label the bf16 qgen files with the laptop's judge, or
compare scores and menus only.

Other runners (I1–I3, M1–M4, ESConv, ratings) take the same `--model <hf repo>` and work on the HF backend
(hooks, float32 head, cached last-token runs and hooked scoring are all implemented). The chain does not
include them because they belong to A100_PLAN §5–6.

Thinking models: OLMo-3.1-32B-Think has no thinking switch in its template. Expect its preflight to refuse,
and run it on purpose (outside the chain) if a thinking-on comparison is wanted. For Nemotron-3.5 Lightning,
check the preflight line. The backend only knows the `enable_thinking` template flag (Qwen3.x, Nemotron-3
Nano).

## 4. Expected runtimes (estimates; no GPU was available when this was written)

Laptop reference (M-series, 4-bit MLX, 9B): `run_h1 --full --qgen` about 20 min, `run_h3 --full` about
15–23 min. The workload is many short sequential forwards: about 300–700-token prompts, 10 candidates, and
101 number candidates per H3 readout. Expected A100 speeds:

- **~7–9B bf16**: about 1.5–3x faster than the laptop. Expect 10–15 min for H1 + qgen, 8–12 min for H3 and
  ~5 min for each H4 run.
- **27–32B dense**: about 2–3x slower than 9B.
- **30–35B-A3B MoE**: in between. Expect the slow end if the Mamba / Gated-DeltaNet fast kernels are missing.

Rough totals:

- §1 (8 models): 4–7 h.
- §2 (8 models): 12–20 h, plus downloads.

The v1 classifier adds ~5 min per model. Without `flash-linear-attention` / `causal-conv1d` / `mamba-ssm`,
Qwen3.5 and Nemotron-H run their reference torch code and can be 3–10x slower. Install the kernels.

## 5. Parity test

`tests/test_backend_parity.py` (marker `backend`, CPU only) compares HFLM with the MLX LM on
`Qwen/Qwen3.5-0.8B` and `mlx-community/Qwen3.5-0.8B-bf16`. It runs on the Mac with both models downloaded:
`pytest -m backend -s tests/test_backend_parity.py`. See the docstring for why the strict comparison runs in
float32 on aligned weights.
