# sourced by every job of GPU run 5 (docs/BELIEF_REBUILD.md 22.30). One A100 80 GB; /workspace/pals is the repository.
cd /workspace/pals; source /venv/main/bin/activate; export PYTHONPATH=src HF_HOME=/workspace/.hf_home TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PALS_POOL=${PALS_POOL:-24} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
M7=allenai/Olmo-3-7B-Instruct; M32=allenai/Olmo-3.1-32B-Instruct; Q7=Qwen/Qwen2.5-7B-Instruct; Q32=Qwen/Qwen2.5-32B-Instruct; SIM=Qwen/Qwen2.5-14B-Instruct
X="python scripts/prelim/policy_wm_exp.py"; C="--calib data/belief/v73_tables.json --device cuda --cand-chunk ${CHUNK:-8}"
ST=data/belief/private/v71/stance; RUN=data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t; LOG=/workspace/logs; mkdir -p $LOG
