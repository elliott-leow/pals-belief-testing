# sourced by every job on the GPU machine
cd /workspace/pals; source /venv/main/bin/activate; export PYTHONPATH=src HF_HOME=/workspace/.hf_home TOKENIZERS_PARALLELISM=false
M7=allenai/Olmo-3-7B-Instruct; M32=allenai/Olmo-3.1-32B-Instruct
X="python scripts/prelim/policy_wm_exp.py"; C="--calib data/belief/v73_tables.json --device cuda --cand-chunk 8"
export PALS_POOL=12
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
