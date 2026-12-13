# sourced by every job of GPU run 6 (docs/BELIEF_REBUILD.md 22.42-22.44). One 80 GB card (the 32B runs in bf16, as in run 4).
# PALS_ROOT: the run folder holding pals/ (code + data), logs/ and the Hugging Face cache. Default /workspace (a rented card);
# on the ARCH cluster the worker (scripts/run6_jobs/arch/worker.sbatch) sets it, with PALS_VENV and HF_HOME.
export PALS_ROOT=${PALS_ROOT:-/workspace}
cd $PALS_ROOT/pals; source ${PALS_VENV:-/venv/main}/bin/activate; export PYTHONPATH=src HF_HOME=${HF_HOME:-$PALS_ROOT/.hf_home} TOKENIZERS_PARALLELISM=false
M7=allenai/Olmo-3-7B-Instruct; M32=allenai/Olmo-3.1-32B-Instruct; Q7=Qwen/Qwen2.5-7B-Instruct; Q14=Qwen/Qwen2.5-14B-Instruct
X="python scripts/prelim/policy_wm_exp.py"; C="--calib data/belief/v73_tables.json --device ${PALS_DEVICE:-cuda} --cand-chunk 8"
D40=${D40:-data/belief/private/v71/run4/dev40_posts.json}; D55=${D55:-data/belief/private/v71/run4/dev55_posts.json}
export PALS_POOL=${PALS_POOL:-12} OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
NC=${SLURM_CPUS_PER_TASK:-$(nproc)}; TPOOL=${PALS_TRAIN_POOL:-$(( NC > 3 ? NC - 1 : (PALS_POOL > 2 ? PALS_POOL : 2) ))}   # REBUILD 22.52 end: a trainer runs alone in its task, so its pool of exact values uses every core but one (speed only)
# REBUILD 22.52 end: a Slurm job's CPU set can include CPUs that the node isolates for the Weka file-system daemon (ga137: 57-60, each
# ~95% busy). The kernel does not move a process off an isolated CPU, so a process that starts there stays and gets a small share
# (two scoring streams got 6% of a CPU each). Leave those CPUs out of this shell's affinity; children inherit it. Speed only.
_cpus() { local o="" p i; IFS=, read -ra _P <<< "$1"; for p in "${_P[@]}"; do if [[ $p == *-* ]]; then for i in $(seq ${p%-*} ${p#*-}); do o+="$i "; done; elif [ -n "$p" ]; then o+="$p "; fi; done; echo $o; }
if [ -z "${PALS_NO_PIN:-}" ] && command -v taskset >/dev/null 2>&1 && [ -r /sys/devices/system/cpu/isolated ]; then
  _iso=" $(_cpus "$(cat /sys/devices/system/cpu/isolated 2>/dev/null)") "; _keep=""
  for _c in $(_cpus "$(taskset -cp $$ 2>/dev/null | sed 's/.*: *//')"); do [[ $_iso == *" $_c "* ]] || _keep+="${_keep:+,}$_c"; done
  if [ -n "$_keep" ]; then taskset -cp "$_keep" $$ >/dev/null 2>&1 || true; fi
fi
