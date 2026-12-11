# Limits of GPU run 6 on the ARCH Skipjack cluster, read by every worker at start (scripts/run6_jobs/arch/worker.sbatch).
# The author may lower any of them at any time by editing the copy in <run folder>/state/limits.sh; Claude does not raise them.
# 2026-12-11 (REBUILD 22.52): the author cut the run to Olmo 3 7B only (a100 is billed per CPU core on this account) and asked
# that it stop when done: one lane, END_WHEN_IDLE=1, a 70 card-hour cap and a deadline as backstops.
BUDGET_CARD_HOURS=70      # no task starts once all workers together have held cards this long (Olmo 7B queue: estimated 37 card-hours with the smoke tests, plus overruns; 1.5 used before)
DEADLINE=2026-12-14       # (UTC) after this date no worker starts a task or submits another worker
END_WHEN_IDLE=1           # 1: a worker that finds the queue done (or stuck) with nothing running cancels its successor and writes state/STOP
DISK_CAP_GB=90            # GiB (= 96.6 GB): the run folder is kept below this (the author's cap is 100 GB); weights are deleted after each task
STALE_MINUTES=15          # a running task whose worker has not written its heartbeat for this long is put back in the queue
IDLE_MINUTES=3            # a worker waits this long for blocked tasks (dependencies, disk, a model in use) before leaving (an idle card is billed)
SLEEP_HOURS=2             # (END_WHEN_IDLE=0 only) the first worker, with nothing to do, comes back after this long, doubling to 8 h while idle
MIN_GPU_MIB=79000         # an 80 GB A100; on a smaller card a worker leaves without running anything
LANES="pals-w1"           # at most this many workers at once (one card each). Two tasks of one LLM never run together, so the Olmo 7B tasks run one after another anyway
