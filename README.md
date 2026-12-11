# PALS: training an LLM to ask more informative questions on its own beliefs

Research code, design log and results for the IJCAI-27 (AI and Health) submission.

- **Paper writers start here:** [`docs/paper/README.md`](docs/paper/README.md): current draft, pending numbers, where
  every number comes from, wording rules.
- **Design log** (every rule recorded before its result): [`docs/BELIEF_REBUILD.md`](docs/BELIEF_REBUILD.md).
- **Original pre-registration:** [`PLAN.md`](PLAN.md); deviations in [`results/DEVIATIONS.md`](results/DEVIATIONS.md).
- **Code:** `src/pals/` (library), `scripts/prelim/` (experiments), `scripts/run6_jobs/` (current GPU run).
- **Results:** `results/` (numbers only; latest in `results/run6/`).
- **Data:** public development and training tasks on Hugging Face, `elliottleow/information_rl`. Raw posts, tables,
  model conversations and held-out test tasks are kept out of this repository.
