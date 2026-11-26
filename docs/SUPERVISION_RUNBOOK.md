# Supervising the Colab run from the laptop (Claude Code + the private Hugging Face run repo)

The information-gain model chain runs unattended on Colab (`scripts/colab/session.py`, docs/INFO_MODEL_PIPELINE.md §9).
The supervisor is **the Claude Code session on the laptop**. It sees only the run's private Hugging Face repo
(`HF_RUN_REPO`, called `R/` below) and acts only by uploading command files there with `scripts/colab/supervise.py`.
Hub latency is seconds and there is no desktop sync. The driver applies commands at the next step boundary or chain
exit. (An unattended API supervisor, `scripts/colab/supervisor.py`, exists but is off unless `SUPERVISE=1` and is not
part of this setup.) The reward judge runs through Claude Code only; there is no API fallback.

```sh
export HF_RUN_REPO=<user>/pals-info-model-run     # plus HF_TOKEN, or `hf auth login` once
S=".venv/bin/python scripts/colab/supervise.py"
$S status                       # R/state/STATUS.md
$S events --since 30m           # R/state/events.jsonl lines of the last 30 minutes (or 2h, or an ISO UTC time)
$S results                      # the last answers in R/commands/done/
scripts/colab/pull_results.sh   # everything else (results, logs, ledger) into this checkout
```

## 1. What to read

| file | what it is |
|---|---|
| `R/state/STATUS.md` | the driver's summary: headline, the store line (last successful commit, last failure), budget used / left, card, judge, knobs, DPO / RL progress, RL judge time, stage table, notes, last chain lines. While the driver waits for a decision it is replaced by a short "Waiting for a supervisor decision" page. Committed every 5 min and at every step |
| `R/state/events.jsonl` | one JSON line per event (newest last). `kind`: `session_start`, `step_end` (step, rc, hours, remaining_h, stage), `chain_exit` (rc, `exit.kind`, remaining_h, pending, hook_note), `decision_needed` (headline, exit, wait_min), `command` / `command_deferred` (results of your commands), `session_end` (headline, interrupted) |
| `R/commands/done/<nonce>.json` | the result of each command you sent (`ok`, `message`) |
| `R/state/ledger.json` | GPU hours by session and step |
| `R/mirror/logs/info_model_<step>.log` | the log of a step (committed after every step and every 10 min) |
| `R/mirror/results/info_model/judge_log/` | every judge request / response (`<stage>.jsonl`), `health.json` |
| STATUS "RL judge time per step" | median judge time, judge errors and judge input tokens per hour: compare with the plan's usage limits (`/usage` in Claude Code on the laptop) |

## 2. Cadence

Poll every **15 minutes**: `$S status`, then `$S events --since 15m`. Act only on these events:

- `decision_needed`. The driver waits `SUPERVISOR_WAIT_MIN` (20) minutes, polling `commands/` every 30 s, and
  then ends the session. A 15-minute poll answers in time. If you miss the window, the next Run-all resumes.
- `chain_exit` with a non-`done` kind.
- `session_end`.

`step_end` lines are for progress only. Never act on a slow step, a warning line or one noisy metric. The
driver retries transient errors itself. The state files are committed every 5 minutes, so what you read can be up
to ~5 minutes old (STATUS shows its own time).

## 3. Commands

Send them with `$S send ...`. The helper creates a unique nonce (UTC time + random), uploads
`R/commands/<nonce>.json` in one commit, and prints where the answer will appear: `R/commands/done/<nonce>.json`
(also `$S results` and `events.jsonl`). Each command is applied once; a reused nonce is answered "duplicate" and
not applied. These are the files it writes:

```json
{"nonce": "20261102T0815-rlsteps", "cmd": "knob", "name": "RL_STEPS", "value": "220", "reason": "guard fit, 13 h cap"}
{"nonce": "20261102T0816-resume",  "cmd": "resume", "reason": "OOM fixed with smaller micro_tokens"}
{"nonce": "20261102T0817-stop",    "cmd": "stop",   "reason": "user asked to pause"}
{"nonce": "20261102T0818-skiplm",  "cmd": "skip",   "step": "lmeval_base_rl", "reason": "budget"}
```

- **`knob`**: only whitelisted names, validated exactly like `session.py knob` (`colab_lib.validate_knob`). It
  takes effect at the next chain launch, so follow it with `resume` if the driver is waiting. Allowed:
  - Run length:
    - `RL_STEPS` (10–300).
    - `DPO_STEPS` (100–1439, only before DPO starts).
    - `DPO_STOP` (end a started DPO run early on its own LR schedule; not below the current checkpoint).
  - Memory and checkpoints:
    - `RL_SET` keys: `micro_batch`, `micro_tokens`, `gen_tokens`, `gen_batch`, `save_every`,
      `rlvr.max_new_tokens` (the last one only before RL starts).
    - `DPO_SET` keys: `per_device_batch` and `grad_accum` with product 32, `save_every`, `eval_batch`.
    - Both are bounded by the card.
  - Guards: `DPO_BUDGET_H`, `RL_BUDGET_H` (never 0), `MAX_MEM_GB`, `RLVR_BATCH`.
  - Skips: `LMEVAL=0`, `SKIP_ARMS` (only `base_rl`, `base_dpo`, `dpo_all_matched`, `base_rl_clinician`).
  - Judge: `JUDGE`, `PALS_JUDGE_QUANT`, `PALS_JUDGE_TRANSPORT`, `MIN_CONF`. These are refused once RL or any
    scoring has started, and a change re-runs the calibration gate. They are never applied under a running chain:
    at a step boundary they stay in `commands/` until the chain exits. They are listed for completeness only:
    **the supervisor does not change the judge** (§5).
- **`resume`**: a waiting driver relaunches the chain with the knobs set so far. It also clears a
  judge-unavailable record, locally and in the run repo. Without a waiting driver it has no effect; the next Run-all
  resumes anyway, and setup's judge ping clears an old outage record by itself.
- **`stop`**: the chain stops at the next step boundary, or the waiting driver ends the session. State is synced,
  and the runtime is released only if nothing runs.
- **`skip <step>`**: only optional steps (rank > 0): `lmeval_*`, the control arm, `base_rl` / `base_dpo` steps,
  the H3 battery of the core arms (`h3_*`, `h3a_*`), and the `base_rl_clinician` steps. `gen_X` also skips
  `score_X`, and `h3_X` also skips `h3a_X`. The step is recorded as
  done with no outputs, and the summary shows it as "not run". Mandatory steps are refused: gates, DPO / RL
  training, merges, the info_model / dpo_noq / base_sft evaluation and the analysis.

## 4. Decision table

| what you see | meaning | allowed response |
|---|---|---|
| `step_end`, rc 0 | normal progress | nothing |
| headline `chain running`, no new events for > 2 h during DPO / RL | normal: a checkpoint lands every ~1 h (DPO) / ~0.5 h (RL) | check `train_log.jsonl` in the mirror; nothing unless STATUS shows a store / sync warning |
| `chain_exit` `dpo_budget` / `rl_budget` | the guard printed a fitting step count; the driver already set `DPO_STEPS` / `RL_STEPS` and relaunched | nothing (check the value in `knobs.json`) |
| `chain_exit` `rl_mem` / `dpo_mem` / `oom` | the driver walked the memory ladder and relaunched; `decision_needed` only when the ladder is exhausted | if exhausted: `RL_SET micro_batch=8` or `micro_tokens=4096`, or `DPO_SET per_device_batch=1 grad_accum=32`, then `resume`; if that fails too, escalate |
| `chain_exit` `network` | retried twice by the driver | if `decision_needed` follows: `resume` once; a second time, escalate |
| `decision_needed`, `judge_unavailable` | the Claude judge was unreachable for > 10 min (token expired, plan limit, outage); the chain stopped at a step boundary | check `judge_log/health.json` (`last_error`); if it is a rate / plan limit, wait for the window to reset and `resume` (there is no API fallback to switch to); an auth error (token) needs the user (§6) |
| `decision_needed`, `judge_errors` | the judge returned invalid answers on two consecutive RL steps | read the last responses in `judge_log/<stage>.jsonl`; escalate (do not change the judge) |
| headline `RL BASE MISMATCH` | RL checkpoints exist on a different DPO adapter than the restored one | escalate (restoring the right DPO checkpoint is a manual operation on the run repo) |
| `decision_needed`, `dpo_horizon` | someone set `DPO_STEPS` on a started DPO run | `knob DPO_STEPS` back to the recorded value (`config.yaml` max_steps) or use `DPO_STOP`, then `resume` |
| `decision_needed`, `unknown` | a traceback the driver cannot classify | read the step log; a transient-looking error (CUDA launch failure, killed process): `resume` once; a bug in the project's code (KeyError, AttributeError, assertion): `stop` and escalate with file, line and the error |
| hook `stop` (`budget` / `session cap` / `VM age`) | not enough budget for the next save point, or the VM is near Colab's 24 h limit | nothing: the next Run-all resumes; at < ~16 h left consider `LMEVAL=0` and `SKIP_ARMS=base_rl base_dpo` (the documented skip order) |
| headline `judge gate failed` | calibration of the Claude judge below the thresholds (evidence ≥ 0.80, precision ≥ 0.75) | escalate: the reward judge is a user decision |
| STATUS `WARNING: store sync errors` / store line `LAST COMMIT FAILED` | results / checkpoints are not reaching the run repo (token scope, Hub quota, outage) | escalate to the user (check the token's write scope and the account's private storage); if checkpoints stop reaching the repo for > 2 intervals the watchdog stops the chain itself |
| `session_end`, headline `budget exhausted` or `every step done` | the run is over | report to the user with `SUMMARY.md` |
| `session_end`, any other headline | the session ended (24 h, a stop, an unanswered decision) | tell the user to Run-all again, if budget is left |

## 5. What the supervisor must never do

- Change a reward, the informed-reward values, a dataset or manifest, an evaluation set, the system prompts of
  the evaluation, or the analysis.
- Change the judge (model, transport, quantisation, `MIN_CONF`) or its prompts, or edit the calibration files.
- Change training configuration beyond the knob whitelist: lr, KL, β, LoRA shapes, group size, prompts per step,
  RLVR share, max_length.
- Delete or edit files in `R/mirror/` (checkpoints, markers, logs) or `R/state/` (ledger, state.json, LOCK.json); upload anything except command files.
- Set a guard to 0, skip a mandatory step, or lower `RL_STEPS` / `DPO_STOP` below what the budget forces.
- Start a second session on the same run repo, or write commands for a session it has not read the
  STATUS of.

## 6. Escalate to the user (and stop if the run would continue wrongly)

- Any judge problem other than a waiting-out rate limit: auth / token expiry (`claude setup-token` again on the
  laptop and update the Colab secret), plan limits that will not reset within the budget, a failed gate, judge
  errors.
- RL base mismatch, a memory ladder that is exhausted, the same failure three times, a traceback in the
  project's code.
- Hub storage quota / commit errors, a budget that will not cover the core evaluation (info_model, dpo_noq, base_sft).
- Anything that would need a change on the §5 list.
