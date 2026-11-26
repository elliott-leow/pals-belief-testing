"""Colab cell loop for scripts/prelim/policy_wm_rescore.py (docs/BELIEF_REBUILD.md 22.9): keeps the notebook busy,
writes the status into the run's release on the private transfer repository and uploads rescore.json as it grows.
GH_PUSH must be in the environment (the author's Colab secret); nothing is written to Drive.

  %run /content/pals/scripts/colab_belief/rescore_watch.py /content/rescore.log /content/pals/<run dir>/<arm>/rescore.json
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("PUSH", HERE / "policy_wm_push.py"); PUSH = importlib.util.module_from_spec(spec); spec.loader.exec_module(PUSH)


def main(log, out, every=120, push_every=900):
    log, out = Path(log), Path(out); rel = PUSH.release(); R = PUSH.R; last_id, last_m, last_t, n = None, 0.0, 0.0, 0
    while True:
        alive = subprocess.run(["pgrep", "-f", "policy_wm_rescore.py"], capture_output=True).returncode == 0
        lines = log.read_text(errors="replace").splitlines() if log.exists() else []; tail = lines[-1][:200] if lines else "no line yet"
        done = any(x.startswith("RESCORE DONE") for x in lines[-3:]); end = done or not alive
        gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
        body = f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | rescore running {alive} | done {done} | gpu {gpu} | {tail}"
        if end and not done:
            body += "\n\n" + "\n".join(lines[-40:])[-2500:]
        try:
            PUSH.api("PATCH", f"https://api.github.com/repos/{R}/releases/{rel['id']}", json.dumps({"body": body}).encode())
            m = out.stat().st_mtime if out.exists() else 0.0
            if m > last_m and (end or time.time() - last_t > push_every):
                name = f"rescore_{PUSH.C.bundle_id()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}{'_final' if done else ''}.json"
                a = PUSH.api("POST", f"https://uploads.github.com/repos/{R}/releases/{rel['id']}/assets?name={name}", out.read_bytes(), "application/json")
                if last_id is not None:
                    PUSH.api("DELETE", f"https://api.github.com/repos/{R}/releases/assets/{last_id}")
                last_id, last_m, last_t = a["id"], m, time.time(); print("pushed", name, flush=True)
        except Exception as e:
            print("error", repr(e)[:300], flush=True)
        if n % 3 == 0 or end:
            print(body[:260], flush=True)
        if end:
            break
        n += 1; time.sleep(every)


if __name__ == "__main__":
    main(*sys.argv[1:3])
