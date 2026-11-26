"""Colab -> laptop without a browser download and without Drive (docs/COLAB_HANDOFF.md, route B): pushes the run's status
and snapshots to release assets of a private GitHub repository. Runs on Colab beside the run, in its own session:

  from google.colab import userdata; import os, subprocess
  subprocess.Popen('nohup python /content/pals/scripts/colab_belief/policy_wm_push.py >> /content/push.log 2>&1 &', shell=True,
                   env=dict(os.environ, GH_PUSH=userdata.get('GH_PUSH')), start_new_session=True)

GH_PUSH is a fine-grained token with contents:write on the transfer repository only; the author stores it as a Colab
secret. It is read from the environment and never written anywhere. PWM_REPO names the repository (owner/name).
Every 2 minutes: the release body becomes one status line (time, running, exit code, GPU, finished steps, last log
line). A snapshot is pushed when a step finishes, when the arm in progress saves a checkpoint (end of a pass), and
every 45 minutes of the base read-out; older snapshots with the same number of finished steps are deleted, so the
release holds one snapshot per finished step plus the newest one in progress. When the run ends, the results archive
(or, after an error, a snapshot and the log's tail) is pushed and the uploader exits.
"""
import importlib.util
import json
import os
import time
import urllib.request
from pathlib import Path

T = os.environ["GH_PUSH"]; R = os.environ.get("PWM_REPO", "elliott-leow/pals-colab-transfer")
spec = importlib.util.spec_from_file_location("C", Path(__file__).with_name("policy_wm_colab.py")); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)


def api(method, url, data=None, ctype="application/json"):
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": "Bearer " + T, "Accept": "application/vnd.github+json", "Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read() or b"{}")


def release():
    tag = "run-" + C.bundle_id()
    try:
        return api("GET", f"https://api.github.com/repos/{R}/releases/tags/{tag}")
    except Exception:
        return api("POST", f"https://api.github.com/repos/{R}/releases", json.dumps({"tag_name": tag, "target_commitish": "master", "name": tag, "body": "starting"}).encode())


def push(rel, kind, mine):
    """Upload one archive; then delete this uploader's earlier snapshots with the same number of finished steps."""
    p = C.pack(kind); a = api("POST", f"https://uploads.github.com/repos/{R}/releases/{rel['id']}/assets?name={p.name}", p.read_bytes(), "application/gzip")
    print("pushed", p.name, flush=True); n = len(C.done_steps())
    for old_id, old_n in list(mine):
        if old_n == n and kind == "snapshot":
            try:
                api("DELETE", f"https://api.github.com/repos/{R}/releases/assets/{old_id}"); mine.remove((old_id, old_n))
            except Exception as e:
                print("could not delete an old snapshot", repr(e)[:200], flush=True)
    mine.append((a["id"], n)); p.unlink(missing_ok=True)


def main(every=120, part_every=2700):
    rel = release(); print("release", rel["id"], flush=True); seen, last, pm0, ck0, mine = None, time.time(), 0.0, 0.0, []
    while True:
        try:
            run = C.running(); rc = C.last_exit(); steps = set(C.done_steps())
            pm = max((x.stat().st_mtime for x in C.run_dir().glob("*/readout_base.part.json")), default=0.0)
            ck = max((x.stat().st_mtime for x in C.run_dir().glob("*/*/ckpt/state.json")), default=0.0)
            gpu = os.popen("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader").read().strip()
            body = f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())} | running {run} | exit {rc} | gpu {gpu} | {len(steps)} steps: {sorted(steps)} | {C.progress()}"
            if rc not in (None, 0):
                body += "\n\n" + C.LOG.read_text(errors="replace")[-2500:]
            api("PATCH", f"https://api.github.com/repos/{R}/releases/{rel['id']}", json.dumps({"body": body}).encode())
            if rc is not None and not run:
                push(rel, "results" if rc == 0 else "snapshot", mine); break
            if seen is None or steps - seen or ck > ck0 or (pm > pm0 and time.time() - last > part_every):
                push(rel, "snapshot", mine); seen, last, pm0, ck0 = steps, time.time(), pm, ck
        except Exception as e:
            print("error", repr(e)[:300], flush=True)
        time.sleep(every)


if __name__ == "__main__":
    main()
