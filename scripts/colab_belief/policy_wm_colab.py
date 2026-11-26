"""Driver for the section-22 GPU run on Colab (docs/COLAB_HANDOFF.md). Colab is compute only: no Google Drive and no
cloud storage. In: the bundle uploaded from the laptop. Out: browser downloads that land in the laptop's Downloads.

In the Colab notebook, after the first cell has unpacked the bundle into /content/pals:
  %run /content/pals/scripts/colab_belief/policy_wm_colab.py setup      # GPU, hashes, snapshot, packages, model, tests, smoke
  %run /content/pals/scripts/colab_belief/policy_wm_colab.py start      # the run, in the background
  %run /content/pals/scripts/colab_belief/policy_wm_colab.py watch      # progress; downloads a snapshot after every step
  %run /content/pals/scripts/colab_belief/policy_wm_colab.py snapshot   # download a snapshot now
On the laptop:
  python scripts/colab_belief/policy_wm_colab.py unpack ~/Downloads/policy_wm_results_*.tar.gz

A snapshot holds every finished step, so a new session continues from it: upload it together with the bundle. Of the
step in progress, the base read-out keeps the worlds already read and a training arm keeps its last finished pass.
Keep one cell executing at all times (the watch cell): Colab reclaims a runtime whose notebook runs nothing, even while
the background run is busy. With PWM_NO_BROWSER_DL=1 in the environment nothing is sent to the browser; the files then
leave through scripts/colab_belief/policy_wm_push.py (docs/COLAB_HANDOFF.md, route B).
"""
import hashlib
import io
import os
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

P = Path(__file__).resolve().parents[2]            # /content/pals on Colab, the repository on the laptop
MANIFEST = P / "POLICY_WM_BUNDLE.json"
LOG = P / "policy_wm_run.log"
MODELS = Path("/content/models"); OUT = Path("/content/out"); UPLOADS = Path("/content")
RUN_REL = "data/belief/private/v71/exp_policy_wm"
GPU_OK = ("A100", "H100")
PROGRESS = r"^ep \d+/|read-out \d+/|^RESULT|^CURVE|^continuing|^keeping|^NOT RUN|policy scored|read-out:|letters and text both fail|Traceback|Error|^START|^EXIT"


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def manifest():
    return json.loads(MANIFEST.read_text())


def bundle_id():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()[:12]


def run_dir():
    return P / RUN_REL / manifest()["model"].split("/")[-1]


def verify():
    """Files of the bundle whose hash differs from the manifest (or that are missing)."""
    return [f for f, h in manifest()["files"].items() if not (P / f).exists() or hashlib.sha256((P / f).read_bytes()).hexdigest() != h]


def done_steps():
    """Finished steps, by the files the run writes when a step ends."""
    d = run_dir(); names = ("facts.json", "*/preview.json", "*/base.json", "*/*/result.json", "*/report.txt")
    return sorted(str(p.relative_to(d)) for n in names for p in d.glob(n) if "_limit" not in str(p))


def running():
    return sh(["pgrep", "-f", "policy_wm_gpu.sh"]).returncode == 0


def last_exit():
    """Exit code of the latest start in the log, or None while it has not ended (or never started)."""
    if not LOG.exists():
        return None
    tail = LOG.read_text(errors="replace").rsplit("\nSTART ", 1)[-1]; m = re.findall(r"^EXIT (\d+)", tail, re.M)
    return int(m[-1]) if m else None


def pack(kind):
    """kind: snapshot | results. One archive of every output so far, the log and a list of hashes; returns its path."""
    d = run_dir(); files = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix != ".tmp" and (kind == "results" or p.name != "weights.pt"))
    files += [LOG] if LOG.exists() else []          # a snapshot leaves out finished arms' weights (large); a running arm's checkpoint is kept, to continue it
    data = {str(p.relative_to(P)): p.read_bytes() for p in files}; steps = done_steps()
    meta = {"kind": kind, "bundle_id": bundle_id(), "created_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), "done": steps,
            "exit": last_exit(), "files": {f: hashlib.sha256(b).hexdigest() for f, b in data.items()}}
    data["SNAPSHOT.json"] = json.dumps(meta, indent=1).encode(); OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"policy_wm_{kind}_{meta['bundle_id']}_{len(steps):02d}steps_{meta['created_utc']}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, b in sorted(data.items()):
            ti = tarfile.TarInfo(name); ti.size = len(b); ti.mtime = int(time.time()); ti.mode = 0o644; tar.addfile(ti, io.BytesIO(b))
    return path


def read_meta(path):
    with tarfile.open(path) as tar:
        return json.loads(tar.extractfile("SNAPSHOT.json").read())


def restore(folder=UPLOADS):
    """Unpack the newest uploaded snapshot of this bundle, if any. Returns its name or None."""
    cands = []
    for f in sorted(Path(folder).glob("policy_wm_*steps_*.tar.gz")):
        m = read_meta(f)
        if m["bundle_id"] != bundle_id():
            sys.exit(f"STOP: {f.name} was made with another bundle ({m['bundle_id']}, this one is {bundle_id()}). Remove it and report.")
        cands.append((m["created_utc"], f))
    if not cands:
        return None
    f = max(cands)[1]
    with tarfile.open(f) as tar:
        tar.extractall(P, filter="data")
    return f.name


def download(path):
    if os.environ.get("PWM_NO_BROWSER_DL"):       # files leave through policy_wm_push.py instead (a browser that cannot download)
        print("packed (no browser download):", Path(path).name, flush=True); return
    from google.colab import files               # works only inside the notebook kernel (%run), not in a subprocess
    files.download(str(path)); print("DOWNLOADED to the laptop's Downloads folder:", Path(path).name, flush=True)


def step(title, cmd, tail=3, beat=60, **kw):
    """One setup command; prints a line every minute while it runs and stops the cell with its last lines if it fails."""
    t0 = time.time(); print(f"--- {title} ...", flush=True); OUT.mkdir(parents=True, exist_ok=True); log = OUT / "setup_step.log"
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=f, stderr=subprocess.STDOUT, **kw)
        while True:
            try:
                rc = p.wait(timeout=beat); break
            except subprocess.TimeoutExpired:
                last = (log.read_text(errors="replace").strip().splitlines() or [""])[-1]
                print(f"    still working, {(time.time() - t0) / 60:.0f} min | {last[-160:]}", flush=True)
    out = log.read_text(errors="replace").strip().splitlines()
    print("\n".join(x[-300:] for x in out[-tail:])); print(f"    {'ok' if rc == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
    if rc != 0:
        print("\n".join(x[-300:] for x in out[-40:])); sys.exit(f"SETUP STOPPED at: {title}. Do not change anything; report these lines.")


def setup():
    m = manifest(); gpu = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout.strip(); print("GPU:", gpu or "none")
    if not any(g in gpu for g in GPU_OK):
        sys.exit(f"STOP: the runtime must be one of {GPU_OK}. Runtime > Change runtime type, then start again from the first cell.")
    bad = verify()
    if bad:
        sys.exit(f"STOP: the bundle is damaged or changed ({len(bad)} files differ, first: {bad[0]}). Upload it again; if it repeats, report.")
    print(f"bundle {bundle_id()} verified: {len(m['files'])} files, created {m['created_utc']}")
    snap = restore(); print("snapshot restored:" if snap else "no snapshot uploaded: this is a new run", snap or "")
    step("packages (about 5 minutes)", "pip -q install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128 || "
         "pip -q install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126; "
         f"pip -q install -r {P}/scripts/colab_belief/requirements.txt && "
         "pip -q uninstall -y torchao; "          # Colab ships a torchao that this peft refuses to load next to; it is not used here
         
         "python -c \"import torch, transformers, peft; assert torch.cuda.is_available(); "
         "print('torch', torch.__version__, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)\"")
    model = MODELS / m["model"].split("/")[-1]
    step(f"model {m['model']} at {m['model_revision'][:10]} (about 15 GB)", ["python", "-c",
         f"from huggingface_hub import snapshot_download; print(snapshot_download('{m['model']}', revision='{m['model_revision']}', local_dir='{model}'))"])
    step("tests", "PYTHONPATH=src python -m pytest -q tests/test_belief_readout.py tests/test_policy_wm_colab.py tests/test_policy_wm_dep.py -x", cwd=P)      # no pipe: the exit code must be pytest's
    ro = m.get("readout", "text"); lim = run_dir() / f"v71_{ro}_limit3"; exp = f"PYTHONPATH=src python scripts/prelim/policy_wm_exp.py {{}} --model {model} --device cuda --cand-chunk 8 --limit 3 --readout {ro}"
    arm0 = (m.get("arms") or "dpo_W_anchor").split()[0]      # the smoke test trains the run's first arm
    if not (lim / arm0 / "result.json").exists():      # the whole path once on the real model: read-out, training step, scoring
        opts = (f" --eval-chunk {m['eval_chunk']}" if m.get("eval_chunk") else "") + f" --accum {m.get('accum', 4)}"      # the real run's settings, so a memory fault shows here
        step("smoke: base read-out on 6 worlds", exp.format("base") + (f" --eval-chunk {m['eval_chunk']}" if m.get("eval_chunk") else ""), cwd=P)
        step("smoke: one training arm on 3 worlds", exp.format(f"train --arm {arm0} --passes 2 --no-facts") + opts, cwd=P)
    print(f"\nSETUP DONE. Finished steps so far: {done_steps() or 'none'}\nNext cell: start", flush=True)


def start():
    m = manifest(); model = MODELS / m["model"].split("/")[-1]
    if running():
        print("already running; next cell: watch"); return
    if last_exit() == 0 and (run_dir() / "policy_wm_results.done").exists():
        print("the run already finished; next cell: watch (it downloads the results)"); return
    with open(LOG, "a") as f:
        f.write(f"\nSTART {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} bundle {bundle_id()}\n")
    done = run_dir() / "policy_wm_results.done"
    env = " ".join(f'{k}="{m[v]}"' for k, v in (("READOUT", "readout"), ("ARMS", "arms"), ("ARM_PASSES", "arm_passes"), ("ACCUM", "accum"), ("EVAL_CHUNK", "eval_chunk"), ("GAMMA", "gamma")) if m.get(v))
    subprocess.Popen(f"nohup bash -c '{env} bash scripts/prelim/policy_wm_gpu.sh {model} {m['passes']}; rc=$?; [ $rc = 0 ] && touch {done}; echo EXIT $rc' "
                     f">> {LOG} 2>&1 &", shell=True, cwd=P, start_new_session=True)     # its own session: stopping a cell does not reach it
    time.sleep(5); print("started" if running() else "NOT RUNNING: see the log below\n" + LOG.read_text()[-2000:], "\nNext cell: watch", flush=True)


def progress():
    lines = [x for x in LOG.read_text(errors="replace").rsplit("\nSTART ", 1)[-1].splitlines() if re.search(PROGRESS, x)] if LOG.exists() else []
    return (lines[-1][:200] if lines else "no progress line yet")


def estimate():
    """Hours for the base read-out, from the preview's seconds per world."""
    pv = sorted(p for p in run_dir().glob("*/preview.json") if "_limit" not in str(p))
    if not pv:
        return ""
    n = sum(1 for f in ("v7_train.jsonl", "v7_val.jsonl") for _ in open(P / "data/belief/private/v71/exp_build" / f))
    return f" | base read-out estimate {json.load(open(pv[0]))['secs_per_world'] * n / 3600:.1f} h for {n} worlds"


def watch(every=300, part_every=2700):
    """Prints one line every 5 minutes. Downloads a snapshot when a step finishes, and every 45 minutes while the base
    read-out advances. Stopping this cell does not stop the run."""
    seen = set(done_steps()); last_dl = time.time(); part_m = 0.0
    if not running() and last_exit() is None:
        print("the run is not started: run the start cell first"); return
    while running():
        steps = set(done_steps()); part = list(run_dir().glob("*/readout_base.part.json")); pm = max((p.stat().st_mtime for p in part), default=0.0)
        print(time.strftime("%H:%M:%S UTC", time.gmtime()), f"| {len(steps)} steps done | {progress()}{estimate() if len(steps) < 3 else ''}", flush=True)
        if steps - seen or (pm > part_m and time.time() - last_dl > part_every):
            print("finished:", sorted(steps - seen) or "base read-out in progress"); download(pack("snapshot")); seen, last_dl, part_m = steps, time.time(), pm
        time.sleep(every)
    rc = last_exit()
    if rc == 0:
        rep = sorted(run_dir().glob("*/report.txt")); print("\n".join(p.read_text() for p in rep)); download(pack("results"))
        print("RUN FINISHED. The results file is in the laptop's Downloads folder. Nothing else is needed from Colab.", flush=True)
    else:
        print(LOG.read_text(errors="replace")[-3000:]); download(pack("snapshot"))
        print(f"RUN STOPPED WITH AN ERROR (exit {rc}). A snapshot was downloaded. Do not change anything; report the lines above.", flush=True)


def unpack(paths):
    """Laptop: check each downloaded archive against its hashes and unpack it under private/v71/gpu_results/<name>/."""
    local = P / "data/belief/private/colab_bundle/policy_wm_bundle.tar.gz"; lid = None
    if local.exists():
        with tarfile.open(local) as tar:
            lid = hashlib.sha256(tar.extractfile("pals/POLICY_WM_BUNDLE.json").read()).hexdigest()[:12]
    for path in map(Path, paths):
        m = read_meta(path); dest = P / "data/belief/private/v71/gpu_results" / path.name.replace(".tar.gz", ""); dest.mkdir(parents=True, exist_ok=True)
        if path.resolve().parent != dest.parent:
            shutil.copy2(path, dest.parent / path.name)                          # the download itself is kept next to its contents
        with tarfile.open(path) as tar:
            tar.extractall(dest, filter="data")
        bad = [f for f, h in m["files"].items() if hashlib.sha256((dest / f).read_bytes()).hexdigest() != h]
        print(f"{path.name}: {m['kind']}, {len(m['files'])} files, {len(bad)} hash mismatches, steps done {len(m['done'])}, exit {m['exit']}, "
              f"bundle {m['bundle_id']} ({'the current local bundle' if m['bundle_id'] == lid else 'NOT the current local bundle ' + str(lid)})\n  -> {dest}")
        for rep in sorted(dest.glob(f"{RUN_REL}/*/*/report.txt")):
            print(rep.read_text())
        if bad:
            sys.exit(f"damaged download: {bad[:3]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "unpack":
        unpack(sys.argv[2:])
    elif cmd == "snapshot":
        download(pack("snapshot"))
    elif cmd in ("setup", "start", "watch"):
        {"setup": setup, "start": start, "watch": watch}[cmd]()
    else:
        sys.exit(__doc__)
