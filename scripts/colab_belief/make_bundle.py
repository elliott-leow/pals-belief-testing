"""Laptop: build the one file uploaded to Colab (code at a commit + the private belief data + a manifest).

Usage: python scripts/colab_belief/make_bundle.py [--config scripts/colab_belief/run_config_v7.json]
Writes data/belief/private/colab_bundle/belief_bundle_<commit>.tar.gz (that folder is git-ignored, like the rest of
private/). The code comes from `git archive HEAD`, so uncommitted changes to the listed paths are refused. No cloud
storage is involved: the file is uploaded through the notebook's upload button and results come back as downloads.
--config picks the run settings (default: run_config.json, v5.1). It must be a committed file under
scripts/colab_belief; its contents go into the bundle as RUN_CONFIG.json, which the notebook reads first.
"""
import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "allenai/Olmo-3-7B-Instruct"
MODEL_REVISION = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"       # the snapshot whose config and tokenizer were tested
CODE = ["src/pals/__init__.py", "src/pals/belief_rl.py", "src/pals/belief_world.py", "src/pals/belief_world5.py",
        "src/pals/belief_render.py", "src/pals/belief_world7.py", "src/pals/belief_rl7.py", "scripts/prelim/belief_rl_train.py", "scripts/prelim/belief_train_small.py",
        "scripts/prelim/belief_gates5_1.py", "scripts/colab_belief", "tests/test_belief_world.py", "tests/test_belief_world5.py", "tests/test_belief_world7.py",
        "tests/test_belief_rl.py", "tests/test_belief_rl_olmo.py", "tests/test_belief_rl_resume.py", "tests/test_belief_rl7.py",
        "data/belief/openings_index.json", "data/belief/novelty_v5_1.json", "data/belief/FREEZE_v5_1.sha256",
        "docs/BELIEF_GPU_RUNBOOK.md", "docs/BELIEF_EVAL_PROTOCOL.md"]
PRIVATE = ROOT / "data/belief/private"
PRIVATE_KEEP = ["author_salt.txt", "build5", "build7", "llm_check.json", "openings.json"]   # not the laptop rehearsal runs or v52 sweep
DEFAULT_CONFIG = "scripts/colab_belief/run_config.json"


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True).stdout


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=DEFAULT_CONFIG, help="run settings file (committed, in scripts/colab_belief)")
    a = ap.parse_args(); p = Path(a.config)                                           # absolute, or relative to the repo
    cfg = (p.resolve().relative_to(ROOT) if p.is_absolute() and p.resolve().is_relative_to(ROOT) else p).as_posix()
    if subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *CODE]).returncode != 0:
        sys.exit("uncommitted changes in the bundled code paths: commit first, so the bundle matches a commit")
    commit = git("rev-parse", "HEAD").decode().strip()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", "HEAD", "--", *CODE))) as src:
        for m in src.getmembers():
            if m.isfile():
                files[m.name] = src.extractfile(m).read()
    if cfg not in files:
        sys.exit(f"--config {a.config}: not a committed file under scripts/colab_belief")
    files["RUN_CONFIG.json"] = files[cfg]; json.loads(files[cfg])                  # the notebook reads this one
    for p in sorted(PRIVATE.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and p.relative_to(PRIVATE).parts[0] in PRIVATE_KEEP and not p.name.startswith("."):
            files[rel] = p.read_bytes()
    manifest = {"commit": commit, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL,
                "model_revision": MODEL_REVISION, "run_config": cfg, "files": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}}
    files["BUNDLE.json"] = json.dumps(manifest, indent=1).encode()
    out = PRIVATE / "colab_bundle"; out.mkdir(exist_ok=True); path = out / f"belief_bundle_{commit[:10]}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in sorted(files.items()):
            ti = tarfile.TarInfo(f"pals/{name}"); ti.size = len(data); ti.mtime = int(time.time()); ti.mode = 0o644
            tar.addfile(ti, io.BytesIO(data))
    print(f"{path}  ({path.stat().st_size / 2**20:.1f} MB, {len(files)} files, commit {commit[:10]}, config {cfg})")


if __name__ == "__main__":
    main()
