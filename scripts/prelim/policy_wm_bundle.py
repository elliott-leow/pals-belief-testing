"""Bundle for the section-22 GPU run (docs/BELIEF_REBUILD.md 22.2): code from the working tree and the train and
validation worlds only (no test file, no held-out subreddit), with a hash of every file.

Usage: python scripts/prelim/policy_wm_bundle.py
Writes data/belief/private/colab_bundle/policy_wm_bundle.tar.gz (git-ignored). How it is run on Colab, with no Google
Drive: docs/COLAB_HANDOFF.md (driver: scripts/colab_belief/policy_wm_colab.py).
"""
import hashlib
import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELD_OUT_SUBS = ("healthanxiety", "schizophrenia")   # as pals.belief_world7.HELD_OUT_SUBS
MODEL = "allenai/Olmo-3-7B-Instruct"
MODEL_REVISION = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"       # as scripts/colab_belief/make_bundle.py: the tested snapshot
READOUT = "letters"                                               # docs/BELIEF_REBUILD.md 22.4
PASSES = 6                                                        # default for arms not named in ARM_PASSES
# The third run (docs/BELIEF_REBUILD.md 22.13), in order of priority: the arms choose by d in training, pass choice and scoring.
ARMS = "dpo_d_anchor topgen_d_anchor top_d_anchor"
ARM_PASSES = "dpo_d_anchor:6 topgen_d_anchor:6 top_d_anchor:6"   # upper limits; training ends when the select worlds stop improving (--patience 2)
# Outputs of the second run that do not depend on the arm (same model revision, read-out, gamma and worlds), so the GPU does not
# compute them again: the fact check, the base read-out and tau_ref, the untrained policy's values, the base world-model measures.
CARRY_FROM = "data/belief/private/v71/gpu_results/policy_wm_results_0cf4e8d94a4b_04steps_20261116T104506Z/data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct"
CARRY_TO = "data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct"
CARRY = ("facts.json", "v71_letters/base.json", "v71_letters/readout_base.json", "v71_letters/ref_rows.json", "v71_letters/wm_base.json", "v71_letters/root_q.json")
ACCUM, EVAL_CHUNK, GAMMA = 2, 32, 4.0                             # optimiser step every 2 episodes (22.2: 4); gamma carried from the first run (22.4)
FILES = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src/pals").glob("belief_*.py")) + [
    "src/pals/__init__.py", "scripts/prelim/policy_wm_exp.py", "scripts/prelim/policy_wm_dep.py", "scripts/prelim/policy_wm_gpu.sh", "scripts/prelim/simple_worlds.py",
    "scripts/colab_belief/requirements.txt", "scripts/colab_belief/policy_wm_colab.py", "scripts/colab_belief/policy_wm_push.py", "tests/test_belief_readout.py",
    "tests/test_policy_wm_colab.py", "tests/test_policy_wm_dep.py", "data/belief/v71_dev_posts.json", "data/belief/v71_dev_posts2.json", "data/belief/private/v71/exp_build/root_q.json",
    "data/belief/private/v71/exp_build/v7_train.jsonl", "data/belief/private/v71/exp_build/v7_val.jsonl",
    "data/belief/private/v71/simple_build/train.jsonl", "data/belief/private/v71/simple_build/dev.jsonl", "data/belief/private/v71/simple_build/dev_newdomain.jsonl"]


def main():
    data = {f: (ROOT / f).read_bytes() for f in FILES}
    for f in FILES:                               # the held-out subreddits do not leave the laptop (load_split drops them anyway)
        if f.endswith(("v7_train.jsonl", "v7_val.jsonl")):
            data[f] = b"".join(l for l in data[f].splitlines(keepends=True) if json.loads(l)["sub"] not in HELD_OUT_SUBS)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True).stdout.decode().strip()
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_head": head, "note": "working-tree files; see the hashes",
           "model": MODEL, "model_revision": MODEL_REVISION, "passes": PASSES, "readout": READOUT, "arms": ARMS, "arm_passes": ARM_PASSES,
           "accum": ACCUM, "eval_chunk": EVAL_CHUNK, "gamma": GAMMA,
           "files": {f: hashlib.sha256(b).hexdigest() for f, b in data.items()}}
    carried = {f"{CARRY_TO}/{f}": (ROOT / CARRY_FROM / f).read_bytes() for f in CARRY}      # not in "files": the run may add to them
    assert json.loads(carried[f"{CARRY_TO}/v71_letters/base.json"])["gamma"] == GAMMA and MODEL.split("/")[-1] in CARRY_TO
    man["carried"] = {"from": CARRY_FROM, "files": {f: hashlib.sha256(b).hexdigest() for f, b in carried.items()}}; data.update(carried)
    data["POLICY_WM_BUNDLE.json"] = json.dumps(man, indent=1).encode()
    out = ROOT / "data/belief/private/colab_bundle"; out.mkdir(exist_ok=True); path = out / "policy_wm_bundle.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, b in sorted(data.items()):
            ti = tarfile.TarInfo(f"pals/{name}"); ti.size = len(b); ti.mtime = int(time.time()); ti.mode = 0o644; tar.addfile(ti, io.BytesIO(b))
    print(path, f"{path.stat().st_size / 1e6:.1f} MB", len(data), "files")


if __name__ == "__main__":
    main()
