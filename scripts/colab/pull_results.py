#!/usr/bin/env python3
"""Laptop: pull the run's results from the private run repo into this checkout (resumable; only changed files).

    HF_RUN_REPO=<user>/<repo> .venv/bin/python scripts/colab/pull_results.py [--all-ckpts] [--with-merged]

mirror/results/... -> results/...   (results/info_model incl. the newest checkpoint of every run; --all-ckpts: all)
mirror/logs/...    -> logs/colab_run/...   (the laptop's own logs/ are left alone)
state/...          -> logs/colab_run/state/  (ledger, STATUS.md, events.jsonl, ...)
--with-merged      the merged deliverable from HF_REPO (if it was pushed) -> models/merged/info_model
Token: HF_TOKEN or the token of `hf auth login`.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mirror as Mr  # noqa: E402

CK = re.compile(r"^(mirror/.+)/(ckpt_\d+)/[^/]+$")


def target(rel: str) -> Path | None:
    if rel.startswith("mirror/logs/"):
        return ROOT / "logs" / "colab_run" / rel[len("mirror/logs/"):]
    if rel.startswith("mirror/"):
        return ROOT / rel[len("mirror/"):]
    if rel.startswith("state/"):
        return ROOT / "logs" / "colab_run" / rel
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("HF_RUN_REPO"))
    ap.add_argument("--all-ckpts", action="store_true")
    ap.add_argument("--with-merged", action="store_true")
    a = ap.parse_args(argv)
    if not a.repo:
        ap.error("set HF_RUN_REPO or --repo")
    m = Mr.HfMirror(a.repo, os.environ.get("HF_TOKEN"), ROOT / ".hub_pull", create=False)
    files = m.files()
    newest = {}
    for rel in files:
        mm = CK.match(rel)
        if mm and rel.endswith("/_COMPLETE.json"):
            newest[mm.group(1)] = max(newest.get(mm.group(1), ""), mm.group(2))
    want = []
    for rel, size in files.items():
        t = target(rel)
        if t is None:
            continue
        mm = CK.match(rel)
        if mm and not a.all_ckpts and mm.group(2) != newest.get(mm.group(1)):
            continue
        if not t.exists() or t.stat().st_size != size or rel.startswith("state/") or rel.endswith("/latest"):
            want.append(rel)
    stage = ROOT / ".hub_pull" / "files"
    if want:
        m._download(want, stage, "")
        for rel in want:
            t = target(rel)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / rel, t)
    print(f"pulled {len(want)} of {len(files)} files from {a.repo} into {ROOT}")
    if a.with_merged:
        repo = os.environ.get("HF_REPO")
        if not repo:
            print("--with-merged: HF_REPO is not set (the merged model was not pushed): rebuild it with "
                  "`python -m pals.rl_eval merge --arm info_model --base models/merged/dpo_noq --adapter results/info_model/rl_info`")
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(repo, token=os.environ.get("HF_TOKEN"), local_dir=str(ROOT / "models" / "merged" / "info_model"))
            print(f"merged deliverable -> models/merged/info_model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
