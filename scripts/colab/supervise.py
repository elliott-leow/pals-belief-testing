#!/usr/bin/env python3
"""Laptop supervisor helper: reads the run's state from the private run repo and sends command files to it.

    export HF_RUN_REPO=<user>/pals-info-model-run          # and HF_TOKEN, or `hf auth login`
    .venv/bin/python scripts/colab/supervise.py status                     # state/STATUS.md
    .venv/bin/python scripts/colab/supervise.py events --since 30m         # events.jsonl lines (30m / 2h / ISO UTC)
    .venv/bin/python scripts/colab/supervise.py send knob RL_STEPS=220 --reason "guard fit"
    .venv/bin/python scripts/colab/supervise.py send resume | stop | skip lmeval_base_rl [--reason ...]
    .venv/bin/python scripts/colab/supervise.py results                    # commands/done/ answers, newest last

`send` uploads commands/<nonce>.json in one commit; the driver picks it up at the next step boundary or chain exit
(seconds of Hub latency, no desktop sync) and answers in commands/done/<nonce>.json. docs/SUPERVISION_RUNBOOK.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mirror as Mr  # noqa: E402


def store(repo: str) -> "Mr.HfMirror":
    return Mr.HfMirror(repo, os.environ.get("HF_TOKEN"), Path.home() / ".cache" / "pals_supervise", create=False)


def since_ts(s: str | None) -> float:
    if not s:
        return 0.0
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([mhd])", s)
    if m:
        return time.time() - float(m.group(1)) * {"m": 60, "h": 3600, "d": 86400}[m.group(2)]
    return time.mktime(time.strptime(s.rstrip("Z"), "%Y-%m-%dT%H:%M:%S")) - time.timezone


def command(cmd: str, args: list[str], reason: str) -> dict:
    nonce = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    c = {"nonce": nonce, "cmd": cmd, "reason": reason}
    if cmd == "knob":
        name, value = args[0].split("=", 1)
        c.update(name=name, value=value)
    elif cmd == "skip":
        c.update(step=args[0])
    elif args:
        raise SystemExit(f"{cmd} takes no arguments")
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["status", "events", "send", "results"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--since", default=None)
    ap.add_argument("--reason", default="")
    ap.add_argument("--repo", default=os.environ.get("HF_RUN_REPO"))
    a = ap.parse_args(argv)
    if not a.repo:
        ap.error("set HF_RUN_REPO or --repo")
    m = store(a.repo)
    if a.what == "status":
        print(m.read_text("state/STATUS.md") or "no state/STATUS.md yet")
    elif a.what == "events":
        t0 = since_ts(a.since)
        for line in (m.read_text("state/events.jsonl") or "").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("t", 0) >= t0:
                print(json.dumps(e))
    elif a.what == "results":
        done = sorted(k for k in m.files("commands/done/"))
        for k in done[-20:]:
            print(m.read_text(k))
    else:
        if not a.rest or a.rest[0] not in ("knob", "resume", "stop", "skip"):
            ap.error("send knob NAME=VALUE | resume | stop | skip <step>")
        c = command(a.rest[0], a.rest[1:], a.reason)
        m.put_bytes(f"commands/{c['nonce']}.json", json.dumps(c).encode())
        if not m.commit(f"supervisor command {c['cmd']} {c['nonce']}"):
            raise SystemExit(f"upload failed: {m.last_error}")
        print(f"sent commands/{c['nonce']}.json: {json.dumps(c)}; answer will be in commands/done/{c['nonce']}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
