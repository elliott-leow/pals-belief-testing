"""File protocol between the Colab driver and a supervisor that only sees the run's store (the Claude Code session
on the laptop, through the private Hugging Face repo: scripts/colab/supervise.py). Standard library only; this
module works on the driver's control copy (`drive` below = mirror.ctrl); the store transport is scripts/colab/mirror.py.
docs/SUPERVISION_RUNBOOK.md is the human side.

Control copy / store:
    state/STATUS.md      the driver's summary (headline, budget, progress, notes)
    state/events.jsonl   one JSON line per event: session start / end, step end, hook stop / skip, chain exit,
                         decision needed, command result (fields: utc, t, session, kind, ... see emit())
    commands/<name>.json a command from the supervisor: {"nonce": "<unique>", "cmd": "knob" | "resume" | "stop" |
                         "skip", ...}; knob: {"name": <whitelisted knob>, "value": "<string>"}; skip: {"step":
                         "<step>"}; optional "reason". Picked up at every step boundary and every chain exit (and
                         every 30 s while the driver waits for a decision); applied once.
    commands/done/<nonce>.json   the result: {"nonce", "cmd", "ok", "message", "applied_utc", "session"}; the
                         command file is removed. A nonce seen before is not applied again (result "duplicate").
                         Anything else (unknown cmd, bad JSON, missing nonce) is not applied and is answered in
                         done/ and in events.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

CMDS = ("knob", "resume", "stop", "skip")


def _utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def emit(drive: Path, kind: str, session: str = "", **fields) -> dict:
    """Append one event to <drive>/events.jsonl (best effort: a Drive hiccup must not break the driver)."""
    rec = {"utc": _utc(), "t": round(time.time(), 1), "session": session, "kind": kind, **fields}
    try:
        (Path(drive) / "state").mkdir(parents=True, exist_ok=True)
        with open(Path(drive) / "state" / "events.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass
    return rec


def pending_commands(drive: Path) -> list[Path]:
    d = Path(drive) / "commands"
    if not d.exists():
        return []
    return sorted((p for p in d.glob("*.json") if p.is_file() and not p.name.startswith(".")),
                  key=lambda p: p.stat().st_mtime)


def parse(path: Path) -> tuple[dict | None, str]:
    try:
        c = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return None, f"unreadable command file: {e!r}"
    if not isinstance(c, dict):
        return None, "a command is a JSON object"
    nonce = str(c.get("nonce") or "")
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{6,80}", nonce):
        return None, "missing or invalid nonce (6-80 chars of [A-Za-z0-9_.:-])"
    if c.get("cmd") not in CMDS:
        return c, f"unknown command {c.get('cmd')!r}; allowed: {', '.join(CMDS)}"
    if c["cmd"] == "knob" and not (isinstance(c.get("name"), str) and "value" in c):
        return c, "knob needs \"name\" and \"value\""
    if c["cmd"] == "skip" and not isinstance(c.get("step"), str):
        return c, "skip needs \"step\""
    return c, ""


def process(drive: Path, apply, session: str = "", where: str = "", defer=None,
            fresh_s: float = 120.0) -> list[dict]:
    """Apply every pending command once, oldest first. `apply(cmd) -> (ok, message)` does the work (the driver
    validates knobs against the whitelist there). `defer(cmd) -> bool`: leave that command file for a later poll
    (e.g. reward-defining knobs are applied only at a chain exit). An unreadable file younger than `fresh_s` is
    left alone too (Drive may still be syncing it). Returns the results (also in commands/done/ and events.jsonl)."""
    out = []
    done_dir = Path(drive) / "commands" / "done"
    for p in pending_commands(drive):
        c, err = parse(p)
        if c is None and err.startswith("unreadable"):
            try:
                if time.time() - p.stat().st_mtime < fresh_s:
                    continue
            except OSError:
                continue
        if c is not None and not err and defer is not None and defer(c):
            seen = Path(drive) / "commands" / "deferred" / f"{re.sub(r'[^A-Za-z0-9_.:-]', '_', str(c['nonce']))[:80]}"
            if not seen.exists():               # tell the supervisor once that the command is waiting
                _atomic(seen, _utc())
                emit(drive, "command_deferred", session, nonce=c["nonce"], cmd=c.get("cmd"), name=c.get("name"),
                     where=where, message="reward-defining knob: applied at the next chain exit (not under a "
                                          "running chain)")
            continue
        nonce = (c or {}).get("nonce") or f"invalid-{p.stem}-{int(time.time())}"
        nonce = re.sub(r"[^A-Za-z0-9_.:-]", "_", str(nonce))[:80]
        res = {"nonce": nonce, "cmd": (c or {}).get("cmd"), "file": p.name, "session": session, "where": where,
               "applied_utc": _utc()}
        if (done_dir / f"{nonce}.json").exists():
            res.update(ok=False, message="duplicate nonce: already applied, ignored")
        elif err:
            res.update(ok=False, message=err)
        else:
            try:
                ok, msg = apply(c)
            except Exception as e:           # a bad command must never take the driver down
                ok, msg = False, f"error while applying: {e!r}"
            res.update(ok=bool(ok), message=str(msg), command=c)
        if not (done_dir / f"{nonce}.json").exists() or res["message"].startswith("duplicate"):
            target = done_dir / (f"{nonce}.json" if not res["message"].startswith("duplicate")
                                 else f"{nonce}.dup{int(time.time() * 1000)}.json")
            _atomic(target, json.dumps(res, indent=1, default=str))
        try:
            p.unlink()
        except OSError:
            pass
        emit(drive, "command", session, **{k: v for k, v in res.items() if k not in ("command", "session")})
        out.append(res)
    return out


def write_command(drive: Path, cmd: str, nonce: str, **fields) -> Path:
    """What the supervisor does (helper for tests and for a human with a shell on the laptop)."""
    p = Path(drive) / "commands" / f"{nonce}.json"
    _atomic(p, json.dumps({"nonce": nonce, "cmd": cmd, **fields}))
    return p
