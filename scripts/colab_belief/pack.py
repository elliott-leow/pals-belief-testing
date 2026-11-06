"""Colab: pack a run directory for download to the laptop.

Usage: python scripts/colab_belief/pack.py RUN_DIR {results,resume}
- results: everything except the optimiser state (logs, checkpoints, best weights, test results).
- resume: everything, including OUT/last (optimiser and random-generator state), to restart in a new session.
Writes /content/out/<run>_<kind>_<UTC time>.tar.gz with a sha256 manifest inside, and prints its path.
"""
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path


def main():
    run, kind = Path(sys.argv[1]).resolve(), sys.argv[2]
    assert kind in ("results", "resume") and run.is_dir(), sys.argv[1:]
    keep = [p for p in sorted(run.rglob("*")) if p.is_file() and ".tmp" not in p.parts[-2] and p.name != "PACK.json"
            and not (kind == "results" and p.name == "opt.pt")]           # an unpacked resume archive's old manifest is not data
    man = {"run": run.name, "kind": kind, "packed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in keep}}
    out = Path("/content/out") if Path("/content").exists() else run.parent / "out"
    out.mkdir(exist_ok=True); path = out / f"{run.name}_{kind}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for p in keep:
            tar.add(p, arcname=f"{run.name}/{p.relative_to(run).as_posix()}")
        data = json.dumps(man, indent=1).encode(); ti = tarfile.TarInfo(f"{run.name}/PACK.json"); ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
    print(path)


if __name__ == "__main__":
    main()
