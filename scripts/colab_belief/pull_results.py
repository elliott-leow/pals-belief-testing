"""Laptop: unpack a downloaded run archive into results/belief_gpu/<run>/ and check it against its manifest.

Usage: python scripts/colab_belief/pull_results.py ~/Downloads/A_s0_results_20261106T120000Z.tar.gz
"""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    src = Path(sys.argv[1]).expanduser(); dest = ROOT / "results/belief_gpu" / src.name.replace(".tar.gz", "")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src) as tar:
        tar.extractall(dest, filter="data")
    run = next(p for p in dest.iterdir() if p.is_dir()); man = json.loads((run / "PACK.json").read_text())
    bad = [rel for rel, h in man["files"].items() if hashlib.sha256((run / rel).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"{len(bad)} files do not match the manifest: {bad[:5]}")
    print(f"{run}: {len(man['files'])} files OK ({man['kind']}, packed {man['packed_utc']})")
    tr = run / "test_results.json"
    if tr.exists():
        r = json.loads(tr.read_text()); c = r.get("v5_test.jsonl", {}).get("criteria") or r.get("criteria")   # v5.1, or v7 (top level)
        print(json.dumps(c, indent=1) if c else "test_results.json has no criteria yet")


if __name__ == "__main__":
    main()
