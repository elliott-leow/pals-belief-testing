"""Colab: check an unpacked bundle against its manifest and the frozen environment hashes before any GPU work.

Usage: python scripts/colab_belief/verify_bundle.py   (run from the unpacked pals/ directory)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    man = json.loads((ROOT / "BUNDLE.json").read_text()); bad = []
    for rel, h in man["files"].items():
        p = ROOT / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(rel)
    for line in (ROOT / "data/belief/FREEZE_v5_1.sha256").read_text().split("\n"):   # laptop paths: match by repo-relative tail
        if line.strip():
            h, path = line.split(None, 1); rel = path.split("social_acc_test/", 1)[-1]
            p = ROOT / rel
            if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() != h:
                bad.append(f"FROZEN {rel}")
    if bad:
        sys.exit(f"bundle check FAILED for {len(bad)} files: {bad[:10]}")
    print(f"bundle OK: {len(man['files'])} files, commit {man['commit'][:10]}, model {man['model']}@{man['model_revision'][:10]}")


if __name__ == "__main__":
    main()
