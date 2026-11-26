#!/usr/bin/env bash
# Laptop: build the bundle and upload it to bundle/ of the private run repo, in ONE commit.
#   HF_RUN_REPO=<user>/pals-info-model-run scripts/colab/push_bundle.sh [--dry-run]
# bundle/code.tar.gz       every tracked file + untracked files that are not ignored (uncommitted edits travel too)
# bundle/data.tar          the files listed in data/olmo3/prepared/MANIFEST.sha256 (checked here first)
# bundle/MANIFEST.sha256, bundle/packed.json (HEAD, dirty count, sha256 of both archives)
# bundle/judge/            the laptop's judge cache and calibration (results/info_model/judge_log/cache.jsonl,
#                          results/info_model/qop_calibration.*), read-only here: the Colab gate then costs nothing
# Token: HF_TOKEN (write scope) or the token of `hf auth login`. Re-run after every code change.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
REPO_ID=${HF_RUN_REPO:?set HF_RUN_REPO=<user>/<repo>}
DRY=0; [[ ${1:-} == --dry-run ]] && DRY=1
OUT=$(mktemp -d)
export COPYFILE_DISABLE=1   # no macOS ._ AppleDouble files in the archives
shasum -a 256 -c data/olmo3/prepared/MANIFEST.sha256 > /dev/null || { echo "MANIFEST check failed on the laptop"; exit 1; }
# Secret-looking paths never go in the bundle, even if a future one is not gitignored (dropped ones are listed).
git ls-files -co --exclude-standard -z | python3 -c '
import re, sys
bad = re.compile(r"(^|/)(\.env[^/]*|\.netrc|\.huggingface/.*|[^/]*\.pem|[^/]*\.key|[^/]*token(?!iz)[^/]*)$", re.I)
for p in sys.stdin.buffer.read().split(b"\0"):
    if not p:
        continue
    if bad.search(p.decode("utf-8", "replace")):
        print("push_bundle: excluded secret-looking path " + p.decode("utf-8", "replace"), file=sys.stderr)
    else:
        sys.stdout.buffer.write(p + b"\0")
' | tar --null -T - -czf "$OUT/code.tar.gz"
awk '{print $2}' data/olmo3/prepared/MANIFEST.sha256 | tar -T - -cf "$OUT/data.tar"
cp data/olmo3/prepared/MANIFEST.sha256 "$OUT/"
mkdir -p "$OUT/judge"
for f in results/info_model/judge_log/cache.jsonl results/info_model/qop_calibration.json results/info_model/qop_calibration.md; do
  [[ -f $f ]] && cp "$f" "$OUT/judge/"
done
cat > "$OUT/packed.json" <<J
{"utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "git_head": "$(git rev-parse HEAD)",
 "dirty_files": $(git status --porcelain | wc -l | tr -d ' '),
 "code_sha256": "$(shasum -a 256 "$OUT/code.tar.gz" | cut -c1-64)",
 "data_sha256": "$(shasum -a 256 "$OUT/data.tar" | cut -c1-64)"}
J
ls -lhR "$OUT"
.venv/bin/python - "$REPO_ID" "$OUT" "$DRY" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi
repo, out, dry = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1"
ops = [CommitOperationAdd(path_in_repo=f"bundle/{p.relative_to(out)}", path_or_fileobj=str(p))
       for p in sorted(out.rglob("*")) if p.is_file()]
print(f"{len(ops)} files -> {repo}/bundle/ ({sum(Path(o.path_or_fileobj).stat().st_size for o in ops) / 1e6:.0f} MB)")
if dry:
    print("dry run: nothing uploaded")
    sys.exit(0)
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo, private=True, repo_type="model", exist_ok=True)
info = api.create_commit(repo, operations=ops, commit_message="bundle from the laptop")
print("committed", info.commit_url)
PY
rm -rf "$OUT"
