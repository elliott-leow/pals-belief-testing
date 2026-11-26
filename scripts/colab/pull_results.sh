#!/usr/bin/env bash
# Laptop: pull mirror/ + state/ of the private run repo into this checkout (see pull_results.py for the mapping).
#   HF_RUN_REPO=<user>/<repo> scripts/colab/pull_results.sh [--all-ckpts] [--with-merged]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/colab/pull_results.py" "$@"
