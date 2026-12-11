#!/bin/bash
set -euo pipefail

HOST="claude-cluster"
SCRIPT="/home/jhu/eleow1/scratch_ajoshi34/eleow1/claude-sandbox.sh"

if ! ssh -O check "$HOST" 2>/dev/null; then
  echo "SSH session expired. Authenticate manually."
  exit 1
fi

printf -v COMMAND '%q' "$*"

ssh -o BatchMode=yes "$HOST" "$SCRIPT $COMMAND"
