#!/bin/bash
# Recreate the patched llama.cpp tree on the server: the upstream base commit plus the patches in this repository.
# It creates a new git worktree next to /ai/llama.cpp and does not touch any existing folder.
#
#   AI_SERVER=root@your-server [AI_SERVER_KEY=~/.ssh/key] scripts/make-llama-tree.sh /ai/llama.cpp-new
set -euo pipefail

: "${AI_SERVER:?set AI_SERVER to the ssh target, for example root@your-server}"
TARGET=${1:?usage: make-llama-tree.sh /ai/new-folder-on-the-server}
REPO=${LLAMA_REPO:-/ai/llama.cpp}
HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE=$(tr -d '[:space:]' < "$HERE/patches/BASE")
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
if [ -n "${AI_SERVER_KEY:-}" ]; then SSH+=(-i "$AI_SERVER_KEY"); fi
SSH+=("$AI_SERVER")

"${SSH[@]}" "test ! -e '$TARGET' || { echo 'refusing: $TARGET already exists' >&2; exit 1; }" < /dev/null
"${SSH[@]}" "cd '$REPO' && git worktree add -q --detach '$TARGET' '$BASE'" < /dev/null
echo "created $TARGET at $BASE"

for p in "$HERE"/patches/upstream/*.patch "$HERE"/patches/*.patch; do
    echo "applying $(basename "$p")"
    "${SSH[@]}" "cd '$TARGET' && git apply --index -" < "$p"
done

echo "done. Build it on the server in $TARGET (see GUIDE.md, sections 3.3 and 6.3)."
