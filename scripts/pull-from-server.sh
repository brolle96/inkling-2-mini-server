#!/bin/bash
# Refresh the files in this repository that mirror files on the server.
# The server copies are the ones that get edited; this only copies them here.
# It never copies the API key file.
#
#   AI_SERVER=root@your-server [AI_SERVER_KEY=~/.ssh/key] scripts/pull-from-server.sh
set -euo pipefail

: "${AI_SERVER:?set AI_SERVER to the ssh target, for example root@your-server}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
if [ -n "${AI_SERVER_KEY:-}" ]; then SSH+=(-i "$AI_SERVER_KEY"); fi
SSH+=("$AI_SERVER")

fetch() { # remote path, local path
    "${SSH[@]}" "cat '$1'" < /dev/null > "$HERE/$2.tmp"
    mv "$HERE/$2.tmp" "$HERE/$2"
    echo "updated $2"
}

mkdir -p "$HERE/server"
fetch /ai/GUIDE.md             GUIDE.md
fetch /ai/models/models.ini    server/models.ini
fetch /ai/models/run-server    server/run-server
fetch /ai/build-all.sh         server/build-all.sh
chmod +x "$HERE/server/run-server" "$HERE/server/build-all.sh"
