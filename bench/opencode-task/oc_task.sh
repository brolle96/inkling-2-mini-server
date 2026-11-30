#!/bin/bash
# One real OpenCode task against the daily model: how long it takes, and the server's own timings per request.
#
#   AI_SERVER=root@your-server [AI_SERVER_KEY=~/.ssh/key] bench/opencode-task/oc_task.sh <label>
#
# The task runs in a fresh copy of project/ (a tiny Python package) in a temporary folder with its own git
# repository: add two methods, write tests, run them, fix what fails. A task is 7 or 8 requests and about
# 2,000 written tokens, so it mostly measures writing.
# Other settings: MODEL (OpenCode model name), SERVER_LOG (the server's log file).
set -u
: "${AI_SERVER:?set AI_SERVER to the ssh target, for example root@your-server}"
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=${SERVER_LOG:-/ai/models/inkling-196k.log}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30)
if [ -n "${AI_SERVER_KEY:-}" ]; then SSH+=(-i "$AI_SERVER_KEY"); fi
SSH+=("$AI_SERVER")

W=$(mktemp -d)
cp -R "$HERE/project/." "$W/"
cd "$W" && git init -q && git add -A && git -c user.name=bench -c user.email=bench@localhost commit -qm init

n0=$("${SSH[@]}" "wc -l < $LOG")
t0=$(date +%s)
opencode run -m "${MODEL:-llama/Inkling-2-Mini-Uncensored}" --archived --auto "In shop/inventory.py add a method total_value() to Inventory that returns the sum of price times quantity over all items, and a method by_tag(tag) that returns the sorted names of the items carrying that tag. Then create tests/test_inventory.py with unittest tests for add, remove, total_value and by_tag (including the error case of remove), run them with python3 -m unittest discover -s tests, and fix anything that fails. Finish with a one-line summary." > "$W/opencode.out" 2>&1
t1=$(date +%s)
echo "##### ${1:-task}: OpenCode task took $((t1 - t0)) s; files: $(git status --short | grep -v opencode.out | tr '\n' ' ')"
python3 -m unittest discover -s tests 2>&1 | tail -3 | tr '\n' ' '; echo
"${SSH[@]}" "tail -n +$((n0 + 1)) $LOG | sed 's/\x1b\[[0-9;]*m//g'" > "$W/server.log"
python3 - "$W/server.log" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
pe = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt)
ev = re.findall(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens", txt)
pt = sum(float(a) for a, b in pe) / 1000; pn = sum(int(b) for a, b in pe)
et = sum(float(a) for a, b in ev) / 1000; en = sum(int(b) for a, b in ev)
print("  server: %d requests; read %d prompt tokens in %.1f s (%.0f tok/s); wrote %d tokens in %.1f s (%.1f tok/s); server busy %.1f s" % (len(pe), pn, pt, pn / max(pt, 1e-9), en, et, en / max(et, 1e-9), pt + et))
for (a, b), (c, d) in zip(pe, ev):
    print("    read %6d tokens %6.2f s (%5.0f tok/s) | wrote %4d tokens %6.2f s (%5.1f tok/s)" % (int(b), float(a) / 1000, int(b) / max(float(a) / 1000, 1e-9), int(d), float(c) / 1000, int(d) / max(float(c) / 1000, 1e-9)))
PY
rm -rf "$W"
