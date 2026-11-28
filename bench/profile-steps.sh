#!/bin/bash
# Time every kind of GPU step of one written token on the AMD card alone (Vulkan), with optional switches.
# Starts the test server with GGML_VK_PERF_LOGGER, writes 320 tokens, prints the steps that match a pattern.
#
#   AI_SERVER=root@your-server [AI_SERVER_KEY=~/.ssh/key] bench/profile-steps.sh "<label>" "<ENV=val ...>" "<pattern>"
#   bench/profile-steps.sh "default" "X=1" "."                      all steps
#   bench/profile-steps.sh "old mix" "GGML_VK_INKLING2_NO_MIX4=1" "DEPTH_MIX"
#
# FB overrides the server binary. The numbers are per token; the logger itself slows the run by a few percent.
set -u
: "${AI_SERVER:?set AI_SERVER to the ssh target, for example root@your-server}"
cd "$(dirname "$0")/.." || exit 1
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=60)
if [ -n "${AI_SERVER_KEY:-}" ]; then SSH+=(-i "$AI_SERVER_KEY"); fi
h() { "${SSH[@]}" "$AI_SERVER" "$@"; }
FB=${FB:-/ai/llama.cpp-fusion/build-cuda-vulkan/bin/llama-server}
LABEL=${1:-default}; ENVS=${2:-X=1}; PAT=${3:-.}
h "$ENVS GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=100 BIN=$FB DEVICES=Vulkan0 SPLIT=1 bash -s -- 8192" < bench/start-test.sh > /dev/null || { echo "$LABEL: did not start"; exit 1; }
W=$(h "python3 -I - --port 9941 --runs 1 --gen 320 --funcs 4" < bench/bench.py 2>&1 | grep -E '^run' | sed -E 's/.*wrote [0-9]+ tokens at ([0-9.]+).*/\1/')
echo "=== $LABEL (write with logger: $W tok/s)"
h 'sed "s/\x1b\[[0-9;]*m//g" /ai/llama.cpp-vkfix/test-logs/t1.log > /tmp/t1c; n=$(grep -n "Vulkan Timings" /tmp/t1c | tail -1 | cut -d: -f1); tail -n +$n /tmp/t1c | grep -E " x .* us = |Total time" ; rm -f /tmp/t1c' \
  | sed -E 's/^(.*): ([0-9]+) x ([0-9.]+) us = ([0-9.e+]+) us.*/\4|\2|\3|\1/' \
  | sort -t'|' -k1 -g -r \
  | awk -F'|' -v pat="$PAT" 'NF==4 { tot+=$1; if ($4 ~ pat) { sel+=$1; printf "  %7.0f us/token | %7.2f us each x%-4d | %s\n", $1/100, $3, $2/100, substr($4,1,70) } } END { printf "  selected %.2f ms, all %.2f ms per token\n", sel/100000, tot/100000 }'
h 'bash -s -- stop' < bench/start-test.sh > /dev/null
