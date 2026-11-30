#!/bin/bash
# Qwen3.8-Flash-Next, the uncensored 4-bit file (mrfakename Abliterated UD-Q4_K_XL, the same experts as Unsloth's
# UD-Q4_K_XL) with the 8-bit lookup table, on the TokenWing engine: both cards in one program (the AMD card through
# ROCm does the fixed work and holds the most-used experts, the NVIDIA card holds all experts of two layers), the
# other experts in system memory and on the SSD. Prepared by prep-qwen38-abliterated-tokenwing.sh.
# Measured on 2026-11-29 at 196K context with this script: reads a prompt at 155 to 167 tok/s (2,400 tokens),
# 401 (15,000), 505 (50,000); writes 22.6 tok/s on chat tasks, 18.5 after a 15,000-token prompt, 16.6 to 17.1
# after a 50,000-token prompt. What the settings below are for:
#   - the engine's "window" feature is OFF (--moe-stream-window 0): with it on, a prompt of 15,000 tokens ends in
#     a memory fault on the AMD card and the server dies (seen 2026-11-29);
#   - the build needs our patch 17 (one-token attention reads only the positions the model selected; without it
#     every written token scans the whole context cache in the 12 attention layers: 14.7 instead of 16.5 tok/s at
#     50,000 tokens) and patch 9 (the NVIDIA module without the tensor-core path);
#   - MOE_STREAM_WARM=1 (our patch 4): the predicted experts are read into the processor's cache while the card
#     works; MOE_STREAM_GUESS_HC_FUSED=1 (patch 1): merged steps in the prediction path;
#   - the context cache is 8-bit (-ctk q8_0 -ctv q8_0), as before. A 16-bit cache is more exact but takes 2.2 GiB
#     more of the AMD card, which leaves room for 28 instead of 45 pool experts per layer.
#
#   - writing memory (WRITE_MEMORY=1, the default since 2026-11-30; our patch 19): a prompt no longer wipes the
#     engine's record of which experts writing uses, the AMD card's pool is refilled from it at the end of a large
#     prompt part and the reply starts when it is full (a wait of about 2 s; a short follow-up turn does not wait).
#     300-token replies of code after fresh 15,500-token prompts: 17.6 / 18.3 / 18.5 / 18.7 tok/s without it,
#     18.0 / 19.9 / 22.2 / 22.2 with it (nothing on the first reply after a start, +20% from the third on).
#     One case was slower with it: a prose reply right after code, 19.7 against 21.1 tok/s (600 tokens).
#     WRITE_MEMORY=0 in front of the start command turns it off. The engine keeps this memory in a small file
#     next to the model (<model>.gguf.usage.json.wm) and reads it at start, so the first reply after a start
#     gains too (17.7 -> 21.5 tok/s); delete the file to start from nothing.
#
#   qwen-tokenwing start     start it (takes about 30 seconds)
#   qwen-tokenwing stop      stop it
#   qwen-tokenwing status    is it running, and how full are the cards
#
# It serves this ONE model on the daily port (9931) under the name "Qwen3.8-Flash-Next", with the same API key
# as run-server. It is not the router: whatever model name a client asks for, this model answers. It cannot run
# at the same time as run-server, inkling-196k or deepseek-tokenwing (same port, same cards): stop one before
# starting the other.
#
# Installed on the server as /ai/models/qwen-tokenwing. Settings: CTX (context size), PORT, HOST, NV_LAYERS
# (layers whose experts sit on the NVIDIA card; those that do not fit are dropped by the engine), RAM_FREE
# (system memory the engine leaves alone; reading a long prompt needs more of it than writing).
#
# The engine cannot send data out: the build has no HTTPS support, and DO_NOT_TRACK=1 is set as well.

HERE=/ai/models
BIN=${BIN:-/ai/tokenwing/build-dl-noomp/bin/llama-server}
MODEL=$HERE/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL-tokenwing/Qwen3.8-Flash-Next-Abliterated-UD-Q4_K_XL-ple8.tokenwing-00001-of-00002.gguf
KEY_FILE=$HERE/api-keys.txt
PORT=${PORT:-9931}
HOST=${HOST:-0.0.0.0}
CTX=${CTX:-196608}
NV_LAYERS=${NV_LAYERS:-5,6}
RAM_FREE=${RAM_FREE:-5GiB}
WRITE_MEMORY=${WRITE_MEMORY:-1}
LOG=$HERE/qwen-tokenwing.log
PIDF=$HERE/qwen-tokenwing.pid

AMD=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

mem() {
    echo "NVIDIA $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) of 5758 MiB | AMD $(( $(cat "$AMD/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 )) of 16368 MiB | system memory available $(free -m | awk 'NR==2 {print $7}') MiB"
}

case "$1" in
start)
    if running; then
        echo "already running (process $(cat "$PIDF")), port $PORT"
        exit 0
    fi
    if pgrep -x llama-server > /dev/null; then
        echo "another llama-server is running (the daily server, inkling-196k, deepseek-tokenwing or a test?). Stop it first:"
        pgrep -a -x llama-server | cut -c1-110
        exit 1
    fi

    # full-performance mode: without it the AMD card's clock flips and speed varies
    if [ "$(cat "$AMD/power_dpm_force_performance_level" 2>/dev/null)" != manual ]; then
        "$HERE/perf-mode" on > /dev/null
    fi

    # the same key handling as run-server: the key goes through the environment, not the command line
    LLAMA_API_KEY="$(sed -e 's/[[:space:]]*$//' -e '/^#/d' -e '/^$/d' "$KEY_FILE" | head -n1)"
    if [ -z "${LLAMA_API_KEY:-}" ]; then
        echo "no API key found in $KEY_FILE"
        exit 1
    fi
    export LLAMA_API_KEY
    export DO_NOT_TRACK=1
    export MOE_STREAM_GUESS_HC_FUSED=1      # our patch 1: merged hyper-connection steps in the prediction path
    export MOE_STREAM_WARM=1                # our patch 4: predicted experts into the processor's cache ahead of use
    export MOE_STREAM_VF_WRITE_MEMORY=$WRITE_MEMORY   # our patch 19 (see the top of this file)
    [ -f /etc/profile.d/rocm.sh ] && source /etc/profile.d/rocm.sh
    [ -f /etc/profile.d/cuda.sh ] && source /etc/profile.d/cuda.sh

    # only this server is stopped if memory runs out: its own memory limit, no swap
    MEMMAX=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 - 3072 ))

    setsid nohup systemd-run --scope -q -p MemoryMax=${MEMMAX}M -p MemorySwapMax=0 -- \
        "$BIN" --host "$HOST" --port "$PORT" -m "$MODEL" --alias Qwen3.8-Flash-Next \
        --device ROCm0,CUDA0 -ts 1,0 --load-mode dio -fit off -ngl 99 \
        -c "$CTX" -ctk q8_0 -ctv q8_0 -np 1 -t 12 -b 2048 -ub 2048 --cache-ram 0 --ctx-checkpoints 2 \
        --jinja --reasoning-format deepseek --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 \
        --moe-stream model --moe-stream-ram-free "$RAM_FREE" \
        --moe-stream-gpu-layers-device "CUDA0=$NV_LAYERS" \
        --moe-stream-overlap 1 --moe-stream-pred-shared 1 --moe-stream-chunk-prefetch 512 \
        --moe-stream-gpu-waves 512 --moe-stream-io-wake chunk --moe-stream-promote 1 --moe-stream-guess-cap 2 \
        --moe-stream-policy decay --moe-stream-prompt-end recency --moe-stream-cpu-skip-zero 1 \
        --moe-stream-fused-route 1 --moe-stream-cpu-fuse 1 --moe-stream-gpu-share-q8 1 \
        --moe-stream-cpu-dispatch 1 --moe-stream-plan 1 --moe-stream-drop-stale 1 --moe-stream-needed-early 1 \
        --moe-stream-lookahead 1 --moe-stream-proj-ready 1 --moe-stream-wordstart 2 \
        --moe-stream-protect-named 1 --moe-stream-guess-inflight 4 --moe-stream-vram-free 200MiB \
        --moe-stream-gpu-skip-zero 1 --moe-stream-vram-follow 1 --moe-stream-vram-parallel 1 \
        --moe-stream-vram-copyback 1 --moe-stream-async-h2d 0 --moe-stream-layer-major 1 \
        --moe-stream-layer-major-batch 32768 --moe-stream-wave-plan 1 \
        --moe-stream-read-ahead 1 --moe-stream-idle-load 2 --moe-stream-window 0 --moe-stream-vram-end-fill 1 \
        --moe-stream-prompt-defer 1 --moe-stream-gpu-wave-skip-zero 1 --moe-stream-prompt-split 1 \
        --moe-stream-vram-lend-prompt 1 --moe-stream-cpu-down-scale 1 --moe-stream-cpu-topk 1 \
        --moe-stream-cpu-q8-tiled 1 --moe-stream-cpu-fa 1 --moe-stream-cpu-mmid-merge 1 --moe-stream-cpu-iqk 8 \
        --moe-stream-ple-late 1 --moe-stream-hc-share 1 --moe-stream-rs-window 1 --moe-stream-rs-inplace 1 \
        --moe-stream-hip-mmvq 1 --moe-stream-hc-silu 1 --moe-stream-hc-q8 1 --moe-stream-hip-sync 1 \
        > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo 900 > "/proc/$(cat "$PIDF")/oom_score_adj" 2>/dev/null

    for _ in $(seq 1 150); do
        if ! running; then
            echo "it stopped while starting. Last lines of $LOG:"
            sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -v '^$' | tail -10 | cut -c1-220
            exit 1
        fi
        if curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
            echo "Qwen3.8-Flash-Next (uncensored 4-bit, TokenWing) is ready on port $PORT, context $CTX"
            mem
            exit 0
        fi
        sleep 2
    done
    echo "not ready after 5 minutes, see $LOG"
    exit 1
    ;;
stop)
    if running; then
        kill "$(cat "$PIDF")"
        for _ in $(seq 1 60); do running || break; sleep 1; done
        echo "stopped"
    else
        echo "not running"
    fi
    rm -f "$PIDF"
    ;;
status)
    if running; then
        echo "running (process $(cat "$PIDF")), port $PORT, health: $(curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)"
    else
        echo "not running"
    fi
    mem
    ;;
*)
    echo "usage: qwen-tokenwing start | stop | status"
    exit 1
    ;;
esac
