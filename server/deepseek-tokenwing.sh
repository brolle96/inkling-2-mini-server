#!/bin/bash
# DeepSeek V4.1 Flash 1017, the uncensored Coder build (Abiray GSQ-RCO Coder, about 1 to 2 bits per expert weight,
# 192 experts per layer), on the TokenWing engine with our DeepSeek 4.1 port (branch deepseek41 of /ai/tokenwing):
# both cards in one program (the AMD card through ROCm does the fixed work and holds the most-used experts, the
# NVIDIA card holds all experts of three layers), the other experts in system memory and on the SSD.
# Measured on 2026-11-29 at 196K context (afternoon, patches 8 to 11): reads a prompt at 211 tok/s (12,000 tokens),
# 200 (25,000), 185 (50,000), 158 (104,000); writes about 11 to 12 tok/s after a fresh long prompt and about 13
# once the card's expert pool has adapted to the text. What the settings below are for:
#   - prompts are read layer by layer (--moe-stream-layer-major 1, our patch 8): each expert goes to the card once
#     per prompt call instead of once per 512 tokens;
#   - the engine's "window" feature is OFF (--moe-stream-window 0): on this machine its page moves fail and the
#     server then grows until its memory limit stops it (seen on a 7,000-token prompt);
#   - the context cache is 16-bit (-ctk f16 -ctv f16): this model's cache is small, and with 8-bit the card unpacks
#     and rotates it again for every token;
#   - the card's expert pool adapts every 4 written tokens (--moe-stream-vram-follow-tick 4, up to 128 swaps).
# The build needs our kernel changes: the NVIDIA module without the tensor-core path (patch 9; the GTX 1660 has
# none and ran its prompt work 6 times slower with it) and sparse prompt attention on the AMD card (patch 10).
#
#   deepseek-tokenwing start         start the Coder build (takes about 30 seconds)
#   deepseek-tokenwing start full    start the FULL model instead (see below)
#   deepseek-tokenwing stop          stop it
#   deepseek-tokenwing status        is it running, which model, and how full are the cards
#
# "full" = the complete DeepSeek V4.1 Flash 1017, uncensored (AtomicChat "3.58bpw Q2_K"): 384 experts per layer
# instead of the Coder build's 192, experts at 2 to 3.5 bits (182 GiB against 61 GiB), dense parts in 8-bit and
# 6-bit, its own 5-bit lookup table. Prepared by prep-deepseek41-q2k-tokenwing.sh. Only one layer's experts fit
# on the NVIDIA card, and far fewer experts fit in memory, so it reads from the SSD much more.
#
# It serves ONE model on the daily port (9931) under the name "DeepSeek-V4.1-Flash-Coder" (Coder) or
# "DeepSeek-V4.1-Flash-Full" (full), with the same API key as run-server. It is not the router: whatever model name a client asks for, this model answers. It cannot run
# at the same time as run-server, inkling-196k or qwen-tokenwing (same port, same cards): stop one before starting
# the other.
#
# The NVIDIA card as a co-processor (COPROC=1, the default for the Coder build since 2026-11-30; our patch 16):
# instead of all experts of three layers it holds 14 often-used experts of EVERY layer and computes the ones a
# written token picks while the processor computes the others. Writing a 600-token rewrite: 18.2 to 18.9 tok/s
# before, 19.0 to 19.6 with it; new code after a fresh 12,400-token prompt 15.9 to 16.3 (15.6 after 40,500
# tokens); reading 230 tok/s on 12,400 tokens. COPROC=0 gives the old layout (NV_LAYERS). The full model keeps
# the old layout (not measured with the co-processor).
#
# Writing memory (WRITE_MEMORY=1, the default since 2026-11-30; our patch 19): reading a prompt empties most of the
# AMD card's expert pool and used to wipe the engine's record of which experts writing uses, so every reply started
# at half speed. Now the record survives a prompt, the pool is refilled from it while the card is idle, and the
# reply starts when the pool is full (a wait of 0.8 to 1.5 s at the end of a large prompt part; a short follow-up
# turn does not wait). 300-token replies after fresh 12,400-token prompts: 12.5 tok/s before; with it the first
# reply after a start is unchanged, the second 13.7 to 14.3, from the third on 15.2 to 16.2. WRITE_MEMORY=0 turns
# it off. The engine keeps this memory in a small file next to the model (<model>.gguf.usage.json.wm) and reads
# it at start, so the first reply after a start gains too (12.1 -> 15.4 to 17.1 tok/s); delete the file to start
# from nothing.
#
# Installed on the server as /ai/models/deepseek-tokenwing. Settings: CTX (context size), PORT, HOST, COPROC,
# WRITE_MEMORY,
# NV_LAYERS (layers whose experts sit on the NVIDIA card when COPROC=0), RAM_FREE (system memory the engine leaves
# alone; reading a long prompt needs about 2 GiB of it), BIN (the engine build).
#
# The engine cannot send data out: the build has no HTTPS support, and DO_NOT_TRACK=1 is set as well.

HERE=/ai/models
BIN=${BIN:-/ai/tokenwing/build-dl-noomp/bin/llama-server}
KEY_FILE=$HERE/api-keys.txt
PORT=${PORT:-9931}
HOST=${HOST:-0.0.0.0}
CTX=${CTX:-196608}
RAM_FREE=${RAM_FREE:-5GiB}
WRITE_MEMORY=${WRITE_MEMORY:-1}
LOG=$HERE/deepseek-tokenwing.log
PIDF=$HERE/deepseek-tokenwing.pid
WHICHF=$HERE/deepseek-tokenwing.which

# which model: "coder" (default) or "full" (the second word of the command, or WHICH=...)
WHICH=${2:-${WHICH:-coder}}
case "$WHICH" in
coder)
    MODEL=$HERE/DeepSeek-V4.1-Flash-1017-Uncensored-Coder-IQ2_XXS-tokenwing/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-IQ2_XXS.tokenwing-00001-of-00002.gguf
    ALIAS=DeepSeek-V4.1-Flash-Coder
    NV_LAYERS=${NV_LAYERS:-0,1,2}
    COPROC=${COPROC:-1}
    ;;
full)
    MODEL=$HERE/DeepSeek-V4.1-Flash-1017-Uncensored-Q2_K-tokenwing/DeepSeek-V4.1-Flash-1017-Uncensored-3.58bpw-Q2_K.tokenwing-00001-of-00002.gguf
    ALIAS=DeepSeek-V4.1-Flash-Full
    NV_LAYERS=${NV_LAYERS:-2}
    COPROC=${COPROC:-0}
    ;;
*)
    echo "unknown model '$WHICH': use coder or full"
    exit 1
    ;;
esac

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
        echo "another llama-server is running (the daily server, inkling-196k, qwen-tokenwing or a test?). Stop it first:"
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
    export MOE_STREAM_VF_WRITE_MEMORY=$WRITE_MEMORY   # our patch 19 (0 = the engine's old behaviour after a prompt)
    [ -f /etc/profile.d/rocm.sh ] && source /etc/profile.d/rocm.sh
    [ -f /etc/profile.d/cuda.sh ] && source /etc/profile.d/cuda.sh

    # the NVIDIA card: a co-processor for hot experts of every layer, or all experts of the layers NV_LAYERS
    if [ "$COPROC" = 1 ]; then
        export MOE_COPROC=CUDA0
        NV_ARGS=(--moe-stream-gpu-layers 0)
    else
        NV_ARGS=(--moe-stream-gpu-layers-device "CUDA0=$NV_LAYERS")
    fi

    # only this server is stopped if memory runs out: its own memory limit, no swap
    MEMMAX=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 - 3072 ))

    setsid nohup systemd-run --scope -q -p MemoryMax=${MEMMAX}M -p MemorySwapMax=0 -- \
        "$BIN" --host "$HOST" --port "$PORT" -m "$MODEL" --alias "$ALIAS" \
        --device ROCm0,CUDA0 -ts 1,0 --load-mode dio -fit off -ngl 99 \
        -c "$CTX" -ctk f16 -ctv f16 -np 1 -t 12 -b 2048 -ub 512 --cache-ram 0 --ctx-checkpoints 2 \
        --jinja --reasoning-format deepseek \
        --moe-stream model --moe-stream-ram-free "$RAM_FREE" \
        "${NV_ARGS[@]}" \
        --moe-stream-overlap 1 --moe-stream-pred-shared 1 --moe-stream-chunk-prefetch 512 \
        --moe-stream-gpu-waves 32 --moe-stream-copy-ahead 2 --moe-stream-io-wake chunk --moe-stream-promote 1 --moe-stream-guess-cap 2 \
        --moe-stream-policy decay --moe-stream-prompt-end recency --moe-stream-cpu-skip-zero 1 \
        --moe-stream-fused-route 1 --moe-stream-cpu-fuse 1 --moe-stream-gpu-share-q8 1 \
        --moe-stream-cpu-dispatch 1 --moe-stream-plan 1 --moe-stream-drop-stale 1 --moe-stream-needed-early 1 \
        --moe-stream-lookahead 1 --moe-stream-proj-ready 1 \
        --moe-stream-protect-named 1 --moe-stream-guess-inflight 4 --moe-stream-vram-free 200MiB \
        --moe-stream-gpu-skip-zero 1 --moe-stream-vram-follow 1 --moe-stream-vram-parallel 1 \
        --moe-stream-vram-follow-tick 4 --moe-stream-vram-follow-swaps 128 \
        --moe-stream-vram-copyback 1 --moe-stream-async-h2d 0 --moe-stream-layer-major 1 \
        --moe-stream-layer-major-batch 32768 --moe-stream-wave-plan 1 \
        --moe-stream-read-ahead 1 --moe-stream-idle-load 2 --moe-stream-window 0 --moe-stream-vram-end-fill 1 \
        --moe-stream-prompt-defer 1 --moe-stream-gpu-wave-skip-zero 1 --moe-stream-prompt-split 1 \
        --moe-stream-vram-lend-prompt 1 --moe-stream-cpu-down-scale 1 --moe-stream-cpu-topk 1 \
        --moe-stream-cpu-q8-tiled 1 --moe-stream-cpu-fa 1 --moe-stream-cpu-mmid-merge 1 --moe-stream-cpu-iqk 8 \
        --moe-stream-ple-late 1 --moe-stream-hc-share 1 --moe-stream-rs-window 1 --moe-stream-rs-inplace 1 \
        --moe-stream-hip-mmvq 1 --moe-stream-hip-sync 1 \
        > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "$WHICH" > "$WHICHF"
    echo 900 > "/proc/$(cat "$PIDF")/oom_score_adj" 2>/dev/null

    for _ in $(seq 1 150); do
        if ! running; then
            echo "it stopped while starting. Last lines of $LOG:"
            sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -v '^$' | tail -10 | cut -c1-220
            exit 1
        fi
        if curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
            echo "DeepSeek V4.1 Flash ($WHICH, name $ALIAS) is ready on port $PORT, context $CTX"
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
        echo "running: model '$(cat "$WHICHF" 2>/dev/null || echo coder)' (process $(cat "$PIDF")), port $PORT, health: $(curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)"
    else
        echo "not running"
    fi
    mem
    ;;
*)
    echo "usage: deepseek-tokenwing start | stop | status"
    exit 1
    ;;
esac
