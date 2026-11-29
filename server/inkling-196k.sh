#!/bin/bash
# Inkling 2 Mini on the patched llama.cpp with the best layout found on 2026-11-28:
# 196K context, layers 18-22 on the NVIDIA card, everything else on the AMD card.
# Since the reading work of 2026-11-29: about 820 tok/s reading and 64 tok/s writing on a short prompt, about 495
# reading and 52 writing with 100K tokens loaded (before: 580 / 64 and 326 / 52).
#
#   inkling-196k start               start the normal model (takes about 20 seconds)
#   inkling-196k start uncensored    start the UNCENSORED model instead (see below)
#   inkling-196k stop                stop it
#   inkling-196k status              is it running, which model, and how full are the cards
#
# "uncensored" = Inkling 2 Mini Heretic (JoaoZaokk, UD-Q4_K_M): the same model with 31 weight tensors edited so it
# does not refuse. The download uses another file layout that llama.cpp does not read; inkling2-to-loop-layout.py
# rewrites it (weights copied as they are) into Inkling-2-Mini-Heretic-UD-Q4_K_M.loop.gguf, which is what runs
# here. Same speed and same memory use as the normal model (measured 2026-11-29: 580 read / 64 write).
#
# It serves ONE model on the daily port (9931) under the name "Inkling-2-Mini" (normal) or
# "Inkling-2-Mini-Uncensored", with the same API key as run-server, so clients set up for the daily server work
# unchanged. It is not the router: whatever model name a client asks for, this model answers. It cannot run at
# the same time as run-server, qwen-tokenwing or deepseek-tokenwing (same port, same cards): stop one before
# starting the other.
#
# Installed on the server as /ai/models/inkling-196k. Settings: CTX (context size), PORT, HOST.

HERE=/ai/models
# the build with the GTX 1660 kernel switch, the expert-step fix and the RDNA2 attention settings (patches 11 to 13,
# 2026-11-29); build-cuda-vulkan is the build before them
BIN=${BIN:-/ai/llama.cpp-fusion/build-cuda-vulkan-nomma/bin/llama-server}
KEY_FILE=$HERE/api-keys.txt
PORT=${PORT:-9931}
HOST=${HOST:-0.0.0.0}
CTX=${CTX:-196608}
LOG=$HERE/inkling-196k.log
PIDF=$HERE/inkling-196k.pid
WHICHF=$HERE/inkling-196k.which

# which model: "normal" (default) or "uncensored" (the second word of the command, or WHICH=...)
WHICH=${2:-${WHICH:-normal}}
case "$WHICH" in
normal)
    MODEL=$HERE/Inkling-2-Mini-UD-Q4_K_M.gguf
    ALIAS=Inkling-2-Mini
    ;;
uncensored)
    MODEL=$HERE/Inkling-2-Mini-Heretic-UD-Q4_K_M.loop.gguf
    ALIAS=Inkling-2-Mini-Uncensored
    ;;
*)
    echo "unknown model '$WHICH': use normal or uncensored"
    exit 1
    ;;
esac

AMD=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

mem() {
    echo "NVIDIA $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) of 5758 MiB | AMD $(( $(cat "$AMD/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 )) of 16368 MiB"
}

case "$1" in
start)
    if running; then
        echo "already running (process $(cat "$PIDF")), port $PORT"
        exit 0
    fi
    if pgrep -x llama-server > /dev/null; then
        echo "another llama-server is running (the daily server, a TokenWing server or a test?). Stop it first:"
        pgrep -a -x llama-server | cut -c1-110
        exit 1
    fi

    # full-performance mode: without it the AMD card's clock flips and speed varies by 25%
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

    # only the AMD card is a Vulkan device (stable device names), and layers 18-22 go to the NVIDIA card
    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
    export LLAMA_LAYER_DEVICES=18-22:CUDA0

    setsid nohup "$BIN" --host "$HOST" --port "$PORT" -m "$MODEL" --alias "$ALIAS" \
        --device CUDA0,Vulkan0 -ts 0,49 -ngl all --split-mode layer \
        -c "$CTX" -ctk q8_0 -ctv q8_0 -fa on --load-mode none \
        -t 6 -tb 20 -b 512 -ub 512 --jinja --parallel 1 > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "$WHICH" > "$WHICHF"

    for _ in $(seq 1 90); do
        if ! running; then
            echo "it stopped while starting. Last lines of $LOG:"
            sed 's/\x1b\[[0-9;]*m//g' "$LOG" | tail -8 | cut -c1-200
            exit 1
        fi
        if curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
            echo "Inkling 2 Mini ($WHICH, name $ALIAS) is ready on port $PORT, context $CTX"
            mem
            exit 0
        fi
        sleep 2
    done
    echo "not ready after 3 minutes, see $LOG"
    exit 1
    ;;
stop)
    if running; then
        kill "$(cat "$PIDF")"
        for _ in $(seq 1 30); do running || break; sleep 1; done
        echo "stopped"
    else
        echo "not running"
    fi
    rm -f "$PIDF"
    ;;
status)
    if running; then
        echo "running: model '$(cat "$WHICHF" 2>/dev/null || echo normal)' (process $(cat "$PIDF")), port $PORT, health: $(curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)"
    else
        echo "not running"
    fi
    mem
    ;;
*)
    echo "usage: inkling-196k start [uncensored] | stop | status"
    exit 1
    ;;
esac
