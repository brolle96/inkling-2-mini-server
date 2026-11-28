#!/bin/bash
# Start (or restart) the temporary TEST llama-server on the AI server.
# It listens on 127.0.0.1:9941 only and does not touch the main server on 9931.
#
# Run it ON the server, piped over SSH from the Mac:
#   ssh root@SERVER 'bash -s -- <context> [extra llama-server flags...]' < bench/start-test.sh
#   ssh root@SERVER 'bash -s -- stop' < bench/start-test.sh
#
# Environment overrides: BIN (server binary), MODEL (gguf file), SPLIT ("-ts" value), DEVICES,
# LOAD_MODE ("--load-mode" value, default none; use mmap for models bigger than memory).
# Other variables given on the same line reach the server too, for example LLAMA_LAYER_DEVICES=18-22:CUDA0.

DIR=/ai/llama.cpp-vkfix
BIN=${BIN:-$DIR/build-cuda-vulkan/bin/llama-server}
MODEL=${MODEL:-/ai/models/Inkling-2-Mini-UD-Q4_K_M.gguf}
# Show Vulkan only the AMD card's driver. The order in which the two cards are numbered changes between boots
# (seen 2026-11-28: Vulkan0/Vulkan1 swapped after a restart). With this the AMD card is always Vulkan0 and the
# NVIDIA card is only reachable as CUDA0.
export VK_DRIVER_FILES=${VK_DRIVER_FILES-/usr/share/vulkan/icd.d/radeon_icd.x86_64.json}
DEVICES=${DEVICES:-CUDA0,Vulkan0}
SPLIT=${SPLIT:-6,43}
LOAD_MODE=${LOAD_MODE:-none}
# the AMD card's status files, found by vendor id (card0/card1 also swap between boots)
AMD_SYS=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)
PORT=9941
LOG=$DIR/test-logs/t1.log
PIDF=$DIR/test-logs/t1.pid
mkdir -p $DIR/test-logs

mem() {
    echo "$1: NVIDIA $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) of 5758 MiB usable | AMD $(( $(cat "$AMD_SYS/mem_info_vram_used") / 1048576 )) of 16368 MiB | AMD overflow into system RAM $(( $(cat "$AMD_SYS/mem_info_gtt_used") / 1048576 )) MiB | process RAM $(( $(ps -o rss= -p "$(cat $PIDF 2>/dev/null)" 2>/dev/null || echo 0) / 1024 )) MiB"
}

stop() {
    if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
        kill "$(cat $PIDF)"
        for _ in $(seq 1 30); do kill -0 "$(cat $PIDF)" 2>/dev/null || break; sleep 1; done
    fi
    # also stop any test server left over from an earlier run on this port (the bracket keeps
    # the pattern from matching this script's own command line)
    if pgrep -f "[l]lama-server --host 127.0.0.1 --port $PORT" > /dev/null; then
        pkill -f "[l]lama-server --host 127.0.0.1 --port $PORT"
        for _ in $(seq 1 30); do pgrep -f "[l]lama-server --host 127.0.0.1 --port $PORT" > /dev/null || break; sleep 1; done
    fi
}

if [ "$1" = "stop" ]; then stop; echo "test server stopped"; exit 0; fi
if [ "$1" = "mem" ]; then mem "now"; sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -i -E ' E |error|fail|out of memory' | tail -4 | cut -c1-200; exit 0; fi

CTX=$1; shift
stop
setsid nohup "$BIN" --host 127.0.0.1 --port $PORT -m "$MODEL" --alias test-model \
    --device "$DEVICES" -ts "$SPLIT" -ngl all --split-mode layer \
    -c "$CTX" -ctk q8_0 -ctv q8_0 -fa on --load-mode "$LOAD_MODE" \
    -t 6 -tb 20 -b 512 -ub 512 --jinja --parallel 1 "$@" > $LOG 2>&1 < /dev/null &
echo $! > $PIDF

STATE=starting
for _ in $(seq 1 150); do
    if ! kill -0 "$(cat $PIDF)" 2>/dev/null; then STATE=FAILED-TO-START; break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"'; then STATE=ready; break; fi
    sleep 2
done
echo "context $CTX: $STATE"
if [ "$STATE" != ready ]; then
    sed 's/\x1b\[[0-9;]*m//g' $LOG | tail -10 | cut -c1-220
    exit 1
fi
mem "after load"
