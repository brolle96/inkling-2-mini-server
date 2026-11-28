#!/bin/bash
# Start (or restart) a temporary TEST server with the TokenWing engine (ROCm build, AMD card) on the AI server.
# It listens on 127.0.0.1:9941 only, like the other test scripts.
#
# Run it ON the server, piped over SSH from the Mac:
#   ssh root@SERVER 'bash -s -- <context> [extra flags...]' < bench/start-tokenwing.sh
#   ssh root@SERVER 'bash -s -- stop' < bench/start-tokenwing.sh
#   ssh root@SERVER 'bash -s -- mem'  < bench/start-tokenwing.sh
#
# Environment overrides:
#   BIN      server binary (default /ai/tokenwing/build-hip/bin/llama-server, ROCm only;
#            /ai/tokenwing/build-dl/bin/llama-server has ROCm and CUDA together: devices ROCm0 and CUDA0)
#   MODEL    a TokenWing model file (default: the repacked 3-bit file)
#   PROFILE  basic = only what streaming needs; full = the flag set of TokenWing's own Ling command, adapted
#            (no CUDA-only parts, no data that our file does not carry), plus its flags for this model family
#   THREADS  processor threads (default 6)
#   RAMFREE  system memory TokenWing must leave free (default 2GiB)
#   MEMMAX   memory limit of the test server in MiB (default: all system memory minus 3 GiB)
#   WAIT     seconds to wait for the load (default 900)
# Flags given after the context are added last, so they override the profile.
#
# The engine cannot send data out: the build has no HTTPS support, and DO_NOT_TRACK=1 is set as well.

BIN=${BIN:-/ai/tokenwing/build-hip/bin/llama-server}
MODEL=${MODEL:-/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS.tokenwing.gguf}
PROFILE=${PROFILE:-full}
THREADS=${THREADS:-6}
RAMFREE=${RAMFREE:-2GiB}
WAIT=${WAIT:-900}
MEMMAX=${MEMMAX:-$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 - 3072 ))}
export DO_NOT_TRACK=1
[ -f /etc/profile.d/rocm.sh ] && source /etc/profile.d/rocm.sh
[ -f /etc/profile.d/cuda.sh ] && source /etc/profile.d/cuda.sh
AMD_SYS=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)
PORT=9941
DIR=/ai/llama.cpp-vkfix/test-logs
LOG=$DIR/tw1.log
PIDF=$DIR/tw1.pid
mkdir -p $DIR

mem() {
    echo "$1: NVIDIA $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) of 5758 MiB | AMD $(( $(cat "$AMD_SYS/mem_info_vram_used") / 1048576 )) of 16368 MiB | AMD overflow into system RAM $(( $(cat "$AMD_SYS/mem_info_gtt_used") / 1048576 )) MiB | process RAM $(( $(ps -o rss= -p "$(cat $PIDF 2>/dev/null)" 2>/dev/null || echo 0) / 1024 )) MiB | system: $(free -m | awk 'NR==2 {printf "used %d, file cache %d, available %d MiB", $3, $6, $7}')"
}

stop() {
    if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
        kill "$(cat $PIDF)"
        for _ in $(seq 1 60); do kill -0 "$(cat $PIDF)" 2>/dev/null || break; sleep 1; done
    fi
    if pgrep -f "[l]lama-server .*--port $PORT" > /dev/null; then
        pkill -f "[l]lama-server .*--port $PORT"
        for _ in $(seq 1 60); do pgrep -f "[l]lama-server .*--port $PORT" > /dev/null || break; sleep 1; done
    fi
}

if [ "$1" = "stop" ]; then stop; echo "test server stopped"; exit 0; fi
if [ "$1" = "mem" ]; then mem "now"; sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -i -E ' E |error|fail|out of memory|abort' | tail -4 | cut -c1-200; exit 0; fi

CTX=$1; shift
stop
if pgrep -x llama-server > /dev/null; then
    echo "another llama-server is running. Stop it first:"
    pgrep -a -x llama-server | cut -c1-110
    exit 1
fi

FLAGS=(--moe-stream model --moe-stream-ram-free "$RAMFREE")
if [ "$PROFILE" = full ]; then
    FLAGS+=(
        --moe-stream-overlap 1 --moe-stream-pred-shared 1 --moe-stream-chunk-prefetch 512
        --moe-stream-gpu-waves 512 --moe-stream-io-wake chunk --moe-stream-promote 1 --moe-stream-guess-cap 2
        --moe-stream-policy decay --moe-stream-prompt-end recency --moe-stream-cpu-skip-zero 1
        --moe-stream-fused-route 1 --moe-stream-cpu-fuse 1 --moe-stream-gpu-share-q8 1
        --moe-stream-cpu-dispatch 1 --moe-stream-plan 1 --moe-stream-drop-stale 1 --moe-stream-needed-early 1
        --moe-stream-lookahead 2 --moe-stream-guess-combined 1 --moe-stream-proj-ready 1 --moe-stream-wordstart 2
        --moe-stream-protect-named 1 --moe-stream-guess-inflight 4 --moe-stream-vram-free 200MiB
        --moe-stream-gpu-skip-zero 1 --moe-stream-vram-follow 1 --moe-stream-vram-parallel 1
        --moe-stream-vram-copyback 1 --moe-stream-async-h2d 0 --moe-stream-layer-major 1 --moe-stream-wave-plan 1
        --moe-stream-read-ahead 1 --moe-stream-idle-load 2 --moe-stream-window 1 --moe-stream-vram-end-fill 1
        --moe-stream-prompt-defer 1 --moe-stream-gpu-wave-skip-zero 1 --moe-stream-prompt-split 1
        --moe-stream-vram-lend-prompt 1 --moe-stream-cpu-down-scale 1 --moe-stream-cpu-topk 1
        --moe-stream-cpu-q8-tiled 1 --moe-stream-cpu-fa 1 --moe-stream-cpu-mmid-merge 1 --moe-stream-cpu-iqk 8
        --moe-stream-ple-late 1 --moe-stream-hc-share 1 --moe-stream-rs-window 1 --moe-stream-rs-inplace 1
    )
fi

T0=$(date +%s)
setsid nohup systemd-run --scope -q -p MemoryMax=${MEMMAX}M -p MemorySwapMax=0 -- \
    "$BIN" --host 127.0.0.1 --port $PORT -m "$MODEL" --alias test-model \
    --load-mode dio -fit off -ngl 99 -c "$CTX" -ctk q8_0 -ctv q8_0 -np 1 -t "$THREADS" -b 2048 -ub 2048 \
    --cache-ram 0 --ctx-checkpoints 2 --jinja --reasoning-format deepseek \
    "${FLAGS[@]}" "$@" > $LOG 2>&1 < /dev/null &
echo $! > $PIDF
echo 900 > /proc/$(cat $PIDF)/oom_score_adj 2>/dev/null

STATE=starting
for _ in $(seq 1 $(( WAIT / 2 ))); do
    if ! kill -0 "$(cat $PIDF)" 2>/dev/null; then STATE=FAILED-TO-START; break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"'; then STATE=ready; break; fi
    sleep 2
done
echo "TokenWing, profile $PROFILE, context $CTX: $STATE after $(( $(date +%s) - T0 )) s"
if [ "$STATE" != ready ]; then
    sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -v "^$" | tail -25 | cut -c1-240
    exit 1
fi
mem "after load"
echo "--- the engine's own plan and warnings (from the log) ---"
sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -E "llama_moe_stream:|moe-stream|W |E " | grep -v "loading: experts into RAM [1-9]0 %" | cut -c1-230 | head -60
