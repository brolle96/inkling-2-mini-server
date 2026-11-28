#!/bin/bash
# Start (or restart) a temporary TEST llama-server with Qwen3.8-Flash-Next on the AI server.
# It listens on 127.0.0.1:9941 only. Same idea as start-test.sh, but with the flags this model needs:
# the files stay memory-mapped and the big lookup table is read row by row (--load-mode mmap -lzm on).
# Never use --load-mode none with this model: the 27 GiB lookup table would be loaded whole.
#
# Run it ON the server, piped over SSH from the Mac:
#   ssh root@SERVER 'bash -s -- <context> [extra llama-server flags...]' < bench/start-qwen.sh
#   ssh root@SERVER 'bash -s -- stop' < bench/start-qwen.sh
#   ssh root@SERVER 'bash -s -- mem'  < bench/start-qwen.sh
#
# Environment overrides:
#   BIN      server binary (default: the untouched upstream build)
#   MODEL    part 1 of the model (default: the 3-bit UD-IQ3_XXS file)
#   DEVICES  default Vulkan0 (the AMD card alone); CUDA0,Vulkan0 or Vulkan0,CUDA0 for both cards
#   THREADS  processor threads for writing (default 6 = the fast cores)
#   KV       type of the context cache, for example q8_0 (default: not set, llama.cpp's own default)
#   PLE      another lookup table file for --ple, for example the 8-bit one (default: the file's own table)
#   WAIT     seconds to wait for the load (default 900)
#   NGL      value for -ngl (default: not set, so llama.cpp's automatic fit places the layers and experts;
#            with -ngl set by hand the fit is skipped and everything goes to the card)
#   MEMMAX   memory limit of the test server in MiB (default: all system memory minus 3 GiB)
#
# Two safety limits, added after a load took all system memory on 2026-11-28 and the kernel killed processes:
#   - RADV_PERFTEST=nogttspill: the AMD card may not overflow into system memory; an over-full load fails at once.
#   - the server runs in its own systemd scope with a memory limit and no swap, so only it is stopped if memory
#     runs out.
# Other variables given on the same line reach the server too, for example GGML_VK_PERF_LOGGER=1.

BIN=${BIN:-/ai/llama.cpp/build-cuda-vulkan/bin/llama-server}
MODEL=${MODEL:-/ai/models/Qwen3.8-Flash-Next-UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf}
# Show Vulkan only the AMD card's driver, so the AMD card is always Vulkan0 and the NVIDIA card only CUDA0.
export VK_DRIVER_FILES=${VK_DRIVER_FILES-/usr/share/vulkan/icd.d/radeon_icd.x86_64.json}
export RADV_PERFTEST=${RADV_PERFTEST-nogttspill}
DEVICES=${DEVICES:-Vulkan0}
MEMMAX=${MEMMAX:-$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 - 3072 ))}
THREADS=${THREADS:-6}
WAIT=${WAIT:-900}
AMD_SYS=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)
PORT=9941
DIR=/ai/llama.cpp-vkfix/test-logs
LOG=$DIR/q1.log
PIDF=$DIR/q1.pid
mkdir -p $DIR

mem() {
    echo "$1: NVIDIA $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) of 5758 MiB usable | AMD $(( $(cat "$AMD_SYS/mem_info_vram_used") / 1048576 )) of 16368 MiB | AMD overflow into system RAM $(( $(cat "$AMD_SYS/mem_info_gtt_used") / 1048576 )) MiB"
    echo "$1: process RAM $(( $(ps -o rss= -p "$(cat $PIDF 2>/dev/null)" 2>/dev/null || echo 0) / 1024 )) MiB | system: $(free -m | awk 'NR==2 {printf "used %d, file cache %d, available %d MiB", $3, $6, $7}') | swap used $(free -m | awk 'NR==3 {print $3}') MiB"
}

stop() {
    if [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null; then
        kill "$(cat $PIDF)"
        for _ in $(seq 1 60); do kill -0 "$(cat $PIDF)" 2>/dev/null || break; sleep 1; done
    fi
    # also stop any test server left on this port (the bracket keeps the pattern from matching this script)
    if pgrep -f "[l]lama-server --host 127.0.0.1 --port $PORT" > /dev/null; then
        pkill -f "[l]lama-server --host 127.0.0.1 --port $PORT"
        for _ in $(seq 1 60); do pgrep -f "[l]lama-server --host 127.0.0.1 --port $PORT" > /dev/null || break; sleep 1; done
    fi
}

if [ "$1" = "stop" ]; then stop; echo "test server stopped"; exit 0; fi
if [ "$1" = "mem" ]; then mem "now"; sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -i -E ' E |error|fail|out of memory|abort' | tail -4 | cut -c1-200; exit 0; fi

CTX=$1; shift
stop
# Never take the cards from a server that is not a test server (the daily server, inkling-196k).
if pgrep -x llama-server > /dev/null; then
    echo "another llama-server is running. Stop it first:"
    pgrep -a -x llama-server | cut -c1-110
    exit 1
fi

OPT=()
if [ -n "${KV:-}" ]; then OPT+=(-ctk "$KV" -ctv "$KV"); fi
if [ -n "${PLE:-}" ]; then OPT+=(--ple "$PLE"); fi
if [ -n "${NGL:-}" ]; then OPT+=(-ngl "$NGL"); fi

T0=$(date +%s)
setsid nohup systemd-run --scope -q -p MemoryMax=${MEMMAX}M -p MemorySwapMax=0 -- \
    "$BIN" --host 127.0.0.1 --port $PORT -m "$MODEL" --alias test-model \
    --device "$DEVICES" -c "$CTX" --load-mode mmap -lzm on \
    -t "$THREADS" -tb 20 -ub 512 --jinja --parallel 1 --reasoning-format deepseek \
    "${OPT[@]}" "$@" > $LOG 2>&1 < /dev/null &
echo $! > $PIDF
# if the whole system still runs out of memory, the test server is the first to go
echo 900 > /proc/$(cat $PIDF)/oom_score_adj 2>/dev/null

STATE=starting
for _ in $(seq 1 $(( WAIT / 2 ))); do
    if ! kill -0 "$(cat $PIDF)" 2>/dev/null; then STATE=FAILED-TO-START; break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"ok"'; then STATE=ready; break; fi
    sleep 2
done
echo "context $CTX on $DEVICES: $STATE after $(( $(date +%s) - T0 )) s"
if [ "$STATE" != ready ]; then
    sed 's/\x1b\[[0-9;]*m//g' $LOG | tail -15 | cut -c1-220
    exit 1
fi
mem "after load"
echo "--- where things were placed (from the log) ---"
sed 's/\x1b\[[0-9;]*m//g' $LOG | grep -E "offload|model buffer size|params_fit|fit_params|memory breakdown|KV buffer|compute buffer size|prefetch|lazy|moe|MoE|warn|W " | cut -c1-200 | tail -45
