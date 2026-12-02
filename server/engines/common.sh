# Shared by the engine starters in /ai/engines (sourced, not run).
#
# The router (llama-server in router mode) starts a starter instead of its own binary when a menu entry in
# /ai/models/models.ini says "engine = /ai/engines/<starter>". The starter prepares the machine and then replaces
# itself with the engine (exec), so the router talks to the engine directly.
#
# stdout belongs to the router: it reads its commands from there ("cmd_child_to_router:state:..."). Everything in
# a starter therefore writes to stderr only.

say() { echo "[$(basename "$0")] $*" >&2; }

amd_dir() {
    local c
    for c in /sys/class/drm/card*/device; do
        [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && { echo "$c"; return; }
    done
}

# full-performance mode (card clocks held high); the boot service ai-perf-mode normally has it on already
perf_on() {
    local d
    d=$(amd_dir)
    if [ -n "$d" ] && [ "$(cat "$d/power_dpm_force_performance_level" 2>/dev/null)" != manual ]; then
        say "full-performance mode was off, switching it on"
        /usr/bin/bash /ai/models/perf-mode on >&2 2>&1 || say "perf-mode on failed"
    fi
}

# Memory in use on each card when no model is loaded (measured 2 Dec 2026 with only the router running) plus room
# for noise. A model that is still releasing its memory, or a launcher or test server holding the cards, is above.
AMD_IDLE_MAX_MIB=${AMD_IDLE_MAX_MIB:-1024}
NV_IDLE_MAX_MIB=${NV_IDLE_MAX_MIB:-512}

# wait until the cards are free: the model the router just stopped may still be giving back its memory
wait_cards_empty() {
    local d amd nv i
    d=$(amd_dir)
    for i in $(seq 1 30); do
        amd=$(( $(cat "$d/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 ))
        nv=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        nv=${nv:-0}
        if [ "$amd" -lt "$AMD_IDLE_MAX_MIB" ] && [ "$nv" -lt "$NV_IDLE_MAX_MIB" ]; then
            [ "$i" -gt 1 ] && say "cards free after $((i - 1)) s"
            return 0
        fi
        sleep 1
    done
    say "the cards are still in use after 30 s (AMD $amd MiB, NVIDIA $nv MiB), not starting. Running llama-server processes:"
    pgrep -a -x llama-server | cut -c1-160 >&2
    return 1
}
