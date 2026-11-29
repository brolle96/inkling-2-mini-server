#!/bin/bash
# Full-performance mode for the AI server: no power saving on the two cards or the processor.
# The settings themselves are lost at a restart of the computer; the boot service
# ai-perf-mode.service (server/ai-perf-mode.service) switches them on again at every start.
#
#   perf-mode on       hold everything at full speed
#   perf-mode off      back to the normal power-saving behaviour
#   perf-mode status   show the current state
#
# Why (measured 2026-11-28, numbers in bench/results.md):
#   AMD card clock   Left on "auto" the card picks either about 1,380 MHz or about 2,200 MHz for the very
#                    same work, at random, and Inkling writes at 48 or at 62 tok/s. The level "high" does NOT
#                    hold it. "manual" plus the top clock step does: 14 of 14 runs at 61.4-62.0 tok/s.
#   AMD card sleep   On "auto" the card switches off after 5 s without work and has to wake up for the next
#                    request. Kept awake here (also needed so the clock setting is not lost).
#   AMD other clocks Added 2026-11-29. "manual" plus the core clock leaves the card's fabric clock (between its
#                    processor cores and its memory), SoC clock and memory clock floating with the load: while
#                    DeepSeek V4.1 Flash wrote, the fabric clock sat at 1,444 of 2,051 MHz and the SoC clock at
#                    960 of 1,200 MHz. They are pinned at their top steps too, so that every clock of the card
#                    is at its maximum. Measured effect: none on DeepSeek's writing (17.4-17.8 / 18.4-18.8
#                    tok/s either way), about +3% on its reading; step timings taken with the card profiler
#                    are 1.5 times as fast and steadier, which is what misled an afternoon of measuring.
#   NVIDIA clock     Locking it high gives about +2.5% writing speed.
#   Processor        No measurable gain once the AMD card is steady; set anyway.

AMD=$(for c in /sys/class/drm/card?/device; do [ "$(cat "$c/vendor" 2>/dev/null)" = 0x1002 ] && echo "$c"; done | head -1)
NV_CLOCK=${NV_CLOCK:-2100,2100}   # the GTX 1660 SUPER then runs at about 1,900 MHz, its highest stock step

status() {
    echo "processor : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "AMD card  : sleep when idle = $(cat "$AMD/power/control") (on = never sleeps) | level = $(cat "$AMD/power_dpm_force_performance_level" 2>/dev/null || echo 'asleep, cannot read')"
    echo "            clock steps: $(tr '\n' ' ' < "$AMD/pp_dpm_sclk" 2>/dev/null)"
    echo "            fabric clock: $(tr '\n' ' ' < "$AMD/pp_dpm_fclk" 2>/dev/null)| SoC clock: $(tr '\n' ' ' < "$AMD/pp_dpm_socclk" 2>/dev/null)| memory clock: $(tr '\n' ' ' < "$AMD/pp_dpm_mclk" 2>/dev/null)"
    echo "NVIDIA    : clock now $(nvidia-smi --query-gpu=clocks.gr --format=csv,noheader) | keep driver loaded = $(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader)"
}

case "$1" in
on)
    # At boot the card drivers may not be ready yet: fail, and let the boot service try again.
    [ -n "$AMD" ] || { echo "AMD card not found yet"; exit 1; }
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g"; done
    echo on > "$AMD/power/control"
    # the card may be asleep: wait until its settings can be read again
    for _ in $(seq 1 40); do cat "$AMD/power_dpm_force_performance_level" > /dev/null 2>&1 && break; sleep 0.5; done
    echo manual > "$AMD/power_dpm_force_performance_level"
    TOP=$(tail -1 "$AMD/pp_dpm_sclk" | cut -d: -f1)
    echo "$TOP" > "$AMD/pp_dpm_sclk"
    # the card's other clocks at their top steps as well (fabric, SoC, memory); a card that lacks one of the files is fine
    for c in pp_dpm_fclk pp_dpm_socclk pp_dpm_mclk; do
        [ -f "$AMD/$c" ] && echo "$(tail -1 "$AMD/$c" | cut -d: -f1)" > "$AMD/$c" 2>/dev/null
    done
    nvidia-smi -pm 1 > /dev/null && nvidia-smi -lgc "$NV_CLOCK" > /dev/null || { echo "NVIDIA card not ready yet"; exit 1; }
    [ "$(cat "$AMD/power_dpm_force_performance_level" 2>/dev/null)" = manual ] || { echo "AMD card did not take the setting"; exit 1; }
    echo "full-performance mode is ON"
    status
    ;;
off)
    nvidia-smi -rgc > /dev/null
    nvidia-smi -pm 0 > /dev/null
    echo auto > "$AMD/power_dpm_force_performance_level" 2>/dev/null
    echo auto > "$AMD/power/control"
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo powersave > "$g"; done
    for g in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo balance_performance > "$g" 2>/dev/null; done
    echo "full-performance mode is OFF (normal power saving)"
    ;;
status)
    status
    ;;
*)
    echo "usage: perf-mode on | off | status"
    exit 1
    ;;
esac
