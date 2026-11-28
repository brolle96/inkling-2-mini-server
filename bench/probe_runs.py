"""Runs ON the server, next to a running test server (bench/start-test.sh).
Runs the fixed speed test several times and, while each run is writing, samples the processor speed of the
busiest server threads and the state of both cards. Prints one line per run, so fast and slow runs can be
compared. Read-only: changes no settings. This is the tool that found the AMD clock flipping on 2026-11-28.

Copy it and bench.py to the server first, then run it there:
  ssh root@SERVER 'cat > /ai/llama.cpp-vkfix/test-logs/bench.py' < bench/bench.py
  ssh root@SERVER 'cat > /ai/llama.cpp-vkfix/test-logs/probe_runs.py' < bench/probe_runs.py
  ssh root@SERVER 'python3 -I /ai/llama.cpp-vkfix/test-logs/probe_runs.py <runs> <tokens per run>'
"""
import glob
import os
import re
import subprocess
import sys
import threading
import time

T = "/ai/llama.cpp-vkfix/test-logs"
PID = int(open(T + "/t1.pid").read())
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 256

AMD = None
for c in glob.glob("/sys/class/drm/card?/device"):
    try:
        if open(c + "/vendor").read().strip() == "0x1002":
            AMD = c
    except OSError:
        pass
HW = glob.glob(AMD + "/hwmon/hwmon*")[0]


def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return ""


samples = []  # (time, top thread cpu, its MHz, its share, 2nd cpu, 2nd MHz, 2nd share, amd MHz, amd busy, amd W, nv busy, nv W)
stop = False
nv = {"busy": 0.0, "w": 0.0}


def nv_loop():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.gr",
                          "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if stop:
            break
        f = line.split(", ")
        try:
            nv["busy"], nv["w"] = float(f[0]), float(f[1])
        except (ValueError, IndexError):
            pass
    p.kill()


def sampler():
    prev = {}
    last = time.time()
    while not stop:
        time.sleep(0.1)
        now = time.time()
        cur = {}
        for d in glob.glob("/proc/%d/task/*" % PID):
            s = rd(d + "/stat")
            if not s:
                continue
            f = s[s.rindex(")") + 2:].split()
            cur[d] = (int(f[11]) + int(f[12]), int(f[36]))  # utime+stime in ticks, last cpu
        dt = now - last
        last = now
        use = sorted(((cur[d][0] - prev.get(d, cur[d])[0]) / 100.0 / dt, cur[d][1]) for d in cur)
        use.reverse()
        prev = cur
        top = use[:2] + [(0.0, 0)] * (2 - len(use[:2]))
        mhz = [int(rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % c) or 0) // 1000 for _, c in top]
        amd_mhz = int(rd(HW + "/freq1_input") or 0) // 1000000
        amd_busy = int(rd(AMD + "/gpu_busy_percent") or 0)
        amd_w = int(rd(HW + "/power1_average") or rd(HW + "/power1_input") or 0) / 1e6
        vram = int(rd(AMD + "/mem_info_vram_used") or 0) >> 20
        gtt = int(rd(AMD + "/mem_info_gtt_used") or 0) >> 20
        samples.append((now, top[0][1], mhz[0], top[0][0], top[1][1], mhz[1], top[1][0],
                        amd_mhz, amd_busy, amd_w, nv["busy"], nv["w"], vram, gtt))


threading.Thread(target=sampler, daemon=True).start()
threading.Thread(target=nv_loop, daemon=True).start()


def avg(rows, i):
    return sum(r[i] for r in rows) / len(rows) if rows else 0.0


print("run | write tok/s | main thread: core, MHz, busy | 2nd thread: core, MHz, busy | AMD MHz, busy, W | NVIDIA busy, W | AMD memory MiB, overflow MiB")
p = subprocess.Popen([sys.executable, "-I", "-u", T + "/bench.py", "--port", "9941", "--runs", str(RUNS), "--gen", str(GEN)],
                     stdout=subprocess.PIPE, text=True)
t_prev = time.time()
for line in p.stdout:
    t_now = time.time()
    m = re.match(r"run (\d+): read (\d+) tokens at ([0-9.]+) tok/s \| wrote (\d+) tokens at ([0-9.]+)", line)
    if m:
        pn, ps, gn, gs = int(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5))
        t_write = t_now - gn / gs  # the writing phase is the end of the run
        rows = [r for r in samples if t_write + 0.3 <= r[0] <= t_now - 0.1]
        cores = sorted(set(r[1] for r in rows))
        print("%3s | %5.1f | %s %4.0f MHz %3.0f%% | %s %4.0f MHz %3.0f%% | %4.0f MHz %3.0f%% %3.0f W | %3.0f%% %3.0f W | %5d %4d" % (
            m.group(1), gs, ",".join(map(str, cores)), avg(rows, 2), 100 * avg(rows, 3),
            ",".join(map(str, sorted(set(r[4] for r in rows)))), avg(rows, 5), 100 * avg(rows, 6),
            avg(rows, 7), avg(rows, 8), avg(rows, 9), avg(rows, 10), avg(rows, 11),
            max([r[12] for r in rows] or [0]), max([r[13] for r in rows] or [0])))
        sys.stdout.flush()
    t_prev = t_now
stop = True
time.sleep(0.4)
