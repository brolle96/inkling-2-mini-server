"""Runs ON the server, next to a running test server (bench/start-test.sh).
One long generation with streaming; prints, per time slice, the write speed and the AMD card's clock, power,
load and temperature, so mode switches inside one generation become visible.

Optional actions at given seconds change AMD card settings while it runs (they stay changed afterwards):
  "12:level=manual"  "12.2:sclk=2"  "25:profile=5"  "0.2:level=auto"

  ssh root@SERVER 'cat > /ai/llama.cpp-vkfix/test-logs/timeline.py' < bench/timeline.py
  ssh root@SERVER 'python3 -I -u /ai/llama.cpp-vkfix/test-logs/timeline.py <tokens> <slice seconds> [second:action ...]'
"""
import glob
import json
import sys
import threading
import time
import urllib.request

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SLICE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
ACTIONS = []
for a in sys.argv[3:]:
    t, act = a.split(":", 1)
    ACTIONS.append((float(t), act))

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
    except OSError as e:
        return ""


def wr(p, v):
    try:
        open(p, "w").write(v)
        return "ok"
    except OSError as e:
        return "FAILED: %s" % e


def act(a):
    k, v = a.split("=", 1)
    if k == "level":
        return wr(AMD + "/power_dpm_force_performance_level", v)
    if k == "sclk":
        return wr(AMD + "/pp_dpm_sclk", v)
    if k == "mclk":
        return wr(AMD + "/pp_dpm_mclk", v)
    if k == "profile":
        return wr(AMD + "/pp_power_profile_mode", v)
    return "unknown action"


tok_times = []
samples = []
done = False


def sampler():
    while not done:
        time.sleep(0.1)
        star = [l for l in rd(AMD + "/pp_dpm_sclk").splitlines() if "*" in l]
        samples.append((time.time(), int(rd(HW + "/freq1_input") or 0) // 1000000,
                        int(rd(HW + "/power1_average") or rd(HW + "/power1_input") or 0) / 1e6,
                        int(rd(AMD + "/gpu_busy_percent") or 0),
                        int(rd(HW + "/temp2_input") or 0) // 1000,
                        star[0].split(":")[0] if star else "?",
                        int(rd(HW + "/freq2_input") or 0) // 1000000))


threading.Thread(target=sampler, daemon=True).start()
body = json.dumps({"prompt": "Write a very long and detailed Python module with many helper functions for text processing.\n\n```python\n",
                   "n_predict": N, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False,
                   "ignore_eos": True, "stream": True}).encode()
req = urllib.request.Request("http://127.0.0.1:9941/completion", data=body, headers={"Content-Type": "application/json"})
t0 = time.time()
pending = sorted(ACTIONS)
print("level at start: %s | profile: %s" % (rd(AMD + "/power_dpm_force_performance_level"),
      [l.split()[1] for l in rd(AMD + "/pp_power_profile_mode").splitlines() if "*" in l.split(":")[0]]))
print(" sec | write tok/s | AMD core MHz (min-max) | W | busy | hot spot C | level | memory MHz")
next_slice = t0 + SLICE
with urllib.request.urlopen(req, timeout=1800) as r:
    for line in r:
        now = time.time()
        if line.startswith(b"data: "):
            tok_times.append(now)
        while pending and now - t0 >= pending[0][0]:
            t, a = pending.pop(0)
            print("  >>> at %.0f s: %s -> %s" % (t, a, act(a)))
        while now >= next_slice:
            lo = next_slice - SLICE
            n = sum(1 for t in tok_times if lo <= t < next_slice)
            rows = [s for s in samples if lo <= s[0] < next_slice]
            if rows:
                f = [s[1] for s in rows]
                print("%4.0f | %5.1f | %4.0f (%d-%d) | %3.0f | %3.0f%% | %d | %s | %d" % (
                    next_slice - t0, n / SLICE, sum(f) / len(f), min(f), max(f),
                    sum(s[2] for s in rows) / len(rows), sum(s[3] for s in rows) / len(rows),
                    rows[-1][4], "/".join(sorted(set(s[5] for s in rows))), rows[-1][6]))
            sys.stdout.flush()
            next_slice += SLICE
done = True
print("total: %d tokens in %.1f s = %.1f tok/s" % (len(tok_times), time.time() - t0, len(tok_times) / (time.time() - t0)))
