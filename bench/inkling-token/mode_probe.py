# Runs on the server: N requests in a row; for each the ms per token, the CPU time of the server's busiest thread,
# the cores it ran on with their clock, and the clocks of both cards. Looks for what differs in slow requests.
import glob, json, os, subprocess, sys, threading, time, urllib.request
port = int(sys.argv[1]) if len(sys.argv) > 1 else 9941
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ntok = int(sys.argv[3]) if len(sys.argv) > 3 else 200
pid = int(open("/ai/llama.cpp-vkfix/test-logs/t1.pid").read()) if port == 9941 else int(subprocess.check_output(["pgrep", "-f", "llama-server.*--port %d" % port]).split()[0])
hdr = {"Content-Type": "application/json"}
if os.environ.get("KEYFILE"):
    for line in open(os.environ["KEYFILE"]):
        line = line.strip()
        if line and not line.startswith("#"):
            hdr["Authorization"] = "Bearer " + line
            break
code = "".join("def scale_value_%d(x, factor=%d):\n    \"\"\"Multiply x by factor and clamp the result to %d.\"\"\"\n    result = x * factor\n    if result > %d:\n        return %d\n    return result\n\n\n" % (i, i + 2, 100 + 7*i, 100 + 7*i, 100 + 7*i) for i in range(150))
msgs = [{"role": "system", "content": "You are a coding agent. Project file:\n\n```python\n" + code + "```"},
        {"role": "user", "content": "Write a Python class RateLimiter with a token-bucket algorithm, thread safety, type hints, docstrings and unittest tests. Only code."}]
amd = [c for c in glob.glob("/sys/class/drm/card?/device") if open(c + "/vendor").read().strip() == "0x1002"][0]
def rd(p):
    try: return open(p).read()
    except Exception: return ""
def amd_clk():
    cur = [l for l in rd(amd + "/pp_dpm_sclk").splitlines() if "*" in l]
    f1 = glob.glob(amd + "/hwmon/hwmon*/freq1_input")
    return (cur[0].split()[1] if cur else "?") + "/" + (str(int(rd(f1[0]) or 0) // 1000000) if f1 else "?")
def threads():
    out = {}
    for t in os.listdir("/proc/%d/task" % pid):
        f = rd("/proc/%d/task/%s/stat" % (pid, t)).rsplit(") ", 1)
        if len(f) == 2:
            p = f[1].split(); out[t] = (int(p[11]) + int(p[12]), int(p[36]))
    return out
def run(extra, n):
    body = {"messages": msgs, "max_tokens": n, "cache_prompt": True, "stream": False}; body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), hdr)
    return json.loads(urllib.request.urlopen(req, timeout=900).read())["timings"]
run({"temperature": 0}, 8)
hz = os.sysconf("SC_CLK_TCK")
for r in range(reps):
    t0 = threads(); samples = []; stop = [False]
    def watch():
        while not stop[0]:
            th = threads()
            busy = max(th, key=lambda k: th[k][0] - t0.get(k, (0, 0))[0])
            cpu = th[busy][1]
            samples.append((cpu, int(rd("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % cpu) or 0) // 1000))
            time.sleep(0.25)
    w = threading.Thread(target=watch); w.start()
    wall = time.time(); t = run({"seed": 1}, ntok); wall = time.time() - wall
    stop[0] = True; w.join()
    t1 = threads()
    busy = max(t1, key=lambda k: t1[k][0] - t0.get(k, (0, 0))[0])
    cpu_ms = (t1[busy][0] - t0.get(busy, (0, 0))[0]) * 1000.0 / hz
    others = sum(t1[k][0] - t0.get(k, (0, 0))[0] for k in t1 if k != busy) * 1000.0 / hz
    cores = sorted(set(c for c, f in samples))
    fr = [f for c, f in samples]
    nv = subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.gr,clocks.mem", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    ms = 1000.0 / t["predicted_per_second"]
    print("  %2d: %.3f ms/token %s | main thread %4.1f ms CPU per token (other threads %.2f) on cores %s at %d-%d MHz | AMD %s MHz | NVIDIA %s" % (
        r, ms, "SLOW" if ms > 15.85 else "    ", cpu_ms / t["predicted_n"], others / t["predicted_n"], cores, min(fr) if fr else 0, max(fr) if fr else 0, amd_clk(), nv))
