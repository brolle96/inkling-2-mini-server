# Runs on the server: latency of direct (uncached) random reads of expert-sized pieces from a model file, at several queue depths.
# usage: ssdlat.py FILE [seconds per case]
import mmap, os, random, sys, threading, time
path = sys.argv[1]; dur = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
size = os.path.getsize(path)
def run(nthreads, nbytes, group):
    # group: how many reads an "expert" needs (3 = gate, up, down at three places; 1 = one piece of the same total size)
    lat = []; lock = threading.Lock(); stop = time.time() + dur
    def worker(seed):
        rnd = random.Random(seed)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        buf = mmap.mmap(-1, nbytes)
        mine = []
        while time.time() < stop:
            off = rnd.randrange(0, (size - nbytes) // 4096) * 4096
            t0 = time.perf_counter()
            os.preadv(fd, [buf], off)
            mine.append(time.perf_counter() - t0)
        os.close(fd)
        with lock: lat.extend(mine)
    th = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    t0 = time.time()
    for t in th: t.start()
    for t in th: t.join()
    el = time.time() - t0
    lat.sort()
    n = len(lat)
    print("  %d reads at once, %7.3f MiB each: %6.0f us median, %6.0f us 90%%, %5.2f GiB/s in all" % (
        nthreads, nbytes / 2**20, lat[n // 2] * 1e6, lat[int(n * 0.9)] * 1e6, n * nbytes / el / 2**30))
for nb in (921600, 1228800, 3072000, 12 * 2**20):
    for q in (1, 3, 8):
        run(q, nb, 1)
