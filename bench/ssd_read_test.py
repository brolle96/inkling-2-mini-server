"""Measure how fast the SSD can feed parts of a model file to a program. Read-only, runs ON the server.
Reads straight from the drive (O_DIRECT), so the system's file cache is neither used nor filled.
The 2 MiB case is what an expert-streaming engine does (one expert per read); 128 KiB is roughly what a
memory-mapped file gets through read-ahead; 4 KiB is one row block of the lookup table.

  ssh root@SERVER 'python3 -I - /path/to/big-file.gguf' < bench/ssd_read_test.py
"""
import mmap
import os
import random
import sys
import threading
import time

path = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
size = os.path.getsize(path)
MiB = 1048576


def run(block, threads, sequential=False):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    stop = time.time() + secs
    done = [0] * threads
    span = (size - block) // 4096

    def work(i):
        buf = mmap.mmap(-1, block)  # page-aligned, as O_DIRECT needs
        rnd = random.Random(1234 + i)
        pos = (size // threads * i) // 4096 * 4096
        n = 0
        while time.time() < stop:
            off = pos if sequential else rnd.randrange(span) * 4096
            if os.preadv(fd, [buf], off) != block:
                break
            n += 1
            pos += block
            if pos + block > size:
                pos = 0
        done[i] = n

    t0 = time.time()
    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.time() - t0
    os.close(fd)
    n = sum(done)
    return n * block / MiB / dt, n / dt


print("file: %s (%.1f GiB), %.0f s per case" % (os.path.basename(path), size / MiB / 1024, secs))
print("%-34s %10s %12s" % ("case", "MiB/s", "reads/s"))
for label, block, threads, seq in [
    ("in order, 8 MiB, 1 reader", 8 * MiB, 1, True),
    ("in order, 8 MiB, 4 readers", 8 * MiB, 4, True),
    ("random 2 MiB, 1 reader", 2 * MiB, 1, False),
    ("random 2 MiB, 4 readers", 2 * MiB, 4, False),
    ("random 2 MiB, 16 readers", 2 * MiB, 16, False),
    ("random 2 MiB, 32 readers", 2 * MiB, 32, False),
    ("random 128 KiB, 1 reader", 128 * 1024, 1, False),
    ("random 128 KiB, 6 readers", 128 * 1024, 6, False),
    ("random 128 KiB, 32 readers", 128 * 1024, 32, False),
    ("random 4 KiB, 1 reader", 4096, 1, False),
    ("random 4 KiB, 32 readers", 4096, 32, False),
]:
    mibs, rps = run(block, threads, seq)
    print("%-34s %10.0f %12.0f" % (label, mibs, rps))
