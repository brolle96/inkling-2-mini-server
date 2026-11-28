"""Runs ON the server: compact listing of the steps (graph nodes) of the last token in a llama-server log made
with GGML_SCHED_DEBUG=2 and -v. Used to see which steps a layer consists of before merging some of them.

  1. start the test server with the debug switch:   GGML_SCHED_DEBUG=2 ... bash -s -- 8192 -v   (bench/start-test.sh)
  2. write a few tokens (bench/bench.py --gen 3 --funcs 2)
  3. on the server:  sed 's/\x1b\[[0-9;]*m//g' /ai/llama.cpp-vkfix/test-logs/t1.log > /tmp/graph.clean
  4. python3 -I graph_layer.py /tmp/graph.clean                  layer markers with their node numbers
     python3 -I graph_layer.py /tmp/graph.clean 352 460          the nodes in that range, with their inputs
"""
import re
import sys

path = sys.argv[1]
lines = open(path, errors="replace").read().split("\n")
start = max(i for i, l in enumerate(lines) if "SPLIT #1" in l)
node_re = re.compile(r"node #\s*(\d+) \(\s*([A-Z_0-9]+)\):\s*(.*?) \(\s*(\d+)K\) \[(\w*)\s*\] use=(\d+),c=(\d+):(.*)")
src_re = re.compile(r"D\s+(.*?) \(\s*(\d+)K\) \[\s*(\w*)\s*\]")
nodes = []
for l in lines[start + 1:]:
    if "SPLIT #" in l:
        break
    m = node_re.search(l)
    if not m:
        continue
    srcs = [(s.group(1).strip(), int(s.group(2))) for s in src_re.finditer(m.group(8))]
    nodes.append((int(m.group(1)), m.group(2), m.group(3).strip(), int(m.group(4)), int(m.group(6)), srcs))

if len(sys.argv) < 4:
    print("nodes in the last graph:", len(nodes))
    for n in nodes:
        if re.search(r"(l_out|ffn_inp|attn_out|ffn_out|result|kqv_out)", n[2]):
            print("  #%d %s %s" % (n[0], n[1], n[2]))
    sys.exit(0)

a, b = int(sys.argv[2]), int(sys.argv[3])
for n in nodes:
    if a <= n[0] <= b:
        print("#%-5d %-13s %-28s %4dK use=%d  <- %s" % (n[0], n[1], n[2][:28], n[3], n[4],
              ", ".join("%s(%dK)" % (s[0][:24], s[1]) for s in n[5])))
