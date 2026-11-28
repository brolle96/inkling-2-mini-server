#!/usr/bin/env python3
"""Realistic writing-speed test for one llama-server instance (Python standard library only).

Unlike bench.py (one very repetitive prompt, fully predictable sampling), this sends
real chat requests with the sampling the model's publisher recommends
(temperature 1.0, no truncation). It is the fairer test for draft models.

Run it ON the server, piped over SSH from the Mac:

    ssh root@SERVER 'python3 -I - --port 9941' < bench/bench_chat.py
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

TASKS = [
    ("code", "Write a Python module that implements an LRU cache class with get, put and a maximum size, "
             "plus pytest tests for it. Reply with the code only."),
    ("edit", "Here is a function:\n\n"
             "def load_users(path):\n"
             "    f = open(path)\n"
             "    data = f.read()\n"
             "    users = []\n"
             "    for line in data.split('\\n'):\n"
             "        parts = line.split(',')\n"
             "        users.append({'name': parts[0], 'age': int(parts[1])})\n"
             "    return users\n\n"
             "Rewrite it so it closes the file, skips blank or malformed lines, and has type hints. "
             "Then list the changes you made."),
    ("explain", "Explain in plain language how a hash map works and when you would choose a tree-based map "
                "instead. About 300 words."),
]


def read_key(path):
    if not path:
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    return None


def post(port, body, key, timeout):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return data, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--model", default="test-model")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seeds", default="7,8", help="comma separated; each task runs once per seed")
    ap.add_argument("--label", default="")
    ap.add_argument("--show", action="store_true", help="print the start of each answer")
    ap.add_argument("--temperature", type=float, default=1.0, help="randomness; 1.0 is the publisher's default")
    a = ap.parse_args()

    key = read_key(a.key_file)
    seeds = [int(s) for s in a.seeds.split(",")]
    try:
        post(a.port, {"model": a.model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}, key, 900)
    except urllib.error.HTTPError as e:
        print(f"ERROR: server answered HTTP {e.code}: {e.read()[:300]!r}")
        sys.exit(1)

    total_tokens, total_ms = 0, 0.0
    for name, prompt in TASKS:
        toks, ms, dn, da = 0, 0.0, 0, 0
        first = ""
        for seed in seeds:
            body = {
                "model": a.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": a.max_tokens,
                "temperature": a.temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                "seed": seed, "cache_prompt": False, "stream": False,
            }
            data, _ = post(a.port, body, key, 1800)
            t = data.get("timings", {})
            if "predicted_n" not in t:
                print("ERROR: no timings in the answer. Keys:", sorted(data.keys()))
                sys.exit(1)
            toks += t["predicted_n"]
            ms += t["predicted_ms"]
            dn += t.get("draft_n", 0) or 0
            da += t.get("draft_n_accepted", 0) or 0
            if not first:
                msg = data["choices"][0]["message"]
                first = (msg.get("content") or msg.get("reasoning_content") or "")[:110]
        draft = f" | draft guesses kept: {da} of {dn}" if dn else ""
        print(f"{name:8} wrote {toks} tokens at {toks / (ms / 1000):.1f} tok/s{draft}")
        if a.show:
            print(f"         starts: {first!r}")
        total_tokens += toks
        total_ms += ms
    print(f"RESULT {a.label or 'unnamed'}: overall write {total_tokens / (total_ms / 1000):.1f} tok/s")


if __name__ == "__main__":
    main()
