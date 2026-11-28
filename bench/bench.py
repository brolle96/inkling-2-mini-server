#!/usr/bin/env python3
"""Fixed speed test for one llama-server instance (Python standard library only).

It always sends the same prompt and asks for the same number of tokens, so the
numbers from different setups can be compared directly.

Run it ON the server, for example piped over SSH from the Mac:

    ssh root@SERVER 'python3 -I - --port 33347 --key-file /ai/models/api-keys.txt' < bench/bench.py

Prints two speeds in tokens per second:
  read  = how fast the model takes in the prompt
  write = how fast it produces new text
The API key is read from the key file on the server and is never printed.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


def build_prompt(n_funcs):
    """A fixed, code-like prompt. Same text every time for the same n_funcs."""
    parts = ["# Utility module: small numeric helpers used by the billing service.\n\n"]
    for i in range(n_funcs):
        limit = 100 + 7 * i
        parts.append(
            f"def scale_value_{i}(x, factor={i + 2}):\n"
            f'    """Multiply x by factor and clamp the result to {limit}."""\n'
            f"    result = x * factor\n"
            f"    if result > {limit}:\n"
            f"        return {limit}\n"
            f"    return result\n\n\n"
        )
    parts.append(
        "# Next helper: return the mean of a list of numbers, or 0.0 for an empty list.\n"
        "def mean_value(values):\n"
    )
    return "".join(parts)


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
        f"http://127.0.0.1:{port}/completion",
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
    ap.add_argument("--model", default=None, help="model name, only needed when talking to the router")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--gen", type=int, default=256, help="tokens to write per run")
    ap.add_argument("--funcs", type=int, default=40, help="size of the fixed prompt")
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    key = read_key(a.key_file)
    base = {"temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False, "stream": False}
    if a.model:
        base["model"] = a.model

    # Warm-up: wakes the graphics card and loads the model if needed. Not measured.
    try:
        _, wall = post(a.port, dict(base, prompt="Hello", n_predict=4), key, a.timeout)
        print(f"warm-up done in {wall:.1f} s")
    except urllib.error.HTTPError as e:
        print(f"ERROR: server answered HTTP {e.code}: {e.read()[:300]!r}")
        sys.exit(1)

    prompt = build_prompt(a.funcs)
    reads, writes, last_text = [], [], ""
    for i in range(a.runs):
        body = dict(base, prompt=prompt, n_predict=a.gen, ignore_eos=True)
        data, wall = post(a.port, body, key, a.timeout)
        t = data.get("timings", {})
        pn, ps = t.get("prompt_n"), t.get("prompt_per_second")
        gn, gs = t.get("predicted_n"), t.get("predicted_per_second")
        if ps is None or gs is None:
            print("ERROR: no timings in the answer. Keys:", sorted(data.keys()))
            sys.exit(1)
        reads.append(ps)
        writes.append(gs)
        last_text = data.get("content", "")
        draft = ""
        if t.get("draft_n"):
            draft = f" | draft guesses kept: {t.get('draft_n_accepted', 0)} of {t['draft_n']}"
        print(f"run {i + 1}: read {pn} tokens at {ps:.1f} tok/s | wrote {gn} tokens at {gs:.1f} tok/s | {wall:.0f} s total{draft}")

    digest = hashlib.sha1(last_text.encode()).hexdigest()[:10]
    print(f"RESULT {a.label or 'unnamed'}: read {statistics.median(reads):.1f} tok/s, write {statistics.median(writes):.1f} tok/s")
    print(f"output check: {digest}  first 160 chars: {last_text[:160]!r}")


if __name__ == "__main__":
    main()
