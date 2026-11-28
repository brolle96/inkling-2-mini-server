#!/usr/bin/env python3
"""Compare two probe_tokens.py outputs: where the written tokens part, and how close the candidates were.

    python3 bench/compare_probes.py a.json b.json
"""
import json
import math
import sys


def prob(c):
    if c.get("prob") is not None:
        return float(c["prob"])
    if c.get("logprob") is not None:
        return math.exp(float(c["logprob"]))
    return float("nan")


def main():
    a = json.load(open(sys.argv[1]))["steps"]
    b = json.load(open(sys.argv[2]))["steps"]
    n = min(len(a), len(b))
    if n == 0:
        print("no per-token data in one of the files"); return
    first = next((i for i in range(n) if a[i]["token"] != b[i]["token"]), None)
    same = n if first is None else first
    print(f"tokens compared: {n}; identical up to token {same}" + ("" if first is None else f"; first difference at token {first}"))

    # how far the top-candidate probability drifts while both builds still write the same text
    drift = []
    for i in range(same):
        if a[i]["top"] and b[i]["top"]:
            drift.append(abs(prob(a[i]["top"][0]) - prob(b[i]["top"][0])))
    if drift:
        drift.sort()
        print(f"top-candidate probability difference over the identical part: "
              f"median {drift[len(drift) // 2]:.5f}, 95th percentile {drift[int(len(drift) * 0.95)]:.5f}, max {drift[-1]:.5f}")

    if first is not None:
        for name, s in (("A", a[first]), ("B", b[first])):
            cands = ", ".join(f"{c['token']!r} {prob(c):.4f}" for c in s["top"][:3])
            print(f"at the difference, build {name} wrote {s['token']!r}; its top candidates: {cands}")
        pa = {c["token"]: prob(c) for c in a[first]["top"]}
        ta, tb = a[first]["token"], b[first]["token"]
        if ta in pa and tb in pa:
            print(f"in build A the two choices were {pa[ta]:.4f} vs {pa[tb]:.4f} (gap {abs(pa[ta] - pa[tb]):.4f})")


if __name__ == "__main__":
    main()
