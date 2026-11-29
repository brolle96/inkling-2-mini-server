#!/usr/bin/env python3
"""Rewrites an Inkling 2 Mini GGUF file from the "unrolled" layout into the "loop" layout that llama.cpp reads.

Some converters (the one used for JoaoZaokk/Inkling-2-Mini-Heretic-GGUF, the uncensored Inkling) write the model as
architecture "inkling2" with 48 blocks: the 24 real blocks plus the two repeat passes of blocks 6 to 17. llama.cpp
(mainline and our patched build) knows this model as "inkling2_loop" with 24 blocks and refuses the other file:
"tensor 'blk.24.attn_q.weight' not found". The weights are the same; only labels and grouping differ:

    general.architecture   inkling2                 ->  inkling2_loop
    block_count            48 (unrolled)            ->  24 (real blocks)
    per-layer lists        48 entries               ->  24 entries (one per real block)
    loop.core_start/core_end, num_loops             ->  loop.start, loop.end, loop.count (+ loop.varying = false)
    blk.N.loop_attn_{down,gain,forget}              ->  blk.N.loop_q_ctrl_...
    blk.N.loop_k_..., blk.N.loop_v_...              ->  blk.N.loop_k_ctrl_..., blk.N.loop_v_ctrl_...
    blk.N.loop_mlp_...                              ->  blk.N.loop_ffn_ctrl_...
    loop_res_query [2304, 24], loop_kv_res_query [2304, 24]
                                                    ->  blk.N.loop_msg_query [2304, 4] for N = 6..17, columns
                                                        (query, key, value, feed-forward) = res[2i], kv[2i], kv[2i+1], res[2i+1]

No weight is changed or re-quantized: every tensor's bytes are copied as they are.

    python3 inkling2-to-loop-layout.py IN.gguf OUT.gguf
    python3 inkling2-to-loop-layout.py --check OUT.gguf ORIGINAL.gguf

--check compares a converted file with a file that already has the loop layout (for the uncensored Inkling: the
normal Inkling-2-Mini-UD-Q4_K_M.gguf) and lists every header field and every tensor that differs. For the uncensored
file the header must be identical and exactly the edited weight tensors must differ.

Needs llama.cpp's gguf-py with the NVFP4 type (default /ai/llama.cpp-fusion/gguf-py, or GGUF_PY=...).
"""
import hashlib
import os
import re
import sys

sys.path.insert(0, os.environ.get("GGUF_PY", "/ai/llama.cpp-fusion/gguf-py"))
import numpy as np  # noqa: E402
import gguf  # noqa: E402

OLD, NEW = "inkling2", "inkling2_loop"
CTRL = {"loop_attn": "loop_q_ctrl", "loop_k": "loop_k_ctrl", "loop_v": "loop_v_ctrl", "loop_mlp": "loop_ffn_ctrl"}


def convert(src, dst):
    r = gguf.GGUFReader(src)
    arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != OLD:
        sys.exit("%s: architecture is '%s', expected '%s' (nothing to do?)" % (src, arch, OLD))

    def get(key):
        f = r.get_field("%s.%s" % (OLD, key))
        if f is None:
            sys.exit("%s: field %s.%s is missing" % (src, OLD, key))
        return f.contents()

    start, end, loops, n_unrolled = get("loop.core_start"), get("loop.core_end"), get("num_loops"), get("block_count")
    span = end - start
    n_real = n_unrolled - span * (loops - 1)
    blocks = sorted({int(m.group(1)) for t in r.tensors for m in [re.match(r"blk\.(\d+)\.", t.name)] if m})
    if blocks != list(range(n_real)):
        sys.exit("the file has blocks %d..%d, expected 0..%d" % (blocks[0], blocks[-1], n_real - 1))
    print("unrolled layout: %d blocks = %d real blocks, blocks %d to %d run %d times" % (n_unrolled, n_real, start, end - 1, loops))

    def per_block(name, v):
        # entry i of the unrolled list: blocks before the loop, then `loops` passes of the looped blocks, then the rest
        for p in range(1, loops):
            if v[start + p * span:start + (p + 1) * span] != v[start:end]:
                sys.exit("%s: the repeat passes do not have the first pass's values" % name)
        return v[:end] + v[end + span * (loops - 1):]

    w = gguf.GGUFWriter(dst, arch=NEW, endianess=r.endianess)
    align = r.get_field(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        w.data_alignment = align.contents()
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vtype = f.types[0]
        sub = f.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        name, val = f.name, f.contents()
        if name.startswith(OLD + "."):
            key = name[len(OLD) + 1:]
            if key == "block_count":
                val = n_real
            elif vtype == gguf.GGUFValueType.ARRAY and len(val) == n_unrolled:
                val = per_block(name, val)
            key = {"loop.core_start": "loop.start", "loop.core_end": "loop.end", "num_loops": "loop.count"}.get(key, key)
            name = "%s.%s" % (NEW, key)
        w.add_key_value(name, val, vtype, sub_type=sub)
    w.add_key_value("%s.loop.varying" % NEW, False, gguf.GGUFValueType.BOOL)

    tensors = {t.name: t for t in r.tensors}
    res, kv = tensors.pop("loop_res_query.weight"), tensors.pop("loop_kv_res_query.weight")
    res_d, kv_d = np.asarray(res.data), np.asarray(kv.data)
    if res_d.shape[0] != 2 * span or kv_d.shape[0] != 2 * span or res_d.dtype != np.float32:
        sys.exit("unexpected shape of the loop query tensors: %s %s" % (res_d.shape, kv_d.shape))

    out = []   # (name, data, type)
    for t in r.tensors:
        if t.name not in tensors:
            continue
        name = t.name
        m = re.match(r"(blk\.(\d+)\.)(loop_(?:attn|k|v|mlp))(_(?:down|gain|forget)\.weight)$", name)
        if m:
            name = m.group(1) + CTRL[m.group(3)] + m.group(4)
        elif ".loop_" in name:
            sys.exit("loop tensor with an unknown name: %s" % name)
        out.append((name, t.data, t.tensor_type))
        # the block's four message queries go after its last controller tensor
        if m and m.group(3) == "loop_v" and m.group(4) == "_gain.weight":
            i = int(m.group(2)) - start
            q = np.ascontiguousarray(np.stack([res_d[2 * i], kv_d[2 * i], kv_d[2 * i + 1], res_d[2 * i + 1]]))
            out.append(("blk.%s.loop_msg_query.weight" % m.group(2), q, gguf.GGMLQuantizationType.F32))
    n_q = sum(1 for o in out if o[0].endswith("loop_msg_query.weight"))
    if n_q != span:
        sys.exit("made %d loop_msg_query tensors, expected %d" % (n_q, span))

    for name, data, ttype in out:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, ttype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    done = 0
    for name, data, ttype in out:
        w.write_tensor_data(data)
        done += data.nbytes
    w.close()
    print("wrote %s: %d tensors, %.2f GiB of weights" % (dst, len(out), done / 2**30))


def check(new, ref):
    a, b = gguf.GGUFReader(new), gguf.GGUFReader(ref)
    fa = {k: f for k, f in a.fields.items() if not k.startswith("GGUF.")}
    fb = {k: f for k, f in b.fields.items() if not k.startswith("GGUF.")}
    bad = 0
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            print("header field only in the %s file: %s" % ("converted" if k in fa else "reference", k))
            bad += 1
        elif fa[k].types != fb[k].types or fa[k].contents() != fb[k].contents():
            print("header field differs: %s" % k)
            bad += 1
    print("header: %d fields, %d differ" % (len(fa), bad))

    ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
    for n in sorted(set(ta) ^ set(tb)):
        print("tensor only in the %s file: %s" % ("converted" if n in ta else "reference", n))
    layout, changed = [], []
    for n in sorted(set(ta) & set(tb)):
        x, y = ta[n], tb[n]
        if x.tensor_type != y.tensor_type or list(x.shape) != list(y.shape) or x.n_bytes != y.n_bytes:
            layout.append(n)
        elif hashlib.blake2b(x.data.tobytes(), digest_size=16).digest() != hashlib.blake2b(y.data.tobytes(), digest_size=16).digest():
            changed.append((n, x.tensor_type.name, int(x.n_bytes)))
    print("tensors: %d converted, %d reference, %d with another type or shape %s" % (len(ta), len(tb), len(layout), layout[:5]))
    print("tensors with other weights: %d, %.2f GiB" % (len(changed), sum(c[2] for c in changed) / 2**30))
    groups = {}
    for n, t, _ in changed:
        groups.setdefault((re.sub(r"\.\d+\.", ".N.", n), t), []).append(re.sub(r"\D+(\d+)\..*", r"\1", n) if n.startswith("blk.") else "-")
    for (n, t), ids in sorted(groups.items()):
        print("   %-28s %-6s x%-3d blocks %s" % (n, t, len(ids), ",".join(ids)))
    ok = bad == 0 and set(ta) == set(tb) and not layout
    print("RESULT: %s" % ("same header and same layout as the reference; only the weights listed above differ" if ok else "NOT the same layout"))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2], sys.argv[3]))
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(sys.argv[1], sys.argv[2])
