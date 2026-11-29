#!/usr/bin/env python3
"""Join the first parts of a split GGUF into ONE file that is "file 1 of 2", leaving the last part (a huge lookup
table) out. llama-gguf-split --merge cannot do this on a small machine: it loads every tensor whole, and the lookup
table of DeepSeek V4.1 Flash is 105 GiB. Here the tensor data is copied through memory maps.

  python3 gguf_join_parts.py OUT.gguf PART1.gguf PART2.gguf ...        (all parts except the lookup-table part)

The output keeps all settings of part 1, with split.no = 0 and split.count = 2; split.tensors.count stays, so
file 2 (the lookup table, stamped split.no = 1, split.count = 2) completes it.
"""
import os
import sys

sys.path.insert(0, os.environ.get("GGUF_PY", "/ai/tokenwing/gguf-py"))
import gguf  # noqa: E402

out, parts = sys.argv[1], sys.argv[2:]
readers = [gguf.GGUFReader(p, "r") for p in parts]
head = readers[0]
arch = head.fields[gguf.Keys.General.ARCHITECTURE].contents()
writer = gguf.GGUFWriter(out + ".tmp", arch=arch, endianess=head.endianess)
n_kv = 0
for field in head.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    val = field.contents()
    if field.name == "split.no":
        val = 0
    elif field.name == "split.count":
        val = 2
    writer.add_key_value(field.name, val, val_type, sub_type=sub_type)
    n_kv += 1
n_t = 0
total = 0
for r in readers:
    for t in r.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        n_t += 1
        total += t.n_bytes
print("settings: %d, tensors: %d, tensor data: %.1f GiB" % (n_kv, n_t, total/2**30), flush=True)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
done = 0
step = 0
for r in readers:
    for t in r.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=r.endianess)
        done += t.n_bytes
        if done*20//total > step:
            step = done*20//total
            print("  %3d %%" % (step*5), flush=True)
writer.close()
os.replace(out + ".tmp", out)
print("wrote", out, os.path.getsize(out), "bytes")
