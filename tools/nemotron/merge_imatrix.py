#!/usr/bin/env python3
"""Merge the chunked calibration's per-process imatrix dumps into one llama-quantize-ready file.

Each chunk process writes sums = sum over its tokens of a^2 and ncall = its token count, and
llama-quantize uses sums/ncall, so merging is a plain per-entry sum of both.  llama-quantize also
wants n_in * n_expert values for a 3-D MoE expert tensor (one importance per (channel, expert));
the engine's per-channel figure is tiled n_expert times (the latent input is shared by every expert
of a block, and the FF is summed over the block's experts, so per-channel is the honest signal here).
The NextN block (blk.88) is never executed by the engine, so its two entries are copied from the
last trunk MoE block to satisfy llama-quantize's low-bit requirement.
"""
import glob
import os
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gguf_reader as G  # noqa: E402

## Usage: merge_imatrix.py SHARD.gguf [SHARD.gguf ...]   (the shards are read only for their expert counts)
##   env CHUNKS=<glob>   the per-chunk imatrix dumps         (default /tmp/opencode/calib_chunks/c*.imatrix)
##       OUT=<file>      where the merged, tiled imatrix goes (default /tmp/opencode/super.imatrix.tiled2)
##       SKIP_NEXTN=1    do not fabricate entries for an MTP block that sits past the last MoE block
SHARDS = [Path(a) for a in sys.argv[1:]]
if not SHARDS:
    raise SystemExit("merge_imatrix.py: pass the source GGUF shards, e.g.\n"
                     "  merge_imatrix.py model-00002-of-00003.gguf model-00003-of-00003.gguf")
CHUNKS = os.environ.get("CHUNKS", "/tmp/opencode/calib_chunks/c*.imatrix")
OUT = os.environ.get("OUT", "/tmp/opencode/super.imatrix.tiled2")


def expert_count_by_layer():
    ne = {}
    for shard in SHARDS:
        g = G.GGUFFile(shard)
        for t in g.tensors:
            m = re.match(r"blk\.(\d+)\.ffn_gate_inp\.weight$", t.name)
            if m:
                ne[int(m.group(1))] = t.shape[1]
    return ne


def read_dat(path):
    with open(path, "rb") as f:
        n = struct.unpack("<i", f.read(4))[0]
        for _ in range(n):
            ln = struct.unpack("<i", f.read(4))[0]
            name = f.read(ln).decode()
            ncall, nval = struct.unpack("<ii", f.read(8))
            vals = struct.unpack(f"<{nval}f", f.read(4 * nval))
            yield name, ncall, nval, vals


def main():
    files = sorted(glob.glob(CHUNKS), key=lambda p: int(re.search(r"c(\d+)\.", p).group(1)))
    if not files:
        sys.exit("no chunk imatrices found")
    acc, order = {}, []
    for path in files:
        for name, ncall, nval, vals in read_dat(path):
            if name not in acc:
                acc[name] = [0, nval, [0.0] * nval]
                order.append(name)
            a = acc[name]
            assert a[1] == nval, f"{name}: nval {a[1]} vs {nval}"
            a[0] += ncall
            for i, v in enumerate(vals):
                a[2][i] += v

    ne = expert_count_by_layer()
    out = bytearray()
    entries = 0
    for name in order:
        ncall, nval, vals = acc[name]
        layer = int(name.split(".")[1])
        nx = ne.get(layer)
        if nx is None:
            raise SystemExit(f"{name}: no expert count for blk.{layer}")
        tiled = [vals[i % nval] for i in range(nval * nx)]
        out += struct.pack("<i", len(name)) + name.encode()
        out += struct.pack("<ii", ncall, len(tiled))
        out += struct.pack(f"<{len(tiled)}f", *tiled)
        entries += 1
    if os.environ.get("SKIP_NEXTN") != "1":
        last = {role: acc[f"blk.{max(ne) - 1}.{role}.weight"] for role in ("ffn_up_exps", "ffn_down_exps")}
        for role, (ncall, nval, vals) in last.items():
            nx = ne[max(ne)]
            name = f"blk.{max(ne)}.{role}.weight"
            tiled = [vals[i % nval] for i in range(nval * nx)]
            out += struct.pack("<i", len(name)) + name.encode()
            out += struct.pack("<ii", ncall, len(tiled))
            out += struct.pack(f"<{len(tiled)}f", *tiled)
            entries += 1
    with open(OUT, "wb") as f:
        f.write(struct.pack("<i", entries))
        f.write(out)
    total_tokens = acc[order[0]][0]
    print(f"merged {len(files)} chunks, {entries} entries, {total_tokens} tokens -> {OUT} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
