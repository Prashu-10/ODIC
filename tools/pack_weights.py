#!/usr/bin/env python3
"""
Pack weights.bin + scales.bin for WeightStore.

weights.bin (v1):
  u32 magic 'ALNW' = 0x414C4E57
  u32 version = 1
  u32 num_blobs
  for each blob:
    u32 name_len
    name bytes
    u64 w_off, u64 w_bytes
    u64 b_off, u64 b_bytes
  data region (raw bytes placed at offsets)

scales.bin (v1):
  u32 magic 'ALNS' = 0x414C4E53
  u32 version = 1
  u32 num_blobs
  for each blob:
    u32 name_len
    name bytes
    u32 oc
    u64 scales_off  (float[oc])
    u64 zeros_off   (int32[oc])
  data region

This script can:
- generate random int8 weights + int32 bias + per-OC scales/zeros
- OR load from an .npz file with arrays described in docstring.
"""

import argparse
import json
import struct
from pathlib import Path

try:
    import numpy as np
except Exception:
    np = None

MAG_W = 0x414C4E57  # ALNW
MAG_S = 0x414C4E53  # ALNS

def u32(x): return struct.pack("<I", int(x) & 0xFFFFFFFF)
def u64(x): return struct.pack("<Q", int(x) & 0xFFFFFFFFFFFFFFFF)

def align(off, a=8):
    return (off + (a - 1)) & ~(a - 1)

def load_graph_keys(model_json_path):
    j = json.loads(Path(model_json_path).read_text())
    tensors = j["tensors"]
    keys = set()
    for t in tensors:
        name = t["name"]
        if name.endswith("_w"):
            keys.add(name[:-2])
    return sorted(keys)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="assets/models/alexnet/alexnet.json")
    ap.add_argument("--out_dir", default="assets/models/alexnet")
    ap.add_argument("--npz", default="", help="optional: load weights from .npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if np is None:
        raise SystemExit("numpy is required for pack_weights.py")

    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = json.loads(Path(args.model).read_text())
    tensors = model["tensors"]
    # tensor meta for weights/bias
    weight_meta = {}
    for t in tensors:
        if t.get("is_weight", False):
            weight_meta[t["name"]] = t

    keys = load_graph_keys(args.model)

    npz = None
    if args.npz:
        npz = np.load(args.npz, allow_pickle=False)

    blobs = []
    # each blob: name=key, w bytes, b bytes, scales, zeros
    for key in keys:
        w_name = f"{key}_w"
        b_name = f"{key}_b"
        w_shape = tuple(weight_meta[w_name]["shape"])
        b_shape = tuple(weight_meta[b_name]["shape"])
        oc = int(w_shape[0])

        if npz is not None and w_name in npz and b_name in npz:
            w = npz[w_name].astype(np.int8, copy=False)
            b = npz[b_name].astype(np.int32, copy=False)
            if f"{key}_scales" in npz:
                sc = npz[f"{key}_scales"].astype(np.float32, copy=False)
            else:
                sc = np.full((oc,), 0.01, dtype=np.float32)
            if f"{key}_zeros" in npz:
                zz = npz[f"{key}_zeros"].astype(np.int32, copy=False)
            else:
                zz = np.zeros((oc,), dtype=np.int32)
        else:
            # random bring-up weights
            w = (np.random.randint(-127, 128, size=w_shape, dtype=np.int16)).astype(np.int8)
            b = (np.random.randint(-1000, 1000, size=b_shape, dtype=np.int32))
            sc = np.full((oc,), 0.01, dtype=np.float32)
            zz = np.zeros((oc,), dtype=np.int32)

        # validate shapes
        if w.shape != w_shape:
            raise SystemExit(f"{w_name} shape mismatch: got {w.shape} expected {w_shape}")
        if b.shape != b_shape:
            raise SystemExit(f"{b_name} shape mismatch: got {b.shape} expected {b_shape}")
        if sc.shape != (oc,):
            raise SystemExit(f"{key}_scales shape mismatch: got {sc.shape} expected {(oc,)}")
        if zz.shape != (oc,):
            raise SystemExit(f"{key}_zeros shape mismatch: got {zz.shape} expected {(oc,)}")

        blobs.append((key, w, b, sc, zz))

    # ---- Build weights.bin
    header = bytearray()
    header += u32(MAG_W)
    header += u32(1)
    header += u32(len(blobs))

    # index entries will be appended; offsets computed later
    index_entries = []
    data = bytearray()
    # reserve after header+index; but easiest: compute index size first
    # index entry size: u32 name_len + name + 4*u64
    idx_size = 0
    for key, w, b, sc, zz in blobs:
        idx_size += 4 + len(key.encode("utf-8")) + 8*4

    base_data_off = align(len(header) + idx_size, 8)
    cur_off = base_data_off

    for key, w, b, sc, zz in blobs:
        name_b = key.encode("utf-8")

        w_bytes = w.nbytes
        b_bytes = b.nbytes

        w_off = cur_off
        cur_off = align(cur_off + w_bytes, 8)
        b_off = cur_off
        cur_off = align(cur_off + b_bytes, 8)

        index_entries.append((name_b, w_off, w_bytes, b_off, b_bytes))

    # write index
    for name_b, w_off, w_bytes, b_off, b_bytes in index_entries:
        header += u32(len(name_b))
        header += name_b
        header += u64(w_off)
        header += u64(w_bytes)
        header += u64(b_off)
        header += u64(b_bytes)

    # pad to base_data_off
    if len(header) < base_data_off:
        header += b"\x00" * (base_data_off - len(header))

    # write data at offsets
    total_size = cur_off
    out_w = bytearray(total_size)
    out_w[:len(header)] = header

    for (key, w, b, sc, zz), (name_b, w_off, w_bytes, b_off, b_bytes) in zip(blobs, index_entries):
        out_w[w_off:w_off + w_bytes] = w.tobytes(order="C")
        out_w[b_off:b_off + b_bytes] = b.tobytes(order="C")

    weights_path = out_dir / "weights.bin"
    weights_path.write_bytes(out_w)
    print(f"Wrote: {weights_path} ({len(out_w)} bytes)")

    # ---- Build scales.bin
    header = bytearray()
    header += u32(MAG_S)
    header += u32(1)
    header += u32(len(blobs))

    idx_size = 0
    for key, w, b, sc, zz in blobs:
        idx_size += 4 + len(key.encode("utf-8")) + 4 + 8 + 8  # name_len+name + oc + 2*u64

    base_data_off = align(len(header) + idx_size, 8)
    cur_off = base_data_off

    scale_entries = []
    for key, w, b, sc, zz in blobs:
        name_b = key.encode("utf-8")
        oc = int(sc.shape[0])

        sc_off = cur_off
        cur_off = align(cur_off + sc.nbytes, 8)
        zz_off = cur_off
        cur_off = align(cur_off + zz.nbytes, 8)

        scale_entries.append((name_b, oc, sc_off, zz_off))

    # write index
    for (name_b, oc, sc_off, zz_off), (key, w, b, sc, zz) in zip(scale_entries, blobs):
        header += u32(len(name_b))
        header += name_b
        header += u32(oc)
        header += u64(sc_off)
        header += u64(zz_off)

    if len(header) < base_data_off:
        header += b"\x00" * (base_data_off - len(header))

    total_size = cur_off
    out_s = bytearray(total_size)
    out_s[:len(header)] = header

    for (key, w, b, sc, zz), (name_b, oc, sc_off, zz_off) in zip(blobs, scale_entries):
        out_s[sc_off:sc_off + sc.nbytes] = sc.tobytes(order="C")
        out_s[zz_off:zz_off + zz.nbytes] = zz.tobytes(order="C")

    scales_path = out_dir / "scales.bin"
    scales_path.write_bytes(out_s)
    print(f"Wrote: {scales_path} ({len(out_s)} bytes)")

if __name__ == "__main__":
    main()

