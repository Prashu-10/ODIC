#!/usr/bin/env python3
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

# torch/torchvision will download pretrained weights automatically
import torch
import torchvision

ALIGN = 64

def _align_up(x, a=ALIGN):
    return (x + (a - 1)) & ~(a - 1)

def _read_json(p: Path):
    return json.loads(p.read_text())

def _dtype_bytes(dtype: str) -> int:
    if dtype == "i8": return 1
    if dtype == "u8": return 1
    if dtype == "i16": return 2
    if dtype == "i32": return 4
    if dtype == "f32": return 4
    raise ValueError(f"unknown dtype: {dtype}")

def _tensor_numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return int(n)

def _collect_layer_io_scales(model_json):
    """
    Returns:
      op_in_scale[layer_key]  = input activation scale for that layer
    We look at ops of type Conv2D/FC with inputs [act, key_w, key_b].
    """
    tensors = model_json["tensors"]
    ops = model_json["ops"]

    # tensor scale by tid
    t_scale = {}
    for tid, t in enumerate(tensors):
        t_scale[tid] = float(t.get("q_scale", 1.0))

    op_in_scale = {}
    for o in ops:
        typ = o.get("type", "")
        if typ not in ("Conv2D", "FC"):
            continue
        ins = o.get("inputs", [])
        if len(ins) != 3:
            continue
        act_tid, w_tid, b_tid = ins
        w_name = tensors[w_tid]["name"]
        if not w_name.endswith("_w"):
            continue
        key = w_name[:-2]
        op_in_scale[key] = t_scale.get(act_tid, 1.0)

    return op_in_scale

def _load_pretrained_alexnet():
    # Torchvision API changed over time; try new first, fallback old.
    try:
        m = torchvision.models.alexnet(weights=torchvision.models.AlexNet_Weights.DEFAULT)
    except Exception:
        m = torchvision.models.alexnet(pretrained=True)
    m.eval()
    return m

def _extract_layer_params_from_torch(m):
    """
    Returns dict key->(W_float, b_float)
    Keys: conv1..conv5, fc6..fc8
    """
    sd = m.state_dict()

    # Torchvision AlexNet parameter names:
    # features.0 = conv1, 3=conv2, 6=conv3, 8=conv4, 10=conv5
    # classifier.1 = fc6, 4=fc7, 6=fc8
    mapping = {
        "conv1": ("features.0.weight", "features.0.bias"),
        "conv2": ("features.3.weight", "features.3.bias"),
        "conv3": ("features.6.weight", "features.6.bias"),
        "conv4": ("features.8.weight", "features.8.bias"),
        "conv5": ("features.10.weight", "features.10.bias"),
        "fc6":   ("classifier.1.weight", "classifier.1.bias"),
        "fc7":   ("classifier.4.weight", "classifier.4.bias"),
        "fc8":   ("classifier.6.weight", "classifier.6.bias"),
    }

    out = {}
    for k, (wk, bk) in mapping.items():
        if wk in sd and bk in sd:
            W = sd[wk].detach().cpu().numpy().astype(np.float32)
            b = sd[bk].detach().cpu().numpy().astype(np.float32)
            out[k] = (W, b)
    return out

def _quantize_per_out_channel_int8(W_float: np.ndarray):
    """
    Symmetric per-output-channel INT8 quant:
      scale[c] = max(abs(W[c])) / 127
      zero[c]  = 0
      W_q = round(W/scale) clipped to [-127,127]
    Returns (W_i8, scales_f32, zeros_i32)
    """
    # W layout:
    # Conv: [OC, IC, KH, KW]
    # FC:   [OC, IC]
    OC = W_float.shape[0]
    W_i8 = np.empty(W_float.shape, dtype=np.int8)
    scales = np.empty((OC,), dtype=np.float32)
    zeros = np.zeros((OC,), dtype=np.int32)

    for oc in range(OC):
        w = W_float[oc]
        mx = float(np.max(np.abs(w)))
        if mx < 1e-12:
            s = 1e-8
        else:
            s = mx / 127.0
        scales[oc] = np.float32(s)
        q = np.rint(w / s).astype(np.int32)
        q = np.clip(q, -127, 127).astype(np.int8)
        W_i8[oc] = q

    return W_i8, scales, zeros

def _bias_to_int32(b_float: np.ndarray, in_scale: float, w_scales: np.ndarray):
    """
    Convert float bias to accumulator-domain int32.
    Typical INT8 conv: acc is int32 of sum((x-zx)*(w-zw)).
    float ~= acc * (in_scale * w_scale[oc]).
    So bias_int32 = round(bias_float / (in_scale * w_scale[oc])).

    NOTE: This assumes zero-points are 0 (symmetric weights) and input zero is already handled.
    """
    OC = b_float.shape[0]
    b_i32 = np.empty((OC,), dtype=np.int32)
    for oc in range(OC):
        denom = float(in_scale) * float(w_scales[oc])
        if denom < 1e-20:
            b_i32[oc] = 0
        else:
            b_i32[oc] = int(np.rint(float(b_float[oc]) / denom))
    return b_i32

def _write_weights_bin(path: Path, blobs):
    """
    weights.bin format (must match your weights_loader.cc):
      magic: b"ALNWGT1\\0" (8 bytes)
      u32: num_blobs
      for each blob:
        u16 name_len, name bytes
        u32 w_bytes, u32 b_bytes
      then raw payloads aligned to 64:
        w bytes, then b bytes for each blob in same order
    """
    magic = b"ALNWGT1\0"
    assert len(magic) == 8

    header = bytearray()
    header += magic
    header += struct.pack("<I", len(blobs))

    # metadata
    meta = bytearray()
    for name, wb in blobs.items():
        nb = name.encode("utf-8")
        meta += struct.pack("<H", len(nb))
        meta += nb
        meta += struct.pack("<II", wb["w_bytes"], wb["b_bytes"])

    # payload
    payload = bytearray()
    for name, wb in blobs.items():
        # align each blob start (optional but good)
        pad = _align_up(len(payload)) - len(payload)
        if pad: payload += b"\0" * pad

        payload += wb["w_raw"]
        pad = _align_up(len(payload)) - len(payload)
        if pad: payload += b"\0" * pad

        payload += wb["b_raw"]

    out = header + meta
    pad = _align_up(len(out)) - len(out)
    if pad: out += b"\0" * pad
    out += payload

    path.write_bytes(out)

def _write_scales_bin(path: Path, blobs):
    """
    scales.bin format (must match your weights_loader.cc):
      magic: b"ALNSCL1\\0" (8 bytes)
      u32: num_blobs
      for each blob:
        u16 name_len, name bytes
        u32 channels
        u8  per_channel (1)
        float32[channels] w_scales
        int32[channels]   w_zeros
    """
    magic = b"ALNSCL1\0"
    assert len(magic) == 8

    out = bytearray()
    out += magic
    out += struct.pack("<I", len(blobs))

    for name, sb in blobs.items():
        nb = name.encode("utf-8")
        out += struct.pack("<H", len(nb))
        out += nb
        C = int(sb["channels"])
        out += struct.pack("<I", C)
        out += struct.pack("<B", 1)  # per_channel
        out += sb["scales_raw"]
        out += sb["zeros_raw"]

    path.write_bytes(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="assets/models/alexnet/alexnet.json")
    ap.add_argument("--out_dir", required=True, help="assets/models/alexnet/")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model_json = _read_json(Path(args.model))
    tensors = model_json["tensors"]

    # Determine which layer keys exist in JSON (conv-only graph -> conv1..conv5)
    keys_needed = set()
    for t in tensors:
        nm = t["name"]
        if nm.endswith("_w"):
            keys_needed.add(nm[:-2])

    op_in_scale = _collect_layer_io_scales(model_json)

    print("Keys in JSON:", sorted(keys_needed))
    print("Loading pretrained AlexNet (torchvision)...")
    m = _load_pretrained_alexnet()
    layer_params = _extract_layer_params_from_torch(m)

    weights_blobs = {}
    scales_blobs = {}

    # Build blobs in the same order as keys_needed sorted (stable)
    for key in sorted(keys_needed):
        if key not in layer_params:
            raise SystemExit(f"Pretrained model does not have layer '{key}' (expected conv1..conv5/fc6..fc8)")

        Wf, bf = layer_params[key]
        Wi8, w_scales, w_zeros = _quantize_per_out_channel_int8(Wf)

        in_scale = float(op_in_scale.get(key, 1.0))
        bi32 = _bias_to_int32(bf, in_scale=in_scale, w_scales=w_scales)

        w_raw = Wi8.tobytes(order="C")
        b_raw = bi32.tobytes(order="C")

        weights_blobs[key] = {
            "w_bytes": len(w_raw),
            "b_bytes": len(b_raw),
            "w_raw": w_raw,
            "b_raw": b_raw,
        }
        scales_blobs[key] = {
            "channels": int(w_scales.shape[0]),
            "scales_raw": w_scales.astype(np.float32).tobytes(order="C"),
            "zeros_raw": w_zeros.astype(np.int32).tobytes(order="C"),
        }

        print(f"[{key}] W_float={Wf.shape} -> W_i8 bytes={len(w_raw)}; b_i32 bytes={len(b_raw)}; in_scale={in_scale}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_path = out_dir / "weights.bin"
    s_path = out_dir / "scales.bin"

    _write_weights_bin(w_path, weights_blobs)
    _write_scales_bin(s_path, scales_blobs)

    print("Wrote:", w_path, f"({w_path.stat().st_size} bytes)")
    print("Wrote:", s_path, f"({s_path.stat().st_size} bytes)")
    print("Done. Now run alexnet_run with these bins.")

if __name__ == "__main__":
    main()

