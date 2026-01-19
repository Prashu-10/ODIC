#!/usr/bin/env python3
"""
Generate alexnet.json truncated at pool5_out (feature extractor only)
Schema: aln_graph_v1 (for src/io/model_loader.cc)

Pipeline (NCHW):
input(1,3,224,224)
conv1 11x11 s4 pad2 -> 55
pool1 3x3 s2 -> 27
conv2 5x5 s1 pad2 -> 27
pool2 3x3 s2 -> 13
conv3 3x3 s1 pad1 -> 13
conv4 3x3 s1 pad1 -> 13
conv5 3x3 s1 pad1 -> 13
pool5 3x3 s2 -> 6

Output: pool5_out (1,256,6,6) int8
"""

import json
import argparse
from pathlib import Path

def t(name, shape, dtype, q_scale=1.0, q_zero=0, is_weight=False, is_constant=False):
    return {
        "name": name,
        "shape": list(shape),
        "dtype": dtype,
        "q_scale": float(q_scale),
        "q_zero": int(q_zero),
        "is_weight": bool(is_weight),
        "is_constant": bool(is_constant),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/models/alexnet/alexnet.json")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--input_scale", type=float, default=0.02)
    ap.add_argument("--input_zero", type=int, default=0)
    args = ap.parse_args()

    N = args.n

    tensors = []
    tensors.append(t("input", (N, 3, 224, 224), "i8", args.input_scale, args.input_zero, is_weight=False))

    def add_wb(key, w_shape, w_q_scale=0.01, w_q_zero=0):
        tensors.append(t(f"{key}_w", w_shape, "i8", w_q_scale, w_q_zero, is_weight=True))
        tensors.append(t(f"{key}_b", (w_shape[0],), "i32", 1.0, 0, is_weight=True))

    # Weights/biases
    add_wb("conv1", (96, 3, 11, 11), 0.01, 0)
    add_wb("conv2", (256, 96, 5, 5), 0.01, 0)
    add_wb("conv3", (384, 256, 3, 3), 0.01, 0)
    add_wb("conv4", (384, 384, 3, 3), 0.01, 0)
    add_wb("conv5", (256, 384, 3, 3), 0.01, 0)

    # Activations
    tensors.append(t("conv1_out", (N, 96, 55, 55), "i8", 0.03, 0))
    tensors.append(t("pool1_out", (N, 96, 27, 27), "i8", 0.03, 0))

    tensors.append(t("conv2_out", (N, 256, 27, 27), "i8", 0.04, 0))
    tensors.append(t("pool2_out", (N, 256, 13, 13), "i8", 0.04, 0))

    tensors.append(t("conv3_out", (N, 384, 13, 13), "i8", 0.05, 0))
    tensors.append(t("conv4_out", (N, 384, 13, 13), "i8", 0.05, 0))
    tensors.append(t("conv5_out", (N, 256, 13, 13), "i8", 0.05, 0))

    tensors.append(t("pool5_out", (N, 256, 6, 6), "i8", 0.05, 0))

    name_to_id = {tt["name"]: i for i, tt in enumerate(tensors)}

    def op_conv(key, in_name, out_name, stride_h, stride_w, pad, out_scale, out_zero, fuse_relu=True):
        return {
            "type": "Conv2D",
            "inputs": [name_to_id[in_name], name_to_id[f"{key}_w"], name_to_id[f"{key}_b"]],
            "outputs": [name_to_id[out_name]],
            "stride_h": stride_h, "stride_w": stride_w,
            "pad_t": pad, "pad_l": pad, "pad_b": pad, "pad_r": pad,
            "dilation_h": 1, "dilation_w": 1,
            "groups": 1,
            "out_scale": out_scale, "out_zero": out_zero,
            "fuse_relu": bool(fuse_relu),
        }

    def op_pool(in_name, out_name, kH, kW, sH, sW, pad=0):
        return {
            "type": "MaxPool2D",
            "inputs": [name_to_id[in_name]],
            "outputs": [name_to_id[out_name]],
            "kernel_h": kH, "kernel_w": kW,
            "stride_h": sH, "stride_w": sW,
            "pad_t": pad, "pad_l": pad, "pad_b": pad, "pad_r": pad,
        }

    ops = []
    # conv1: pad2, stride4
    ops.append(op_conv("conv1", "input", "conv1_out", 4, 4, 2, 0.03, 0, True))
    ops.append(op_pool("conv1_out", "pool1_out", 3, 3, 2, 2, 0))

    # conv2: pad2, stride1
    ops.append(op_conv("conv2", "pool1_out", "conv2_out", 1, 1, 2, 0.04, 0, True))
    ops.append(op_pool("conv2_out", "pool2_out", 3, 3, 2, 2, 0))

    # conv3-5: pad1, stride1
    ops.append(op_conv("conv3", "pool2_out", "conv3_out", 1, 1, 1, 0.05, 0, True))
    ops.append(op_conv("conv4", "conv3_out", "conv4_out", 1, 1, 1, 0.05, 0, True))
    ops.append(op_conv("conv5", "conv4_out", "conv5_out", 1, 1, 1, 0.05, 0, True))

    ops.append(op_pool("conv5_out", "pool5_out", 3, 3, 2, 2, 0))

    exec_order = list(range(len(ops)))

    out = {
        "format": "aln_graph_v1",
        "tensors": tensors,
        "ops": ops,
        "exec_order": exec_order,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()

