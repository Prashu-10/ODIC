#!/usr/bin/env python3
"""
Calibration helper (minimal).

Current:
- Estimate input quant params for RGB->int8 after mean/std normalization.
- Writes suggested {input_scale, input_zero}.

Future:
- Run the model in float reference to collect per-layer activation ranges and emit scales.
"""

import argparse
import json
from pathlib import Path

import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="paths to raw RGB u8 blobs (H*W*3)")
    ap.add_argument("--H", type=int, default=224)
    ap.add_argument("--W", type=int, default=224)
    ap.add_argument("--out", default="assets/models/alexnet/calib.json")
    ap.add_argument("--mean", nargs=3, type=float, default=[123.675, 116.28, 103.53])
    ap.add_argument("--std", nargs=3, type=float, default=[58.395, 57.12, 57.375])
    args = ap.parse_args()

    mean = np.array(args.mean, dtype=np.float32)
    std  = np.array(args.std, dtype=np.float32)

    mins = []
    maxs = []

    for p in args.inputs:
        b = Path(p).read_bytes()
        x = np.frombuffer(b, dtype=np.uint8)
        exp = args.H * args.W * 3
        if x.size != exp:
            raise SystemExit(f"{p}: expected {exp} bytes, got {x.size}")
        x = x.reshape(args.H, args.W, 3).astype(np.float32)
        x = (x - mean) / std
        mins.append(float(x.min()))
        maxs.append(float(x.max()))

    mn = min(mins)
    mx = max(maxs)

    # symmetric-ish int8 range around zero (simple)
    # scale maps float -> int8: q = round(x/scale) + zero
    # choose scale so that max(abs) maps to 127.
    absmax = max(abs(mn), abs(mx))
    scale = absmax / 127.0 if absmax > 1e-9 else 1.0
    zero = 0

    out = {
        "input_min": mn,
        "input_max": mx,
        "suggested_input_scale": scale,
        "suggested_input_zero": zero,
        "note": "This only calibrates input tensor. Extend to per-layer activation calibration later."
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()

