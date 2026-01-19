# alexnet_int8_lowmem

A small C++ INT8 inference runtime inspired by **nntrainer-style low-peak-memory execution**.

Key features:
- Static graph
- Tensor liveness analysis
- Arena allocator with reuse
- INT8 Conv/FC kernels (reference; NEON hooks exist)
- Weights via `mmap` (fast startup, no duplicate RAM copy)

This repo is currently set up to run:
- Full AlexNet (Conv → Pool → FC → Softmax) — OR —
- Truncated AlexNet feature extractor ending at `pool5_out` (Conv → Pool only)

---

## Table of contents

- [Prerequisites](#prerequisites)
- [Build (fresh)](#build-fresh)
- [Binaries](#binaries)
- [Run tests](#run-tests)
- [Generate model JSON + weights](#generate-model-json--weights)
- [Create a test input blob](#create-a-test-input-blob-224x224-rgb-u8)
- [Trace memory plan (peak activation arena)](#trace-memory-plan-peak-activation-arena)
- [Run inference](#run-inference)
- [Benchmark (latency + memory)](#benchmark-latency--memory)
- [Useful flags](#useful-flags)
- [Common issues](#common-issues)
- [Notes](#notes)

---

## Prerequisites

- CMake >= 3.16
- C++17 compiler (clang++ / g++)
- Python 3 (for `tools/`)
- Optional: `numpy` (required for `tools/pack_weights.py`)

Install numpy:
```bash
python3 -m pip install -U numpy
```

## Build (fresh)

From repo root:

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Binaries

Binaries produced under `./build/`:

- `alexnet_run`
- `alexnet_trace`
- `alexnet_bench`

Tests:
- `test_planner`
- `test_conv_int8`
- `test_alexnet_top1`

## Run tests

Using CTest:

```bash
ctest --test-dir build --output-on-failure
```

Or run directly:

```bash
./build/test_planner
./build/test_conv_int8
./build/test_alexnet_top1
```

## Generate model JSON + weights

1) Generate model graph (alexnet.json)

```bash
python3 tools/gen_graph.py --out assets/models/alexnet/alexnet.json
```

2) Pack weights/scales (`weights.bin`, `scales.bin`)

```bash
python3 tools/pack_weights.py \
  --model assets/models/alexnet/alexnet.json \
  --out_dir assets/models/alexnet
```

Outputs:
- `assets/models/alexnet/alexnet.json`
- `assets/models/alexnet/weights.bin`
- `assets/models/alexnet/scales.bin`

## Create a test input blob (224x224 RGB U8)

If you don’t have an image blob already, create a deterministic dummy one:

```bash
mkdir -p assets/testdata
python3 - << 'PY'
from pathlib import Path
H=W=224
p=Path("assets/testdata/cat_224x224_rgb.bin")
data = bytes((i*7 + 13) % 256 for i in range(H*W*3))
p.write_bytes(data)
print("Wrote", p, "bytes=", len(data))
PY
```

## Trace memory plan (peak activation arena)

```bash
./build/alexnet_trace assets/models/alexnet/alexnet.json
```

You’ll see:
- `peak_arena_bytes=...`
- table with tensor lifetimes + assigned arena offsets

## Run inference

Full AlexNet (if graph ends at prob FP32):

```bash
./build/alexnet_run \
  --model assets/models/alexnet/alexnet.json \
  --weights assets/models/alexnet/weights.bin \
  --scales assets/models/alexnet/scales.bin \
  --input assets/testdata/cat_224x224_rgb.bin
```

Output:
- Top-K probabilities (random weights => random/uniform-ish output)

Truncated AlexNet (feature extractor ending at `pool5_out` INT8)

Same command works. Output will print:
- output tensor name/shape
- INT8 min/max
- first values

## Benchmark (latency + memory)

```bash
./build/alexnet_bench --iters 50
```

Prints:
- `avg_us` average latency per iteration
- `peak_arena_bytes` activation arena peak (planner output)
- `rss` current resident set size
- `peak_rss` peak resident set size (best-effort)

For resource usage with `/usr/bin/time`:

```bash
/usr/bin/time -l ./build/alexnet_bench --iters 50
```

## Useful flags

Use mmap vs RAM load for weights. Default is `mmap`. You can force RAM load:

```bash
./build/alexnet_run --ram ...
```

Or explicit mmap:

```bash
./build/alexnet_run --mmap ...
```

Input quant params (preprocess):

```bash
./build/alexnet_run --in_scale 0.02 --in_zero 0 ...
```

Output Top-K (only for FP32 prob):

```bash
./build/alexnet_run --topk 5 ...
```

## Common issues

1) “not a CMake build directory (missing CMakeCache.txt)”
- You ran `cmake --build build` without configuring. Fix with:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

2) “Reshape numel mismatch”
- Your JSON shapes don’t match operator math. Regenerate graph:

```bash
python3 tools/gen_graph.py --out assets/models/alexnet/alexnet.json
```

3) “Preprocess: rgb_u8 is null”
- Input file didn’t load. Ensure input exists:

```bash
ls -lh assets/testdata/cat_224x224_rgb.bin
```

## Notes

- Reference kernels are correct but slow; NEON kernels live under `include/kernels/neon/` and can be enabled/optimized later.
- `peak_arena_bytes` measures activation working set (what we care about for low-peak-memory execution).
- RSS includes weights (mmap file pages), executable, stacks, and allocator overhead.
