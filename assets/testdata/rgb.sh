mkdir -p assets/testdata
python3 - << 'PY'
from pathlib import Path
import os
H=W=224
p=Path("assets/testdata/cat_224x224_rgb.bin")
p.parent.mkdir(parents=True, exist_ok=True)
# random-ish but deterministic
data = bytes((i*7 + 13) % 256 for i in range(H*W*3))
p.write_bytes(data)
print("Wrote", p, "bytes=", len(data))
PY

