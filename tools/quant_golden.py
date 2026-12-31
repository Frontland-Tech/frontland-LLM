#!/usr/bin/env python3
"""Writes random blocks of every weight type with the values ggml's own Python code decodes them to.

    pip install gguf
    python tools/quant_golden.py crates/fl-tensor/tests/data/golden.gguf

For each type T there is a tensor `T` and an F32 tensor `T.values`.
"""
import pathlib
import sys

import numpy as np
from gguf import GGMLQuantizationType as Type, GGUFWriter
from gguf.quants import dequantize

# Bytes per block, and where in it the half-precision scales are.
TYPES = {"F16": (2, [0]), "BF16": (2, []), "Q8_0": (34, [0]), "Q4_K": (144, [0, 2]), "Q5_K": (176, [0, 2]),
         "Q6_K": (210, [208]), "IQ4_NL": (18, [0]), "IQ4_XS": (136, [0]), "Q2_0": (18, [0]), "Q4_0": (18, [0]),
         "Q5_0": (22, [0]), "Q5_1": (24, [0, 2]), "Q2_K": (84, [80, 82]), "Q3_K": (110, [108]), "IQ1_S": (50, [0]),
         "IQ1_M": (56, []), "IQ2_XXS": (66, [0]), "IQ2_XS": (74, [0]), "IQ2_S": (82, [0]), "IQ3_XXS": (98, [0]),
         "IQ3_S": (110, [0])}
ELEMENTS = 768

rng = np.random.default_rng(1)
out = GGUFWriter(pathlib.Path(sys.argv[1]), "test")
for name, (size, halves) in TYPES.items():
    kind = Type[name]
    per_block = {"F16": 1, "BF16": 1, "Q2_0": 64}.get(name, 32 if size < 40 else 256)
    blocks = rng.integers(0, 256, (ELEMENTS // per_block, size), dtype=np.uint8)
    for at in halves:       # finite scales, some of them subnormal
        scale = rng.normal(0, 1, len(blocks)) * 10.0 ** rng.integers(-7, 2, len(blocks))
        blocks[:, at:at + 2] = scale.astype(np.float16)[:, None].view(np.uint8)
    if name == "IQ1_M":     # the scale is spread over the top bits of four numbers; keep it finite
        blocks[:, 55] &= 0xbf
    if name == "BF16":
        blocks = (rng.normal(0, 1, ELEMENTS).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)[:, None]
        blocks = blocks.view(np.uint8)
    raw = blocks.reshape(1, -1)
    if name == "F16":
        values = raw.view(np.float16).astype(np.float32)
    else:
        values = dequantize(raw, kind)
    out.add_tensor(name, raw, raw_dtype=kind)
    out.add_tensor(f"{name}.values", values)
out.write_header_to_file()
out.write_kv_data_to_file()
out.write_tensors_to_file()
