#!/usr/bin/env python3
"""Writes the tables of the low-bit weight types, taken from ggml's source:

    python tools/grids.py llama.cpp/ggml/src/ggml-common.h crates/fl-tensor/src/grids.rs
"""
import re
import sys

source = open(sys.argv[1], encoding="utf-8").read()
GRIDS = {"iq1s": [-1, 0, 1], "iq2xxs": [8, 25, 43], "iq2xs": [8, 25, 43], "iq2s": [8, 25, 43],
         "iq3xxs": [4, 12, 20, 28, 36, 44, 52, 62], "iq3s": [1, 3, 5, 7, 9, 11, 13, 15]}

out = ["//! The values that the low-bit types store indices of. Written by tools/grids.py from ggml's tables.",
       "//!", "//! Each entry packs its values, the first in the lowest bits, as indices into the few that occur.", "",
       "#![cfg_attr(rustfmt, rustfmt_skip)]", "",
       "const fn unpack<const N: usize, const W: usize>(packed: [u16; N], values: &[i8]) -> [[i8; W]; N] {",
       "    let mut out = [[0; W]; N];", "    let mut i = 0;", "    while i < N * W {",
       "        let bits = if W == 8 { 2 } else { 3 };",
       "        out[i / W][i % W] = values[(packed[i / W] >> (i % W * bits)) as usize & ((1 << bits) - 1)];",
       "        i += 1;", "    }", "    out", "}"]
for name, values in GRIDS.items():
    body = re.search(rf"_BEGIN\(uint\d+_t, {name}_grid, \w+\)(.*?)GGML_TABLE_END", source, re.S).group(1)
    entries = re.findall(r"0x([0-9a-f]+)", body)
    width = len(entries[0]) // 2
    bits = 16 // width if width == 8 else 3
    packed = [sum(values.index(int.from_bytes(bytes([b]), signed=True)) << i * bits
                  for i, b in enumerate(reversed(bytes.fromhex(e)))) for e in entries]
    out += ["", f"pub static {name.upper()}: [[i8; {width}]; {len(packed)}] = unpack([",
            *("    " + " ".join(f"{p}," for p in packed[i:i + 18]) for i in range(0, len(packed), 18)),
            f"], &{values});"]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
