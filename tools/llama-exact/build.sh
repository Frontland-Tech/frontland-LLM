#!/bin/sh
# Builds the exact reference: build.sh DIR, which receives llama.cpp's source and the program DIR/logits.
# With NO_PREFETCH=1 in the environment it can load a model that is larger than the memory.
# Compare it with this engine through `compare.py` and the example `logits` of `fl-engine`.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
revision=4a1463166047b40dcb533ef91d66d15a485e9f75
mkdir -p "$1"
cd "$1"
if [ ! -d llama.cpp ]; then
    git init -q llama.cpp
    git -C llama.cpp fetch -q --depth 1 "${LLAMA_CPP:-https://github.com/ggml-org/llama.cpp}" "$revision"
    git -C llama.cpp checkout -q FETCH_HEAD
    git -C llama.cpp apply "$here/exact.patch"
fi
# GGML_LLAMAFILE is one more path that would quantize the values.
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_LLAMAFILE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j "$(nproc)" --target llama
c++ -O2 -std=c++17 "$here/logits.cpp" -Illama.cpp/include -Illama.cpp/ggml/include -o logits \
    -Wl,--start-group build/src/libllama.a build/ggml/src/*.a -Wl,--end-group -lpthread -ldl -lgomp
