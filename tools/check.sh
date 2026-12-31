#!/bin/sh
# Checks this computer: check.sh [Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf]
# Without the model it takes a few minutes, most of them compiling. Send the whole output when reporting a problem.
set -eu
cd "$(dirname "$0")/.."
git log -1 --format='commit %h'
cargo build --release
target/release/frontland doctor
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv || echo "no NVIDIA GPU"
cargo test --workspace
if [ $# -gt 0 ]; then
    model=$(realpath "$1")
    FL_QWEN4=$model cargo test --release -p fl-engine --test real -- --ignored
    # Twice: the first run also reads the file from the disk.
    for _ in 1 2; do
        target/release/frontland run "$model" --no-think --max-tokens 64 "Explique o que é um compilador."
    done
fi
echo "all checks passed"
