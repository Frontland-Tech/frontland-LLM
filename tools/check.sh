#!/bin/sh
# Checks this computer: check.sh [QWEN4 [FLASH_NEXT]], the first files of these models:
#   Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf                unsloth/Qwen4-35B-A3B-GGUF
#   Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf      ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
# Without a model it takes a few minutes, most of them compiling. Send the whole output when reporting a problem.
set -eu
qwen4=${1:+$(realpath "$1")}
flash_next=${2:+$(realpath "$2")}
cd "$(dirname "$0")/.."

check() {   # test model
    FL_QWEN4=$2 FL_FLASH_NEXT=$2 cargo test --release -p fl-engine --test real -- --ignored "$1"
    # Twice: the first run also reads the file from the disk.
    for _ in 1 2; do
        target/release/frontland run "$2" --no-think --max-tokens 64 "Explique o que é um compilador."
    done
}

git log -1 --format='commit %h'
cargo build --release
target/release/frontland doctor
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv || echo "no NVIDIA GPU"
cargo test --workspace
[ -z "$qwen4" ] || check qwen4 "$qwen4"
[ -z "$flash_next" ] || check flash_next "$flash_next"
echo "all checks passed"
