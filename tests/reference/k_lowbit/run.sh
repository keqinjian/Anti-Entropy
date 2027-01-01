#!/usr/bin/env bash
# Reproducible offline comparison. Both source trees must already be checked out.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: $0 /path/to/Anti-Entropy /path/to/pinned/llama.cpp" >&2
  exit 2
fi
ae=$(cd "$1" && pwd)
ggml=$(cd "$2" && pwd)
scripts=$(cd "$(dirname "$0")" && pwd)
expected=7f5d6806daf908a21f9ce87afc5ef23eb6e5086e
if [[ "$(git -C "$ggml" rev-parse HEAD)" != "$expected" ]]; then
  echo "expected llama.cpp revision $expected" >&2
  exit 2
fi
if ! git -C "$ggml" diff --quiet HEAD -- ggml; then
  echo "llama.cpp ggml sources have tracked changes" >&2
  exit 2
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc=${CC:-cc}
cxx=${CXX:-c++}
"$cc" -std=c11 -O2 -ffp-contract=off -ffunction-sections -fdata-sections \
  -I"$ggml/ggml/src" -I"$ggml/ggml/include" -c "$ggml/ggml/src/ggml-quants.c" -o "$tmp/ggml-quants.o"
"$cc" -std=c11 -O2 -ffp-contract=off -ffunction-sections -fdata-sections \
  -I"$ggml/ggml/src" -I"$ggml/ggml/include" -c "$scripts/oracle.c" -o "$tmp/oracle.o"
"$cxx" -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$ae/src" "$scripts/differential.cpp" "$ae/src/codec/k_lowbit.cpp" "$tmp/ggml-quants.o" "$tmp/oracle.o" -o "$tmp/differential"
"$tmp/differential"
