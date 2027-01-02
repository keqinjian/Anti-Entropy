#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -I"$root/src" \
    "$root/tests/reference/quant_probe/cpu.cpp" "$root/src/model/container.cpp" \
    "$root/src/codec/k_lowbit.cpp" -o "$work/probe"
"$work/probe" "$work" "$@"
