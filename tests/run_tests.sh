#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP_C_OBJ="${TMPDIR:-/tmp}/test_xz_aec_c_$$.o"
OUT="${TMPDIR:-/tmp}/test_xz_aec_bin_$$"

cc -std=c99 -O2 -Wall -Wextra -Werror \
    -I"$ROOT/include" \
    -c "$ROOT/tests/test_c_api.c" -o "$TMP_C_OBJ"

c++ -std=c++17 -O3 -Wall -Wextra -Werror \
    -I"$ROOT/include" \
    "$ROOT/src/xz_aec.cc" \
    "$ROOT/tests/test_xz_aec.cc" \
    "$TMP_C_OBJ" \
    -lm -o "$OUT"

"$OUT" "$@"
rm -f "$TMP_C_OBJ" "$OUT"
