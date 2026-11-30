#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source_dir=.github/verification/static
for int_width in 32 64; do
  for float_width in 32 64; do
    flags=(-o "$work")
    if [[ $int_width == 64 ]]; then flags+=(--int64); fi
    if [[ $float_width == 64 ]]; then flags+=(--float64); fi
    echo "Verifying emitted C for int$int_width/float$float_width"
    "${KLONG_NATIVE:-native/target/release/kg}" compile c "$source_dir/integers.kg" \
      "${flags[@]}"
    python3 .github/verification/check-static-power.py "$work/integers.c"
    "${CBMC:-cbmc}" "$work/integers.c" "$source_dir/integers_proof.c" -I "$work" \
      -DKG_NO_DEFAULT_TRAP -DVERIFY_INT_WIDTH="$int_width" -DVERIFY_FLOAT_WIDTH="$float_width" \
      --function main --signed-overflow-check --unwind 5 --unwinding-assertions \
      --slice-formula --z3 --verbosity 5
  done
done
